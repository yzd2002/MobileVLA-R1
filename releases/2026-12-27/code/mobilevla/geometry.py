"""Depth and point tokens for the current observation.

Depth: a frozen Depth Anything V2 encoder reads the metric depth map (49 tokens).
Points: a frozen Point Transformer V3 reads the back-projected cloud. Its point features are averaged
over an 8 x 8 grid on the floor in front of the robot and three height bands (64 tokens).
Map: with ``map`` the cloud joins the current view and earlier views by odometry. The grid is then centred on the
robot and also holds the path walked so far, which no single image shows.
Only the two linear projectors and the position embeddings are trained.
"""
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Plain PyTorch kernels are enough here and need no compiler. They must be chosen before the import.
for _name in ("ATTENTION", "CONV", "LAYER_NORM"):
    os.environ.setdefault(f"PTV3_{_name}_BACKEND", "sdpa" if _name == "ATTENTION" else "torch")

MAX_DEPTH = 10.0
BANDS = (0.3, 1.5)  # floor and low objects, body height, above


def dinov2_from_depth_anything(state):
    """Depth Anything V2 encoder keys to Transformers Dinov2 keys."""
    out = {}
    names = {"attn.proj": "attention.output.dense", "ls1.gamma": "layer_scale1.lambda1", "ls2.gamma": "layer_scale2.lambda1"}
    for key, value in state.items():
        if not key.startswith("pretrained."):
            continue
        key = key[len("pretrained."):]
        if key.startswith("blocks."):
            _, i, rest = key.split(".", 2)
            prefix = f"encoder.layer.{i}."
            if rest.startswith("attn.qkv."):
                for name, part in zip(("query", "key", "value"), value.chunk(3)):
                    out[f"{prefix}attention.attention.{name}.{rest[9:]}"] = part
                continue
            for a, b in names.items():
                rest = rest.replace(a, b)
            out[prefix + rest] = value
        elif key.startswith("norm."):
            out["layernorm." + key[5:]] = value
        else:
            key = key.replace("pos_embed", "position_embeddings").replace("patch_embed.proj", "patch_embeddings.projection")
            out["embeddings." + key] = value
    return out


def back_project(depth, hfov=90.0, stride=2, camera_height=1.25):
    """H x W metric depth to points (x right, y ahead, z up from the floor), normals and the pixel index."""
    h, w = depth.shape
    focal = w / 2 / math.tan(math.radians(hfov) / 2)
    v, u = torch.meshgrid(torch.arange(0, h, stride, device=depth.device), torch.arange(0, w, stride, device=depth.device),
                          indexing="ij")
    d = depth[v, u]
    points = torch.stack([(u + 0.5 - w / 2) / focal * d, d, camera_height - (v + 0.5 - h / 2) / focal * d], -1)
    # Central differences, one-sided at the border.
    rows, cols = (torch.arange(n, device=depth.device) for n in points.shape[:2])
    dx = points[:, (cols + 1).clamp(max=len(cols) - 1)] - points[:, (cols - 1).clamp(min=0)]
    dy = points[(rows + 1).clamp(max=len(rows) - 1)] - points[(rows - 1).clamp(min=0)]
    normals = F.normalize(torch.linalg.cross(dx, dy), dim=-1)
    # Orient the normals toward the camera.
    view = points - points.new_tensor([0, 0, camera_height])
    normals = torch.where((normals * view).sum(-1, keepdim=True) > 0, -normals, normals)
    keep = (d > 0.1) & (d < MAX_DEPTH - 0.05)
    return points[keep], normals[keep], v[keep], u[keep]


def join_views(views, rgb_size=384):
    """Clouds of (depth tensor, rgb tensor, relative pose), current view last, in the current robot frame."""
    points, normals, colors = [], [], []
    for i, (depth, rgb, (right, ahead, up, turn)) in enumerate(views):
        p, n, v, u = back_project(depth, stride=2 if i == len(views) - 1 else 4)
        side = rgb.shape[0] / depth.shape[0]
        colors.append(rgb[((v.float() + 0.5) * side).long(), ((u.float() + 0.5) * side).long()].float())
        c, s = math.cos(turn), math.sin(turn)
        rotation = p.new_tensor([[c, s, 0], [-s, c, 0], [0, 0, 1]])  # row vectors
        points.append(p @ rotation + p.new_tensor([right, ahead, up]))
        normals.append(n @ rotation)
    return torch.cat(points), torch.cat(normals), torch.cat(colors)


class GeometryTokens(nn.Module):
    def __init__(self, hidden, depth=True, point=True, extent=None, cells=None, map=False, encoders=None):
        super().__init__()
        extent, cells = extent or (16.0 if map else 8.0), cells or (12 if map else 8)
        self.options = dict(depth=depth, point=point, extent=extent, cells=cells, map=map)
        self.extent, self.cells, self.map = extent, cells, map
        if map and not point:
            raise ValueError("The map needs point tokens")
        if not (depth or point):
            raise ValueError("Choose depth tokens, point tokens or both")
        words = [w for w, on in (("depth map", depth), ("point cloud", point)) if on]
        self.prompt = "".join(f"The current {w} is <image>\n. " for w in words)
        if map:
            self.prompt = self.prompt.replace("The current point cloud", "The map of the explored surroundings with your path")
        encoders = Path(encoders or os.getenv("MVLA_ENCODERS", "base"))
        self.depth = self.point = None
        if depth:
            from transformers import Dinov2Config, Dinov2Model
            self.depth = Dinov2Model(Dinov2Config(hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
                                                 image_size=518, patch_size=14, attn_implementation="sdpa"))
            weights = torch.load(encoders / "dav2" / "depth_anything_v2_vitl.pth", map_location="cpu", weights_only=True)
            self.depth.load_state_dict(dinov2_from_depth_anything(weights), strict=True)
            self.depth.to(torch.bfloat16)
            self.depth_proj = nn.Linear(1024, hidden)
        if point:
            from point_transformer_v3 import load
            os.environ.setdefault("HF_HOME", str(encoders / "hf"))
            self.point = load("ptv3_scannet", device="cpu", head=False, warmup=False, precision="bf16")
            self.point_proj = nn.Linear(3 * (64 + 1) + 2 * map, hidden)
            self.point_place = nn.Parameter(torch.zeros(cells * cells, hidden))
        for m in (self.depth, self.point):
            if m is not None:
                m.requires_grad_(False)

    def projector_state(self):
        return {k: v for k, v in self.state_dict().items() if k.startswith(("depth_proj", "point_proj", "point_place"))}

    def load_projectors(self, state):
        result = self.load_state_dict(state, strict=False)
        if set(state) != set(self.projector_state()) or result.unexpected_keys:
            raise ValueError("Geometry projectors do not match the configuration")

    def trainable(self):
        return [p for k, p in self.named_parameters() if k.startswith(("depth_proj", "point_proj", "point_place"))]

    @torch.no_grad()
    def depth_features(self, depths):
        x = F.interpolate((depths / MAX_DEPTH).clamp(0, 1)[:, None], (392, 392), mode="bilinear", align_corners=False)
        mean = x.new_tensor([0.485, 0.456, 0.406])[:, None, None]
        std = x.new_tensor([0.229, 0.224, 0.225])[:, None, None]
        y = self.depth(((x - mean) / std).to(torch.bfloat16)).last_hidden_state[:, 1:]
        return F.avg_pool2d(y.float().transpose(1, 2).reshape(len(y), -1, 28, 28), 4).flatten(2).transpose(1, 2)

    @torch.no_grad()
    def point_features(self, depths, images, joined=None):
        clouds = joined or [back_project(d) for d in depths]
        out = depths.new_zeros(len(clouds), self.cells ** 2, len(BANDS) + 1, 65)
        valid = [i for i, c in enumerate(clouds) if len(c[0]) >= 64]
        if not valid:
            return out.flatten(2)
        side = images.shape[1] / depths.shape[1]
        colors = []
        for i in valid:
            if joined:
                colors.append(clouds[i][2])
                continue
            v, u = ((x.float() + 0.5) * side for x in clouds[i][2:])
            colors.append(images[i][v.long(), u.long()].float())
        feats = self.point.embed([clouds[i][0] for i in valid], colors, [clouds[i][1] for i in valid])
        for i, feat in zip(valid, feats):
            p, feat = clouds[i][0], feat.clone()
            col = torch.floor((p[:, 0] / self.extent + 0.5) * self.cells).long()
            row = torch.floor((p[:, 1] / self.extent + 0.5 * self.map) * self.cells).long()
            band = torch.bucketize(p[:, 2].contiguous(), p.new_tensor(BANDS))
            inside = (col >= 0) & (col < self.cells) & (row >= 0) & (row < self.cells)
            index = ((row * self.cells + col) * (len(BANDS) + 1) + band)[inside]
            table = out[i].view(-1, 65)
            count = torch.zeros(len(table), device=p.device).index_add_(0, index, torch.ones(len(index), device=p.device))
            total = torch.zeros(len(table), 64, device=p.device).index_add_(0, index, feat[inside])
            table[:, :64] = total / count.clamp_min(1)[:, None]
            table[:, 64] = torch.log1p(count) / 5
        return out.flatten(2)

    def path_features(self, tracks, device):
        """Per cell the log number of visits and how recent the last one was. Tracks are N x 2 (right, ahead)."""
        out = torch.zeros(len(tracks), self.cells ** 2, 2)
        for grid, track in zip(out, tracks):
            track = torch.as_tensor(np.asarray(track, dtype=np.float32)).view(-1, 2)
            col, row = torch.floor((track / self.extent + 0.5) * self.cells).long().unbind(1)
            inside = (col >= 0) & (col < self.cells) & (row >= 0) & (row < self.cells)
            index, age = (row * self.cells + col)[inside], (torch.arange(1, len(track) + 1) / len(track))[inside]
            grid[:, 0] = torch.log1p(torch.bincount(index, minlength=len(grid)).float())
            grid[:, 1].scatter_reduce_(0, index, age, "amax")
        return out.to(device)

    def forward(self, observations, device):
        """One list of token tensors per observation, in prompt order."""
        depths = torch.from_numpy(np.stack([o["depth"] for o in observations])).to(device, torch.float32)
        groups = []
        with torch.autocast("cuda", enabled=False):
            if self.depth is not None:
                groups.append(self.depth_proj(self.depth_features(depths).to(self.depth_proj.weight.dtype)))
            if self.point is not None:
                images = torch.from_numpy(np.stack([o["rgb"] for o in observations])).to(device)
                joined = None
                if self.map:
                    load = lambda x, kind=torch.float32: torch.from_numpy(np.array(x)).to(device, kind)
                    joined = [join_views([(load(d), load(c, torch.uint8), r) for d, c, r in o["past"]] + [(z, c, (0, 0, 0, 0))])
                              for o, z, c in zip(observations, depths, images)]
                x = self.point_features(depths, images, joined)
                if self.map:
                    x = torch.cat([x, self.path_features([o["track"] for o in observations], device)], -1)
                x = x.to(self.point_proj.weight.dtype)
                groups.append(self.point_proj(x) + self.point_place)
        return [list(tokens) for tokens in zip(*groups)]
