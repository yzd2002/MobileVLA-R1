"""Store a trained model as a small lossless difference to NaVILA, and rebuild the exact model from it.

    python scripts/adapter.py extract --base base/navila --model ckpt --adapter adapter
    python scripts/adapter.py merge   --base base/navila --adapter adapter --output ckpt

LoRA training changes every linear layer by a low-rank matrix plus the rounding of the stored bfloat16 weights.
The low-rank part is kept as 8-bit factors with power-of-two scales, so its product is exact in double precision and
the same on every device. The rest is a small integer per weight, compressed with zlib. Merging restores every bit.
"""
import argparse
import json
import shutil
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

FILES = ("policy.json", "geometry.json", "geometry.safetensors")


def copy_small(source, target):
    """Everything except the weights of the language model and the vision tower, which come from NaVILA."""
    source, target = Path(source), Path(target)
    files = [source / f for f in FILES] + list((source / "mm_projector").iterdir())
    files += list((source / "llm").glob("*.json")) + list((source / "vision_tower").glob("*.json"))
    for f in files:
        if f.is_file():
            (target / f.relative_to(source)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, target / f.relative_to(source))


class Weights:
    """Tensors of a sharded checkpoint by name."""
    def __init__(self, folder):
        self.folder = Path(folder)
        self.files = json.loads((self.folder / "model.safetensors.index.json").read_text())["weight_map"]

    def __getitem__(self, name):
        with safe_open(self.folder / self.files[name], "pt") as f:
            return f.get_tensor(name)


def low_rank(delta, limit=304):
    """Factors of the part of ``delta`` above the rounding noise of the stored weights."""
    u, s, v = torch.svd_lowrank(delta, q=min(limit, *delta.shape), niter=4)
    rank = int((s > 1.25 * s[-1]).sum())
    return u[:, :rank] * s[:rank].sqrt(), v[:, :rank] * s[:rank].sqrt()


def quantize(x):
    """8-bit columns and the exponent of their power-of-two scale."""
    top = x.abs().amax(0).clamp_min(1e-30) if x.shape[1] else x.new_zeros(0)
    exponent = torch.ceil(torch.log2(top / 127))
    return torch.round(x / 2 ** exponent).clamp(-127, 127).to(torch.int8), exponent.to(torch.int8)


def predict(base, left, right, el, er):
    """Base weights plus the low-rank change, rounded to bfloat16."""
    scale = 2.0 ** (el.double() + er.double())
    return (base.double() + (left.double() * scale) @ right.double().T).float().to(torch.bfloat16)


def order(x):
    """Position of a bfloat16 value in the sorted list of all values."""
    i = x.contiguous().view(torch.int16).int()
    return torch.where(i < 0, -32769 - i, i)


def value(k):
    return torch.where(k < 0, -32769 - k, k).to(torch.int16).view(torch.bfloat16)


def pack(residual):
    d = residual.to(torch.int16).cpu().numpy().ravel()  # wraps around, as does unpack
    z = ((d.astype(np.int32) << 1) ^ (d.astype(np.int32) >> 15)).astype(np.uint16)  # small numbers first
    c = zlib.compressobj(9, zlib.DEFLATED, 15, 9, zlib.Z_HUFFMAN_ONLY)
    parts = c.compress((z & 255).astype(np.uint8).tobytes()) + c.flush(), zlib.compress((z >> 8).astype(np.uint8).tobytes(), 6)
    return [torch.frombuffer(bytearray(p), dtype=torch.uint8) for p in parts]


def unpack(low, high, shape):
    low, high = (np.frombuffer(zlib.decompress(x.numpy().tobytes()), np.uint8).astype(np.int32) for x in (low, high))
    z = low | (high << 8)
    return torch.from_numpy((z >> 1) ^ -(z & 1)).reshape(shape)


def encode(base, target):
    left, right = low_rank(target.float() - base.float())
    (left, el), (right, er) = quantize(left), quantize(right)
    low, high = pack(order(target) - order(predict(base, left, right, el, er)))
    return {"left": left, "right": right, "el": el, "er": er, "low": low, "high": high}


def decode(base, part, device="cpu"):
    guess = predict(base.to(device), *(part[k].to(device) for k in ("left", "right", "el", "er")))
    k = order(guess).cpu() + unpack(part["low"], part["high"], base.shape)
    return value((k + 32768) % 65536 - 32768)


def extract(args):
    base, model, out = Weights(Path(args.base) / "llm"), Weights(Path(args.model) / "llm"), Path(args.adapter)
    out.mkdir(parents=True, exist_ok=True)

    def one(name):
        a, b = base[name], model[name]
        if torch.equal(a, b):
            return {}
        if a.ndim != 2 or b.dtype != torch.bfloat16:
            raise ValueError(f"{name} is not a bfloat16 linear layer")
        return {f"{name}.{k}": v.cpu().contiguous() for k, v in encode(a.to(args.device), b.to(args.device)).items()}

    low_rank(torch.eye(8, device=args.device))  # loads the linear algebra library before the threads need it
    state = {}
    with ThreadPoolExecutor(args.threads) as pool:
        for part in pool.map(one, model.files):
            state.update(part)
    save_file(state, out / "llm_adapter.safetensors")
    copy_small(args.model, out)
    print(f"{len(state) // 6} layers, {sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 2**30:.2f} GiB")


def merge(args):
    base, adapter, out = Path(args.base), Path(args.adapter), Path(args.output)
    state = load_file(adapter / "llm_adapter.safetensors")
    (out / "llm").mkdir(parents=True, exist_ok=True)
    for f in (base / "llm").iterdir():
        if f.suffix != ".safetensors":
            shutil.copy(f, out / "llm")
            continue
        shard = load_file(f)
        names = [n for n in shard if f"{n}.left" in state]
        with ThreadPoolExecutor(args.threads) as pool:
            parts = pool.map(lambda n: decode(shard[n], {k: state[f"{n}.{k}"] for k in ("left", "right", "el", "er", "low", "high")}, args.device), names)
            shard.update(zip(names, parts))
        save_file(shard, out / "llm" / f.name, metadata={"format": "pt"})
    shutil.copytree(base / "vision_tower", out / "vision_tower", dirs_exist_ok=True)
    copy_small(adapter, out)
    print(f"Full model in {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("extract", "merge"))
    p.add_argument("--base", required=True, help="NaVILA checkpoint")
    p.add_argument("--adapter", required=True)
    p.add_argument("--model", help="Full model to extract from")
    p.add_argument("--output", help="Folder of the merged model")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    if not (args.model if args.command == "extract" else args.output):
        p.error("extract needs --model, merge needs --output")
    (extract if args.command == "extract" else merge)(args)
