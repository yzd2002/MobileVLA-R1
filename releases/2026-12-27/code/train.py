"""LoRA fine-tuning on expert-labelled closed-loop rollouts (DAgger). Start with torchrun."""
import argparse
import contextlib
import io
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mobilevla.data import (action_text, clearance_text, executed_plans, geometry_prompt, history_slots,  # noqa: E402
                            map_observation, reasoning_text, reference_paths, start_text, vln_prompt, with_reasoning)  # noqa: E402
from mobilevla.model import MobileVLA  # noqa: E402

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def read_state(path, i, use_map=False):
    """Decision ``i`` of a stored rollout with the images, depth and optional map views seen by the policy."""
    from PIL import Image
    episode = torch.load(path, weights_only=False)
    d = episode["decisions"][i]
    read = lambda data: np.asarray(Image.open(io.BytesIO(data)))
    images = [read(episode["frames"][k]) if k >= 0 else np.zeros((384, 384, 3), np.uint8)
              for k in history_slots(d["t"] + 1)]
    metres = lambda x: read(x["depth"]).astype(np.float32) / 1000
    geometry = dict(depth=metres(d), rgb=images[-1])
    if use_map:
        done = episode["decisions"][:i + 1]
        geometry.update(map_observation([x["pose"] for x in done], lambda k: (metres(done[k]), read(episode["frames"][done[k]["t"]]))))
    return d, dict(images=torch.from_numpy(np.stack(images)), geometry=geometry)


class Rollouts(Dataset):
    """One sample per decision. ``focus`` repeats decisions where the policy and the expert differ in type.

    Images alone fit the expert well, so geometry tokens would be ignored. A share ``align`` of the samples asks
    for the free distance with all images black, and a share ``blind`` hides the current image of the policy.
    """
    def __init__(self, folders, focus=1, limit=0, seed=0, stop=1, align=0.0, blind=0.0, use_map=False, paths=None):
        self.items, self.align, self.blind, self.seed, self.map = [], align, blind, seed, use_map
        self.paths = paths  # reference paths, to write the reasoning
        for folder in folders:
            for f in sorted(Path(folder).glob("*.json")):
                record = json.loads(f.read_text())
                plans = executed_plans(record["decisions"])
                for i, d in enumerate(record["decisions"]):
                    differs = d["policy"][0] != d["expert"][0]
                    repeat = (focus if differs else 1) * (stop if d["expert"][0] == 0 else 1)
                    self.items += [(str(f.with_suffix(".pt")), i, record["instruction"], plans[max(0, i - 8):i])] * repeat
        random.Random(seed).shuffle(self.items)
        if limit:
            self.items = self.items[:limit]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, i, instruction, plans = self.items[index]
        d, state = read_state(path, i, self.map)
        draw = random.Random(f"{self.seed}-{index}").random()
        if draw < self.align:
            state["images"] = torch.zeros_like(state["images"])
            return dict(state, align=True, answer=clearance_text(state["geometry"]["depth"]) + (
                start_text(state["geometry"]["track"]) if self.map else ""))
        if draw < self.align + self.blind:
            state["images"][-1] = 0
        answer = action_text(d["expert"])
        if self.paths:
            answer = with_reasoning(reasoning_text(state["geometry"]["depth"], d["pose"], *self.paths[Path(path).stem + ".json"]), answer)
        return dict(state, instruction=instruction, plans=plans, answer=answer)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--rollouts", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--history", required=True, help="JSON lines training log")
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--batch", type=int, default=8, help="Per GPU")
    p.add_argument("--micro", type=int, default=0, help="Samples per backward pass, to save memory. The update stays the same")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--projector-lr", type=float, default=2e-5)
    p.add_argument("--geometry-lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--focus", type=int, default=1)
    p.add_argument("--memory", type=int, help="Recent actions in the prompt, default as in the start model")
    p.add_argument("--cot", action="store_true", help="Learn to reason before the action, needs --data")
    p.add_argument("--data", help="Folder with datasets/, for --cot")
    p.add_argument("--stop", type=int, default=1, help="Repeat stop decisions, which are rare")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--geometry", help="JSON options for new geometry tokens")
    p.add_argument("--align", type=float, default=0.0, help="Share of free-distance questions, for geometry tokens")
    p.add_argument("--blind", type=float, default=0.0, help="Share of decisions without the current image")
    p.add_argument("--seed", type=int, default=10)
    args = p.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)

    from peft import LoraConfig, get_peft_model
    model = MobileVLA.load(args.model, device, geometry=json.loads(args.geometry) if args.geometry else None)
    model.memory = args.memory if args.memory is not None else model.memory
    model.cot = args.cot
    model.requires_grad_(False)
    model.llm = get_peft_model(model.llm, LoraConfig(r=args.rank, lora_alpha=args.rank, lora_dropout=0.0,
                                                    target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model.projector.float().requires_grad_(True)
    groups = [dict(params=[q for q in model.llm.parameters() if q.requires_grad], lr=args.lr),
              dict(params=list(model.projector.parameters()), lr=args.projector_lr)]
    if model.geometry is not None:
        for q in model.geometry.trainable():
            q.data = q.data.float()
            q.requires_grad_(True)
        groups.append(dict(params=model.geometry.trainable(), lr=args.geometry_lr))
    if args.align and model.geometry is None:
        p.error("--align needs geometry tokens")
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.95), fused=True)

    data = Rollouts(args.rollouts, args.focus, args.limit, args.seed, args.stop, args.align, args.blind,
                    use_map=model.geometry is not None and model.geometry.map,
                    paths=reference_paths(args.data) if args.cot else None)
    sampler = DistributedSampler(data, world, rank, shuffle=True, seed=args.seed, drop_last=True)
    loader = DataLoader(data, args.batch, sampler=sampler, num_workers=16, collate_fn=list, drop_last=True,
                        persistent_workers=True, prefetch_factor=4)
    steps = int(len(loader) * args.epochs)
    warmup = max(1, min(100, steps // 20))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1, (s + 1) / warmup) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / max(1, steps))))))
    ddp = DistributedDataParallel(model, device_ids=[device.index], gradient_as_bucket_view=True)
    ddp.train()
    if rank == 0:
        print(f"{len(data)} samples, {steps} steps", flush=True)
        Path(args.history).parent.mkdir(parents=True, exist_ok=True)
        log = open(args.history, "w")
    step, epoch, start, recent = 0, 0, time.time(), []
    while step < steps:
        sampler.set_epoch(epoch)
        for batch in loader:
            samples = [dict(images=s["images"], geometry=s["geometry"],
                            prompt=geometry_prompt(model.geometry) if s.get("align") else
                            vln_prompt(s["instruction"], model.cot, model.geometry, memory=model.memory, plans=s["plans"]),
                            answer_ids=model.answer_ids(s["answer"]), weights=model.token_weights(s["answer"])) for s in batch]
            size, loss = args.micro or len(samples), 0
            tokens = sum(sum(s["weights"]) for s in samples)
            for k in range(0, len(samples), size):
                part = samples[k:k + size]
                with contextlib.nullcontext() if k + size >= len(samples) else ddp.no_sync():
                    with torch.autocast("cuda", torch.bfloat16):
                        value = ddp(part) * sum(sum(s["weights"]) for s in part) / tokens  # mean over the whole batch
                    value.backward()
                loss += value.detach()
            norm = torch.nn.utils.clip_grad_norm_([q for g in groups for q in g["params"]], 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            recent.append(loss)
            if step % 20 == 0 or step == steps:
                value = torch.stack(recent).mean()
                dist.all_reduce(value)
                recent = []
                if rank == 0:
                    row = dict(step=step, steps=steps, loss=round(value.item() / world, 4), grad_norm=round(norm.item(), 3),
                               lr=schedule.get_last_lr()[0], seconds=round(time.time() - start))
                    log.write(json.dumps(row) + "\n")
                    log.flush()
            if step >= steps:
                break
        epoch += 1
    if rank == 0:
        model.llm = model.llm.merge_and_unload()
        model.save(args.output)
        print(f"saved, peak memory {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
