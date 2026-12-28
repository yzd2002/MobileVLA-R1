"""Second stage: GRPO on groups of sampled closed-loop episodes. Start with torchrun.

A group holds several rollouts of the same episode, sampled from the first-stage model. With ``--credit progress``
every action is scored by the following progress along the reference path, relative to the group. With
``--credit episode`` all actions of a rollout share its normalized episode reward. The first-stage model is
both the sampling policy and the KL reference. The trained policy is the same model with a new LoRA.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mobilevla.data import action_text, reference_paths, remaining_distance, vln_prompt  # noqa: E402
from mobilevla.grpo import (episode_reward, group_advantages, grpo_loss, progress_advantages, progress_returns)  # noqa: E402  # noqa: E402
from mobilevla.model import MobileVLA  # noqa: E402
from train import LORA_TARGETS, read_state  # noqa: E402


class SampledRollouts(Dataset):
    """The policy's own actions with their advantages. Folders hold one subfolder per repeat.

    ``paths`` selects progress credit. Without it, groups with equal episode rewards carry no preference.
    """
    def __init__(self, folders, per_rollout=40, limit=0, seed=0, spread=0.05, paths=None, use_map=False):
        rng, self.items, self.groups, self.rewards, self.map = random.Random(seed), [], [0, 0], [], use_map
        for folder in folders:
            groups = {}
            for f in sorted(Path(folder).glob("*/*.json")):
                groups.setdefault(f.name, []).append((f, json.loads(f.read_text())))
            for group in groups.values():
                rewards = [episode_reward(r["metrics"]) for _, r in group]
                self.rewards += rewards
                self.groups[0] += 1
                if paths:
                    group = [(f, r) for f, r in group if math.isfinite(r["metrics"]["distance_to_goal"]) and r["decisions"]]
                    if len(group) < 2:
                        continue
                    scores = progress_advantages([progress_returns(remaining_distance(
                        [d["pose"] for d in r["decisions"]], *paths[f.name]), r["metrics"]["success"],
                        r["decisions"][-1]["policy"] == [0]) for f, r in group])
                elif len(group) < 2 or max(rewards) - min(rewards) < spread:
                    continue
                else:
                    scores = [a.expand(len(r["decisions"])) for a, (_, r) in zip(group_advantages(rewards), group)]
                self.groups[1] += 1
                for (f, record), advantage in zip(group, scores):
                    advantage = advantage.clamp(-2, 2).tolist()
                    decisions = record["decisions"]
                    plans = [d["policy"] for d in decisions]
                    own = [i for i, d in enumerate(decisions) if not d["forced"]]
                    # Long wandering episodes would otherwise dominate the update.
                    chosen = set(rng.sample(own, min(per_rollout, len(own))))
                    # Stops are rare but decide the outcome, so they count three times.
                    stops = [i for i in own if plans[i] == [0]] if paths else []
                    for i in sorted(chosen | set(stops)) + 2 * stops:
                        self.items.append((str(f.with_suffix(".pt")), i, record["instruction"], plans[max(0, i - 8):i],
                                           decisions[i].get("text") or action_text(plans[i]), advantage[i]))
        rng.shuffle(self.items)
        if limit:
            self.items = self.items[:limit]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, i, instruction, plans, answer, advantage = self.items[index]
        _, state = read_state(path, i, self.map)
        return dict(state, instruction=instruction, plans=plans, answer=answer, advantage=advantage)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--rollouts", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--history", required=True, help="JSON lines training log")
    p.add_argument("--credit", choices=("progress", "episode"), default="progress")
    p.add_argument("--data", help="Folder with datasets/, for progress credit")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch", type=int, default=8, help="Actions per GPU and backward pass")
    p.add_argument("--accumulate", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--beta", type=float, default=0.04)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--per-rollout", type=int, default=40, help="At most this many actions of one rollout")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=20)
    args = p.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)

    from peft import LoraConfig, get_peft_model
    model = MobileVLA.load(args.model, device).requires_grad_(False)
    torch.manual_seed(args.seed)
    model.llm = get_peft_model(model.llm, LoraConfig(r=args.rank, lora_alpha=args.rank, lora_dropout=0.0,
                                                    target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    params = [q for q in model.parameters() if q.requires_grad]
    for q in params:
        dist.broadcast(q.data, 0)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95), fused=True)
    data = SampledRollouts(args.rollouts, args.per_rollout, args.limit, args.seed,
                           paths=reference_paths(args.data) if args.credit == "progress" else None,
                           use_map=model.geometry is not None and model.geometry.map)
    sampler = DistributedSampler(data, world, rank, seed=args.seed, drop_last=True)
    loader = DataLoader(data, args.batch, sampler=sampler, num_workers=16, collate_fn=list, drop_last=True,
                        persistent_workers=True, prefetch_factor=4)
    steps = len(loader) * args.epochs // args.accumulate
    if rank == 0:
        print(f"{data.groups[0]} groups, {data.groups[1]} used, mean reward "
              f"{sum(data.rewards) / max(1, len(data.rewards)):.3f}, {len(data)} actions, {steps} steps", flush=True)
        Path(args.history).parent.mkdir(parents=True, exist_ok=True)
        log = open(args.history, "w")
    step, count, start, stats = 0, 0, time.time(), []
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        for batch in loader:
            if step >= steps:
                break
            samples = [dict(geometry=s["geometry"], answer_ids=model.answer_ids(s["answer"]),
                            prompt=vln_prompt(s["instruction"], model.cot, model.geometry, memory=model.memory, plans=s["plans"]))
                       for s in batch]
            with torch.autocast("cuda", torch.bfloat16):
                with torch.no_grad():
                    for s, x in zip(samples, model.encode_rgb(torch.cat([s["images"] for s in batch])).split(8)):
                        s["rgb"] = x
                    with model.llm.disable_adapter():
                        reference = model.logps(samples)
                current = model.logps(samples)
            advantages = torch.tensor([s["advantage"] for s in batch])
            loss = grpo_loss(current, reference, reference, advantages, beta=args.beta, clip=args.clip)
            (loss / args.accumulate).backward()
            with torch.no_grad():
                change = torch.stack([(c - r).sum() for c, r in zip(current, reference)])
                stats.append(torch.stack([loss.detach(), change.abs().mean(), (change * advantages.to(change)).mean()]))
            count += 1
            if count % args.accumulate:
                continue
            flat = torch.cat([q.grad.flatten() for q in params])
            dist.all_reduce(flat)
            offset = 0
            for q in params:
                q.grad.copy_(flat[offset:offset + q.numel()].view_as(q) / world)
                offset += q.numel()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            for g in optimizer.param_groups:
                g["lr"] = args.lr * min(1, (step + 1) / 20) * (1 - 0.9 * step / steps)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == steps:
                mean = torch.stack(stats).mean(0)
                dist.all_reduce(mean)
                stats = []
                if rank == 0:
                    loss, change, gain = (mean / world).tolist()
                    log.write(json.dumps(dict(step=step, steps=steps, loss=round(loss, 4), logp_change=round(change, 4),
                                              gain=round(gain, 4), grad_norm=round(norm.item(), 3),
                                              seconds=round(time.time() - start))) + "\n")
                    log.flush()
    if rank == 0:
        model.llm = model.llm.merge_and_unload()
        model.save(args.output)
        print(f"saved, peak memory {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
