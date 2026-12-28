"""Closed-loop VLN-CE evaluation: batched policy inference over parallel Habitat workers.

One process per GPU. Results are appended per episode, so an interrupted run resumes.
"""
import argparse
import json
import math
import os
import pickle
import queue
import random
import re
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mobilevla.data import action_text, clearance, history_slots, map_observation, vln_prompt, with_reasoning  # noqa: E402
from mobilevla.actions import LoopGuard, habitat_plan  # noqa: E402

METRICS = dict(distance_to_goal="NE", oracle_success="OS", success="SR", spl="SPL", ndtw="nDTW")


def list_episodes(data, dataset, split):
    import gzip
    if dataset == "r2r":
        path = f"{data}/datasets/R2R_VLNCE_v1-3_preprocessed/{split}/{split}.json.gz"
        return [(e["scene_id"], str(e["episode_id"])) for e in json.load(gzip.open(path))["episodes"]]
    path = f"{data}/datasets/RxR_VLNCE_v0/{split}/{split}_guide.json.gz"
    return [(e["scene_id"], str(e["episode_id"])) for e in json.load(gzip.open(path))["episodes"] if e["instruction"]["language"] == "en-US"]


class Worker:
    def __init__(self, python, args, ids, tag, gpu):
        self.list = Path(args.output) / f"ids_{tag}.json"
        self.list.write_text(json.dumps(ids))
        env = dict(os.environ, PYTHONPATH="", MAGNUM_LOG="quiet", HABITAT_SIM_LOG="quiet", GLOG_minloglevel="2")
        self.log = open(Path(args.output) / f"sim_{tag}.log", "w")
        self.p = subprocess.Popen([python, "-u", str(ROOT / "evaluation/sim_worker.py"), "--dataset", args.dataset,
                                   "--split", args.split, "--data", args.data, "--episodes", str(self.list), "--gpu", str(gpu), "--max-steps", str(args.max_steps)]
                                  + (["--expert"] if args.collect else []),
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env)

    def recv(self):
        head = self.p.stdout.read(8)
        if len(head) < 8:
            raise RuntimeError(f"Simulator stopped, see {self.log.name}")
        return pickle.loads(self.p.stdout.read(struct.unpack("<Q", head)[0]))

    def send(self, obj):
        data = pickle.dumps(obj, protocol=4)
        self.p.stdin.write(struct.pack("<Q", len(data)) + data)
        self.p.stdin.flush()


def read_all(k, worker, inbox):
    try:
        while True:
            message = worker.recv()
            inbox.put((k, message))
            if message is None:
                return
    except Exception as error:
        inbox.put((k, error))


def take(inbox, enough, patience=0.05):
    """Block for one message, then wait briefly for a larger batch."""
    items, end = [inbox.get()], time.time() + patience
    while True:
        try:
            left = end - time.time()
            items.append(inbox.get_nowait() if len(items) >= enough or left <= 0 else inbox.get(timeout=left))
        except queue.Empty:
            return items


@torch.no_grad()
def cache_frames(model, states):
    """Encode every frame once per episode."""
    if not hasattr(model, "black"):
        model.black = model.encode_rgb(torch.zeros(1, 384, 384, 3, dtype=torch.uint8))[0]
    new = [(s, f) for s in states for f in s["history"][len(s["tokens"]):]]
    for i in range(0, len(new), 64):
        part = new[i:i + 64]
        for (s, _), t in zip(part, model.encode_rgb(torch.from_numpy(np.stack([f for _, f in part])))):
            s["tokens"].append(t.clone())


def record(state, plan, ratio, rng):
    """Save the expert label for this state and choose what to execute."""
    expert = state.get("expert")
    if not expert:
        return None  # The goal cannot be reached from here.
    state.setdefault("decisions", []).append(dict(t=len(state["history"]) - 1, expert=expert, policy=plan, pose=state.get("pose"),
                                                  depth=state["depth"]))
    if expert == [0]:
        # Sometimes let the policy walk past the goal, so that it also sees the states where it should have stopped.
        state["passed"] = state.get("passed", 0) + 1
        return plan if plan != [0] and ratio < 1 and state["passed"] <= 4 and rng.random() < 0.7 else expert
    # A premature stop is labelled as an error, then the expert moves on.
    return expert if plan == [0] or rng.random() < ratio else plan


def store(args, state, metrics=None):
    """One file per episode: JPEG frames, millimetre PNG depth and labels, and the result of a sampled rollout."""
    import io
    from PIL import Image

    def encode(array, kind, **options):
        buffer = io.BytesIO()
        Image.fromarray(array).save(buffer, kind, **options)
        return buffer.getvalue()

    decisions = [dict(d, depth=encode((d["depth"] * 1000).astype(np.uint16), "PNG")) for d in state.get("decisions", [])]
    if decisions:
        torch.save(dict(dataset=args.dataset, split=args.split, episode_id=state["episode_id"], instruction=state["instruction"],
                        scene=Path(state["scene"]).stem, frames=[encode(f, "JPEG", quality=92) for f in state["history"]],
                        decisions=decisions), args.collect / f"{args.dataset}_{state['episode_id']}.pt")
        # Labels are repeated in a small file, so that the trainer can index them without reading images.
        light = [dict(t=d["t"], expert=[int(x) for x in d["expert"] or []], policy=d["policy"], pose=d["pose"],
                      **{k: d[k] for k in ("forced", "text") if k in d}) for d in decisions]
        (args.collect / f"{args.dataset}_{state['episode_id']}.json").write_text(json.dumps(dict(
            instruction=state["instruction"], decisions=light, **({"metrics": metrics} if metrics else {}))))


def confirm_stops(model, samples, answers, states, tokens, share, draws=8):
    """A wrong stop cannot be undone. Before a stop, draw several answers and stop only if enough of them agree.

    Otherwise the most frequent other action replaces the stop, with the reasoning that led to it.
    """
    ask = [i for i, a in enumerate(answers) if habitat_plan(a) == ([0], True)]
    if not ask:
        return
    drawn = [text for text, _ in model.generate([samples[i] for i in ask], tokens, 1.0, repeats=draws)]
    for n, i in enumerate(ask):
        texts = [t for t in drawn[n * draws:(n + 1) * draws] if habitat_plan(t)[1]]
        moves = [tuple(habitat_plan(t)[0]) for t in texts if habitat_plan(t)[0] != [0]]
        agree = 1 - len(moves) / max(1, len(texts))
        states[i].setdefault("stops", []).append([len(states[i]["said"]), round(agree, 3)])
        if moves and agree < share:
            best = max(sorted(set(moves)), key=moves.count)
            answers[i] = next(t for t in texts if tuple(habitat_plan(t)[0]) == best)


def summarize(output):
    rows = {}
    for f in sorted(Path(output).glob("episodes_*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            rows[f.name, r["episode_id"]] = r
    n = len(rows)
    out = dict(episodes=n)
    for key, name in METRICS.items():
        v = [r["metrics"][key] for r in rows.values() if key in r["metrics"]]
        out[name] = round(float(np.mean(v)) * (1 if name == "NE" else 100), 2) if v else None
    out["invalid"] = sum(r["invalid"] for r in rows.values())
    out["steps"] = round(float(np.mean([r["steps"] for r in rows.values()])), 1) if n else None
    if n:
        sr = out["SR"] / 100
        out["SR_95ci"] = round(196 * math.sqrt(sr * (1 - sr) / n), 1)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--dataset", choices=("r2r", "rxr"), default="r2r")
    p.add_argument("--split", default="val_unseen")
    p.add_argument("--limit", type=int, default=0, help="Evenly spaced subset, 0 for all episodes")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--rank", type=int, default=int(os.getenv("SLURM_PROCID", 0)))
    p.add_argument("--world", type=int, default=int(os.getenv("SLURM_NTASKS", 1)))
    p.add_argument("--max-new-tokens", type=int, default=0)
    p.add_argument("--summary", action="store_true")
    p.add_argument("--guard", choices=("forward", "sample"), help="Leave dead ends, see LoopGuard")
    p.add_argument("--confirm", type=float, default=0.0, metavar="SHARE",
                   help="Stop only if this share of 8 sampled answers also stops")
    p.add_argument("--blackout", type=float, default=0.0, metavar="P", help="Chance that the current image is black at a decision")
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--collect", help="Training split only: store expert-labelled policy rollouts in DATA/rollouts/NAME", metavar="NAME")
    p.add_argument("--expert-ratio", type=float, default=0.0, help="Chance of executing the expert action")
    p.add_argument("--sample", type=float, default=0.0, metavar="T", help="With --collect: each process runs the same episodes "
                   "once with its own sampled actions, stored in NAME/RANK for the second stage")
    p.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("K", "N"), help="Use every N-th episode from K")
    p.add_argument("--seed", type=int, default=10)
    args = p.parse_args()
    if args.summary:
        print(json.dumps(summarize(args.output)))
        return
    Path(args.output).mkdir(parents=True, exist_ok=True)
    ids = list_episodes(args.data, args.dataset, args.split)
    if args.limit and args.limit < len(ids):
        ids = [ids[i * len(ids) // args.limit] for i in range(args.limit)]
    if args.collect:
        args.collect = Path(args.data) / "rollouts" / args.collect
        if args.sample:
            args.collect /= str(args.rank)
        args.collect.mkdir(parents=True, exist_ok=True)
        if args.split != "train":
            raise SystemExit("Rollouts for training may only come from the training split")
        random.Random(args.seed).shuffle(ids)
        ids = ids[args.part[0]::args.part[1]]
    elif args.sample:
        raise SystemExit("--sample needs --collect")
    share, shares = (0, 1) if args.sample else (args.rank, args.world)
    pattern = f"episodes_{args.rank}.jsonl" if args.sample else "episodes_*.jsonl"
    done = {json.loads(x)["episode_id"] for f in Path(args.output).glob(pattern) for x in open(f)}
    # Contiguous chunks of a scene-sorted list keep the number of scene loads small.
    ids = [i for _, i in sorted(ids) if i not in done]
    total = min(args.workers * shares, len(ids))
    chunks = [ids[len(ids) * k // total:len(ids) * (k + 1) // total] for k in range(share, total, shares)]
    ids = sum(chunks, [])
    result = Path(args.output) / f"episodes_{args.rank}.jsonl"
    print(f"rank {args.rank}: {len(ids)} episodes to run", flush=True)
    if not ids:
        return
    from mobilevla.model import MobileVLA
    model = None if args.collect and args.expert_ratio >= 1 else MobileVLA.load(args.model, "cuda")
    count = len(chunks)
    workers = [Worker(args.sim_python, args, c, f"{args.rank}_{k}", int(os.getenv("SIM_GPU", 0))) for k, c in enumerate(chunks)]
    # A slow scene load delays only its own worker: every worker has a reader thread.
    inbox = queue.Queue()
    for k, w in enumerate(workers):
        threading.Thread(target=read_all, args=(k, w, inbox), daemon=True).start()
    states, active, start, finished = [None] * count, count, time.time(), 0
    rng = random.Random(args.seed + args.rank)
    torch.manual_seed(args.seed + args.rank)
    tokens = args.max_new_tokens or (128 if model is not None and model.cot else 32)
    with open(result, "a") as sink:
        while active:
            ready = []
            for k, message in take(inbox, max(1, active // 2)):
                if isinstance(message, Exception):
                    raise message
                if message is None:
                    active -= 1
                    continue
                if message["new"]:
                    states[k] = dict(message, history=list(message["frames"]), tokens=[], memory=LoopGuard(), plans=[], steps=0, invalid=0, said=[])
                    ready.append(k)
                    continue
                s = states[k]
                s["memory"].executed(*s["last"], message["frames"][-1])
                s["history"] += message["frames"]
                s["steps"] += len(message["frames"])
                s["depth"], s["expert"], s["pose"] = message["depth"], message.get("expert"), message.get("pose")
                if not message["done"]:
                    ready.append(k)
                    continue
                if args.sample:
                    store(args, s, message["metrics"])
                elif args.collect and (message["metrics"]["success"] or s.get("passed")):  # some goals cannot be reached on the mesh
                    store(args, s)
                sink.write(json.dumps(dict(episode_id=s["episode_id"], metrics=message["metrics"], steps=s["steps"],
                                           invalid=s["invalid"], redone=s.get("redone", 0), answers=s["said"], truth=s.get("truth"),
                                           stops=s.get("stops"))) + "\n")
                sink.flush()
                states[k] = None
                finished += 1
                if finished % 20 == 0:
                    print(f"rank {args.rank}: {finished}/{len(ids)} in {time.time() - start:.0f}s {summarize(args.output)}", flush=True)
            if not ready:
                continue
            if args.collect and args.expert_ratio >= 1:  # plain demonstrations need no policy
                for k in ready:
                    workers[k].send(record(states[k], states[k]["expert"], 1, rng) or [0])
                continue
            cache_frames(model, [states[k] for k in ready])
            samples = []
            for k in ready:
                s = states[k]
                rgb = [s["tokens"][i] if i >= 0 else model.black for i in history_slots(len(s["history"]))]
                # The draw depends only on the episode and the decision, so every model loses the same images.
                if args.blackout and random.Random(f"{args.seed}-{s['episode_id']}-{len(s['said'])}").random() < args.blackout:
                    rgb[-1] = model.black
                geometry = dict(depth=s["depth"], rgb=s["history"][-1])
                if model.geometry is not None and model.geometry.map:
                    seen = s.setdefault("seen", [])
                    seen.append((s["depth"], len(s["history"]) - 1, s["pose"]))
                    geometry.update(map_observation([p for *_, p in seen], lambda i: (seen[i][0], s["history"][seen[i][1]])))
                samples.append(dict(rgb=torch.stack(rgb),
                                    prompt=vln_prompt(s["instruction"], model.cot, model.geometry, memory=model.memory, plans=s["plans"]),
                                    geometry=geometry))
            answers = [text for text, _ in model.generate(samples, tokens, args.sample)]
            if args.confirm:
                confirm_stops(model, samples, answers, [states[k] for k in ready], tokens, args.confirm)
            forced = set()
            if args.guard:
                again = [(i, c) for i, k in enumerate(ready) if (c := states[k]["memory"].permitted(habitat_plan(answers[i])[0]))]
                if again:
                    options = [LoopGuard.FORWARD + LoopGuard.TURNS if args.guard == "sample" else c for _, c in again]
                    chosen = model.generate([samples[i] for i, _ in again], tokens, float(args.guard == "sample"),
                                            choices=[[with_reasoning(answers[i][:answers[i].find("</think>") + 8], action_text(plan))
                                                      if "</think>" in answers[i] else action_text(plan) for plan in c]
                                                     for (i, _), c in zip(again, options)])
                    for (i, _), (text, _) in zip(again, chosen):
                        answers[i] = text
                        forced.add(i)
                        states[ready[i]]["redone"] = states[ready[i]].get("redone", 0) + 1
            for i, (k, text) in enumerate(zip(ready, answers)):
                plan, valid = habitat_plan(text)
                states[k]["invalid"] += not valid
                states[k]["said"].append(text)
                if model.cot:  # position, heading and free distances, to check the reasoning afterwards
                    truth = [round(float(x), 3) for x in [*(states[k].get("pose") or [])[:4], *clearance(states[k]["depth"])]]
                    states[k].setdefault("truth", []).append(truth)
                if args.sample:  # the guard's choices are not the policy's own
                    states[k].setdefault("decisions", []).append(dict(
                        t=len(states[k]["history"]) - 1, expert=states[k].get("expert"), policy=plan, pose=states[k].get("pose"),
                        depth=states[k]["depth"], forced=i in forced or not valid, text=text))
                elif args.collect:
                    plan = record(states[k], plan, args.expert_ratio, rng) or [0]
                states[k]["last"] = (plan, states[k]["history"][-1])
                states[k]["plans"].append(plan)
                workers[k].send(plan)
    print(f"rank {args.rank}: finished in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
