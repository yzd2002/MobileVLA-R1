"""Recompute a complete R2R or RxR evaluation from its logged episode metrics."""
import argparse
import gzip
import json
import math
from pathlib import Path


def official_ids(path, dataset):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        episodes = json.load(stream)["episodes"]
    ids = [str(row["episode_id"]) for row in episodes
           if dataset == "r2r" or row["instruction"]["language"] == "en-US"]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("The evaluation manifest must contain unique episode IDs")
    return set(ids)


def load_metrics(directory, expected_ids):
    episodes = {}
    for shard in sorted(directory.glob("episodes_*.jsonl")):
        with shard.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                episode_id = str(row["episode_id"])
                if episode_id in episodes:
                    raise ValueError(f"Duplicate episode {episode_id} in {shard.name}")
                episodes[episode_id] = row["metrics"]
    if episodes.keys() != expected_ids:
        missing = expected_ids - episodes.keys()
        extra = episodes.keys() - expected_ids
        raise ValueError(f"Episode coverage differs: {len(missing)} missing, {len(extra)} extra")
    return episodes


def score(episodes, dataset):
    distances, spls, alignments = [], [], []
    successes = oracle_successes = unreachable = 0
    for episode_id, metrics in episodes.items():
        distance, spl = metrics["distance_to_goal"], metrics["spl"]
        success, oracle, ndtw = metrics["success"], metrics["oracle_success"], metrics["ndtw"]
        if success not in (0, 1) or oracle not in (0, 1) or success > oracle:
            raise ValueError(f"Invalid success indicators for {episode_id}")
        if not math.isfinite(ndtw) or not 0 <= ndtw <= 1:
            raise ValueError(f"Invalid nDTW for {episode_id}")
        # The supplied RxR logs encode off-mesh goals as +inf NE and NaN SPL.
        if dataset == "rxr" and distance == math.inf and math.isnan(spl) and success == 0:
            unreachable += 1
            spl = 0.0
        else:
            if not math.isfinite(distance) or distance < 0:
                raise ValueError(f"Invalid distance for {episode_id}")
            if not math.isfinite(spl) or not 0 <= spl <= success:
                raise ValueError(f"Invalid SPL for {episode_id}")
            distances.append(distance)
        successes += int(success)
        oracle_successes += int(oracle)
        spls.append(spl)
        alignments.append(ndtw)
    count = len(episodes)
    if not distances:
        raise ValueError("No finite distances in this evaluation")
    return {
        "episodes": count, "successes": successes, "unreachable": unreachable,
        "NE_denominator": len(distances), "NE_m": math.fsum(distances) / len(distances),
        "OS_pct": 100 * oracle_successes / count, "SR_pct": 100 * successes / count,
        "SPL_pct": 100 * math.fsum(spls) / count, "nDTW_pct": 100 * math.fsum(alignments) / count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing episodes_*.jsonl")
    parser.add_argument("--dataset", choices=["r2r", "rxr"], required=True)
    parser.add_argument("--episodes", type=Path, required=True, help="Official gzipped episode JSON for the split")
    args = parser.parse_args()
    episodes = load_metrics(args.directory, official_ids(args.episodes, args.dataset))
    print(json.dumps(score(episodes, args.dataset), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
