"""Scale the weight change of a training stage: OUTPUT = START + FACTOR * (END - START).

    python scripts/scale.py --start runs/sft --end runs/grpo --factor 2 --output runs/grpo_x2

Only the language model is scaled. All other files are copied from END.
"""
import argparse
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file


def scale(start, end, factor, output):
    start, end, output = Path(start), Path(end), Path(output)
    shutil.copytree(end, output, dirs_exist_ok=True)
    before = {}
    for f in (start / "llm").glob("*.safetensors"):
        before.update(load_file(f))
    changed = 0
    for f in (end / "llm").glob("*.safetensors"):
        shard = load_file(f)
        for name, after in shard.items():
            a = before[name].float()
            delta = after.float() - a
            if delta.abs().max() > 0:
                shard[name] = (a + factor * delta).to(after.dtype).contiguous()
                changed += 1
        save_file(shard, output / "llm" / f.name, metadata={"format": "pt"})
    return changed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", required=True, help="model before the stage")
    p.add_argument("--end", required=True, help="model after the stage")
    p.add_argument("--factor", type=float, default=2.0)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    print(f"{scale(args.start, args.end, args.factor, args.output)} tensors scaled")
