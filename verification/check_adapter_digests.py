"""Compare every reconstructed language-model tensor with the independent audit."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from safetensors import safe_open
import torch


def verify(checkpoint, manifest):
    index = json.loads((checkpoint / "llm/model.safetensors.index.json").read_text())
    names = {entry["name"] for entry in manifest}
    if len(names) != len(manifest) or names != set(index["weight_map"]):
        raise ValueError("The checkpoint index and audit manifest must contain the same unique tensor names")
    shards = defaultdict(list)
    for entry in manifest:
        shards[index["weight_map"][entry["name"]]].append(entry)

    for filename, entries in shards.items():
        with safe_open(checkpoint / "llm" / filename, framework="pt", device="cpu") as shard:
            for entry in entries:
                tensor = shard.get_tensor(entry["name"])
                if entry["dtype"] != "BF16" or tensor.dtype != torch.bfloat16 or list(tensor.shape) != entry["shape"]:
                    raise ValueError(f"Unexpected dtype or shape for {entry['name']}")
                # Serialize each bfloat16 bit pattern in little-endian, row-major order.
                bits = tensor.contiguous().view(torch.int16).numpy().astype("<i2", copy=False)
                if sha256(bits).hexdigest() != entry["sha256"]:
                    raise ValueError(f"Checksum differs for {entry['name']}")
    return len(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Merged checkpoint containing llm/")
    args = parser.parse_args()
    manifest_path = Path(__file__).with_name("adapter_sha256.json")
    checked = verify(args.checkpoint, json.loads(manifest_path.read_text()))
    print(f"Verified {checked} language-model tensors")
