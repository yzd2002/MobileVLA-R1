"""Run the documented expert-only collector on one synthetic simulator transition."""
import gzip
import json
from pathlib import Path
from queue import Queue
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "releases/2026-12-27/code"
sys.path.insert(0, str(SOURCE))
from evaluation import evaluate


class SingleTransitionWorker:
    def __init__(self):
        self.replies = Queue()
        self.actions = []
        self.observation = {
            "frames": [np.zeros((2, 2, 3), dtype=np.uint8)],
            "depth": np.ones((2, 2), dtype=np.float32),
            "pose": [0, 0, 0, 0],
        }
        self.replies.put(dict(self.observation, new=True, episode_id="1",
                              scene="scene", instruction="go forward", expert=[1]))

    def recv(self):
        return self.replies.get(timeout=10)

    def send(self, plan):
        self.actions.append(plan)
        self.replies.put(dict(self.observation, new=False, done=True, metrics={"success": 1}))
        self.replies.put(None)


class ExpertCollectionTest(unittest.TestCase):
    def test_writes_one_demonstration(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            episodes = root / "datasets/R2R_VLNCE_v1-3_preprocessed/train/train.json.gz"
            episodes.parent.mkdir(parents=True)
            with gzip.open(episodes, "wt", encoding="utf-8") as stream:
                json.dump({"episodes": [{"episode_id": 1, "scene_id": "scene"}]}, stream)

            worker = SingleTransitionWorker()
            argv = [
                "evaluate.py", "--model", "unused", "--sim-python", "unused",
                "--data", folder, "--output", str(root / "eval"),
                "--collect", "demo", "--split", "train", "--expert-ratio", "1",
                "--workers", "1", "--rank", "0", "--world", "1",
            ]
            with patch.object(evaluate, "Worker", return_value=worker), patch.object(sys, "argv", argv):
                evaluate.main()
            self.assertEqual(worker.actions, [[1]])
            self.assertTrue((root / "rollouts/demo/r2r_1.pt").is_file())
            result = json.loads((root / "eval/episodes_0.jsonl").read_text())
            self.assertEqual(result["metrics"]["success"], 1)


if __name__ == "__main__":
    unittest.main()
