import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

spec = importlib.util.spec_from_file_location("scale", Path(__file__).parents[1] / "scripts" / "scale.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ScaleTest(unittest.TestCase):
    def test_change_is_scaled(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for name, value in (("a", 1.0), ("b", 1.5)):
                (d / name / "llm").mkdir(parents=True)
                save_file({"x": torch.full((2, 2), value), "same": torch.ones(2)}, d / name / "llm" / "m.safetensors")
            self.assertEqual(module.scale(d / "a", d / "b", 2.0, d / "c"), 1)
            out = load_file(d / "c" / "llm" / "m.safetensors")
            self.assertTrue(torch.allclose(out["x"], torch.full((2, 2), 2.0)))
            self.assertTrue(torch.equal(out["same"], torch.ones(2)))


if __name__ == "__main__":
    unittest.main()
