import importlib.util
import unittest
from pathlib import Path

import torch

spec = importlib.util.spec_from_file_location("adapter", Path(__file__).parents[1] / "scripts" / "adapter.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class AdapterTest(unittest.TestCase):
    def test_every_bit_is_restored(self):
        torch.manual_seed(0)
        base = (torch.randn(96, 64) * 0.02).to(torch.bfloat16)
        target = (base.float() + torch.randn(96, 4) @ torch.randn(4, 64) * 1e-3).to(torch.bfloat16)
        target[0, 0], target[0, 1], target[1, 0], target[1, 1] = -0.0, 0.0, -3e30, 3e30
        out = module.decode(base, module.encode(base, target))
        self.assertTrue(torch.equal(out.view(torch.int16), target.view(torch.int16)))


if __name__ == "__main__":
    unittest.main()
