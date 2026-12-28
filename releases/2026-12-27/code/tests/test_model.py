"""Token layout, padding and checkpoint round trip on a tiny random model."""
import tempfile
import types
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, SiglipVisionConfig, SiglipVisionModel
except ImportError:
    torch = None


class Tokenizer:
    """One token per character, with a beginning token as in the real tokenizer."""
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=True):
        return types.SimpleNamespace(input_ids=[1] * add_special_tokens + [3 + ord(c) % 90 for c in text])

    def convert_tokens_to_ids(self, token):
        return 2

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(map(str, ids))

    def save_pretrained(self, path):
        pass


def tiny():
    from mobilevla.model import DownsampleProjector, MobileVLA
    torch.manual_seed(0)
    llm = LlamaForCausalLM(LlamaConfig(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                       num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=4096,
                                       pad_token_id=0, bos_token_id=1, eos_token_id=2))
    vision = SiglipVisionModel(SiglipVisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                                  num_attention_heads=2, image_size=384, patch_size=14))
    return MobileVLA(llm, vision, DownsampleProjector(16, 32), Tokenizer()).eval()


@unittest.skipIf(torch is None, "needs PyTorch and Transformers")
class ModelTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny()
        images = torch.randint(0, 255, (2, 384, 384, 3), dtype=torch.uint8)
        self.samples = [dict(images=images, prompt="a<image>b<image>cd", answer_ids=[5, 6, 2]),
                        dict(images=images.flip(0), prompt="a<image>b<image>a longer question", answer_ids=[9, 2])]

    def test_padding_does_not_change_probabilities(self):
        with torch.no_grad():
            both = self.model.logps(self.samples)
            alone = [self.model.logps([s])[0] for s in self.samples]
        for a, b in zip(both, alone):
            torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
        self.assertEqual([len(x) for x in both], [3, 2])

    def test_image_slots_and_cached_tokens(self):
        rows, labels = self.model.embed(self.samples)
        self.assertEqual(len(rows[0]), 2 * 196 + 2 + 1 + 2 + 3)
        self.assertEqual(int((labels[0] != -100).sum()), 3)
        cached = [dict(s, rgb=self.model.encode_rgb(s["images"])) for s in self.samples]
        torch.testing.assert_close(self.model.embed(cached)[0][1], rows[1], atol=1e-5, rtol=1e-5)
        with self.assertRaises(ValueError):
            self.model.embed([dict(self.samples[0], prompt="only <image>")])

    def test_choices_restrict_the_answer(self):
        for text, ids in self.model.generate(self.samples, 8, choices=[["ab", "ac"], ["zz"]]):
            self.assertIn(ids, [self.model.answer_ids(t) for t in ("ab", "ac", "zz")])

    def test_draft_decoding_equals_plain_decoding(self):
        plain = [ids for _, ids in self.model.generate(self.samples, 24)]
        self.model.cot = True
        for draft in ([], plain[0], plain[1], plain[0][:9] + [7] * 15):
            self.model.draft = draft
            self.assertEqual([ids for _, ids in self.model.generate(self.samples, 24)], plain)
        self.model.eos = [plain[0][5], 2]  # one row ends first
        plain = [ids[:ids.index(self.model.eos[0]) + 1] if self.model.eos[0] in ids else ids for ids in plain]
        self.assertEqual([ids for _, ids in self.model.generate(self.samples, 24)], plain)

    def test_gradient_reaches_projector_but_not_vision(self):
        self.model(self.samples).backward()
        self.assertTrue(any(p.grad is not None for p in self.model.projector.parameters()))
        self.assertTrue(all(p.grad is None for p in self.model.vision.parameters()))

    def test_checkpoint_has_no_local_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.model.save(tmp)
            for f in Path(tmp).rglob("*.json"):
                self.assertNotIn("_name_or_path", f.read_text())


class HistoryTests(unittest.TestCase):
    def test_history_and_wording(self):
        try:
            from mobilevla.data import action_text, history_slots
            slots = history_slots(3)
        except ImportError:
            self.skipTest("needs NumPy")
        from mobilevla.actions import habitat_plan
        self.assertEqual(slots, [-1, -1, -1, -1, -1, 0, 1, 2][:len(slots)])
        self.assertEqual(history_slots(80)[-1], 79)
        self.assertEqual(history_slots(80)[0], 0)
        for plan in ([0], [1], [1, 1, 1], [2, 2], [3, 3, 3]):
            self.assertEqual(habitat_plan(action_text(plan)), (plan, True))


class ActionTextTests(unittest.TestCase):
    def test_executed_plans_are_recovered_from_poses(self):
        from mobilevla.data import executed_plans, vln_prompt
        d = [dict(t=0, policy=[2, 2], expert=[3], pose=[0, 0, 0, 0.0, 0]), dict(t=1, policy=[1], expert=[1], pose=[0, 0, 0, -0.262, 0]),
             dict(t=2, policy=[2] * 3, expert=[1], pose=[0, 0, -.25, -0.262, 0]), dict(t=5, policy=[0], expert=[0], pose=[0, 0, -.25, 0.523, 1])]
        plans = executed_plans(d)
        self.assertEqual(plans, [[3], [1], [2, 2, 2]])
        text = vln_prompt("go", memory=2, plans=plans)
        self.assertIn("oldest first, are: move forward 25 cm, turn left 45 degree. ", text)
        self.assertNotIn("recent actions", vln_prompt("go", plans=plans))


class LoopGuardTests(unittest.TestCase):
    def test_second_reversal_and_full_circle_lead_forward(self):
        from mobilevla.actions import LoopGuard
        m = LoopGuard()
        m.executed([2] * 3)
        self.assertIsNone(m.permitted([3]))
        m.executed([3])
        self.assertIsNone(m.permitted([3] * 3))
        self.assertEqual(m.permitted([2] * 3), m.FORWARD)
        m.executed([1])
        self.assertIsNone(m.permitted([2]))
        m.executed([2] * 24)
        self.assertEqual(m.permitted([2]), m.FORWARD)

    @unittest.skipIf(torch is None, "needs NumPy")
    def test_unchanged_image_means_blocked(self):
        from mobilevla.actions import LoopGuard
        image = np.full((4, 4, 3), 200, np.uint8)
        m = LoopGuard()
        m.executed([1] * 3, image, image.copy())
        self.assertEqual(m.permitted([1]), m.TURNS)
        m.executed([2])
        self.assertIsNone(m.permitted([1]))
        m.executed([1], image, image // 2)
        self.assertIsNone(m.permitted([1]))


@unittest.skipIf(torch is None, "needs PyTorch")
class GeometryTests(unittest.TestCase):
    def test_flat_wall_projects_to_a_plane_facing_the_camera(self):
        from mobilevla.geometry import back_project
        points, normals, _, _ = back_project(torch.full((64, 64), 2.0))
        self.assertTrue(torch.allclose(points[:, 1], torch.tensor(2.0)))
        self.assertTrue((normals[:, 1] < -0.99).all())
        self.assertAlmostEqual(points[:, 0].max().item(), 2.0, delta=0.1)


class MapTests(unittest.TestCase):
    def test_relative_pose(self):
        import math
        from mobilevla.data import relative_pose, start_text
        here = [0, 0, 0, math.pi / 2]  # facing -x, so -z is to the right
        for got, want in zip(relative_pose([-2, 0.5, -1, math.pi], here), (1, 2, 0.5, math.pi / 2)):
            self.assertAlmostEqual(got, want)
        self.assertEqual(start_text([(-1, -2)]), " The start is 2.0 m behind and 1.0 m to the left.")

    @unittest.skipIf(torch is None, "needs PyTorch")
    def test_views_of_one_wall_agree(self):
        """A wall 4 m ahead stays in place after one metre forward, and moves to the right after a left turn."""
        import math
        from mobilevla.data import map_observation
        from mobilevla.geometry import join_views
        rgb = torch.zeros(384, 384, 3, dtype=torch.uint8)
        wall = lambda metres: torch.full((256, 256), float(metres))
        obs = map_observation([[0, 0, 0, 0], [0, 0, -1, 0]], lambda i: (wall(4), rgb))
        (_, _, move), = obs["past"]
        points, normals, _ = join_views([(wall(4), rgb, move), (wall(3), rgb, (0, 0, 0, 0))])
        self.assertTrue((points[:, 1] - 3).abs().max() < 1e-4)
        turned = map_observation([[0, 0, 0, 0], [0, 0, 0, math.pi / 2]], lambda i: (wall(4), rgb))["past"][0][2]
        points, normals, _ = join_views([(wall(4), rgb, turned), (torch.zeros(256, 256), rgb, (0, 0, 0, 0))])
        self.assertTrue((points[:, 0] - 4).abs().max() < 1e-4)
        self.assertTrue((normals[:, 0] + 1).abs().max() < 1e-4)


class ReasoningTests(unittest.TestCase):
    def test_reasoning_states_the_route_and_keeps_the_action_readable(self):
        import math
        import numpy as np
        from mobilevla.actions import habitat_plan
        from mobilevla.data import next_waypoint, reasoning_text, with_reasoning
        path, goal = [[0, 0, 0], [0, 0, -4], [-4, 0, -4]], [-4, 0, -4]
        pose = [0, 0, -4, 0, 2]  # at the corner, the route turns left
        right, ahead = next_waypoint(pose, path, goal)
        self.assertAlmostEqual(right, -2)
        self.assertAlmostEqual(ahead, 0)
        text = with_reasoning(reasoning_text(np.full((256, 256), 20.0, np.float32), pose, path, goal), "The next action is turn left 30 degree.")
        self.assertIn("Progress: 50%, 4.0 m left to go. Next waypoint: 0.0 m ahead, 2.0 m left.", text)
        self.assertEqual(habitat_plan(text), ([2, 2], True))
        self.assertEqual(habitat_plan(text[:60]), ([0], False))  # cut off before the action


class ClearanceTests(unittest.TestCase):
    def test_wall_ahead_and_free_sides(self):
        import numpy as np
        from mobilevla.data import clearance, clearance_text
        depth = np.full((256, 256), 20.0, np.float32)
        self.assertEqual(clearance(depth), [10.0] * 3)
        depth[:, 118:138] = 2.0  # a narrow post in front
        left, ahead, right = clearance(depth)
        self.assertAlmostEqual(ahead, 2.0, places=2)
        self.assertEqual((left, right), (10.0, 10.0))
        depth[:, :80] = 3.0  # an obstacle on the left only
        left, _, right = clearance(depth)
        self.assertTrue(left < 5 and right == 10.0)
        self.assertIn("2.0 m ahead", clearance_text(depth))


if __name__ == "__main__":
    unittest.main()
