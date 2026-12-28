"""Episode rewards and the GRPO objective."""
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "needs PyTorch")
class GrpoTests(unittest.TestCase):
    def test_reward_orders_episodes(self):
        from mobilevla.grpo import episode_reward as r
        make = lambda success, spl, distance: dict(success=success, spl=spl, distance_to_goal=distance)
        direct, detour = r(make(1, 1, .5)), r(make(1, .5, .5))
        near, far = r(make(0, 0, 4)), r(make(0, 0, 30))
        self.assertTrue(direct > detour > near > far)
        self.assertEqual(far, 0.0)
        self.assertEqual(r(make(0, 0, float("inf"))), 0.0)
        self.assertEqual(r(make(0, float("nan"), 3)), 0.0)

    def test_groups_keep_own_actions_of_unequal_rollouts(self):
        import json
        import tempfile
        from pathlib import Path
        from train_grpo import SampledRollouts
        with tempfile.TemporaryDirectory() as d:
            for k in range(4):
                (Path(d) / str(k)).mkdir()
                for name, success in (("a", k % 2), ("b", 1)):  # every rollout of b succeeds
                    decisions = [dict(t=t, policy=[1], expert=[1], forced=t == 1) for t in range(3)]
                    (Path(d) / str(k) / f"{name}.json").write_text(json.dumps(dict(
                        instruction="go", decisions=decisions, metrics=dict(success=success, spl=success, distance_to_goal=0))))
            data = SampledRollouts([d])
            self.assertEqual(len(data), 4 * 2)
            self.assertEqual({Path(x[0]).stem for x in data.items}, {"a"})
            self.assertEqual({x[1] for x in data.items}, {0, 2})
            for path, i, _, plans, action, advantage in data.items:
                self.assertEqual(advantage > 0, int(Path(path).parent.name) % 2 == 1)
                self.assertEqual(len(plans), i)

    def test_progress_credits_single_decisions(self):
        from mobilevla.data import remaining_distance
        from mobilevla.grpo import progress_advantages, progress_returns
        path, goal = [[0, 0, 0], [4, 0, 0]], [4, 0, 4]
        self.assertEqual(remaining_distance([[0, 0, 0, 0, 1], [4, 0, 1, 0, 2], [4, 0, 6, 0, 3]], path, goal), [8, 3, 2])
        good = progress_returns([4.0, 3.0, 2.0], True, True)
        bad = progress_returns([4.0, 5.0, 4.0], False, False)  # a wrong turn, then back
        self.assertTrue(bad[0] < bad[1] and min(good) > max(bad))
        # A right stop is worth more than a steady walk, a wrong stop less than walking on.
        walk = progress_returns([9.0, 8.7, 8.4, 8.1, 7.8, 7.5], False, False)
        self.assertGreater(good[-1], max(walk))
        self.assertLess(progress_returns([9.0, 8.7], False, True)[-1], min(walk))
        a = progress_advantages([good, bad])
        self.assertAlmostEqual(torch.cat(a).mean().item(), 0, places=4)
        self.assertGreater(a[0].mean().item(), a[1].mean().item())

    def test_gradient_raises_better_answers_and_kl_vanishes_at_reference(self):
        from mobilevla.grpo import group_advantages, grpo_loss
        logps = torch.tensor([[-1.0, -2.0], [-1.0, -2.0]], requires_grad=True)
        rows = list(logps)
        old = [r.detach() for r in rows]
        loss = grpo_loss(rows, old, old, group_advantages([1.0, 0.0]))
        self.assertAlmostEqual(loss.item(), 0.0, places=5)
        loss.backward()
        self.assertTrue((logps.grad[0] < 0).all() and (logps.grad[1] > 0).all())

    def test_repeated_answers_equal_weights(self):
        from mobilevla.grpo import grpo_loss
        a, b = torch.tensor([-1.0]), torch.tensor([-2.0])
        old, ref = torch.tensor([-1.1]), torch.tensor([-1.2])
        full = grpo_loss([a, a, b], [old] * 3, [ref] * 3, torch.tensor([.5, .5, -1.]))
        short = grpo_loss([a, b], [old] * 2, [ref] * 2, torch.tensor([.5, -1.]), torch.tensor([2., 1.]))
        self.assertAlmostEqual(full.item(), short.item(), places=6)

    def test_clip_stops_gradient(self):
        from mobilevla.grpo import grpo_loss
        x = torch.tensor([-1.0], requires_grad=True)
        grpo_loss([x], [torch.tensor([-3.0])], [torch.tensor([-1.0])], torch.tensor([1.0]), beta=0.0).backward()
        self.assertEqual(x.grad.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
