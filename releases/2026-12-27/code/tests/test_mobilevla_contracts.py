"""Pure logic regressions: no model loading, training, or inference."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from mobilevla.actions import (Action, format_valid, habitat_action, normalize_target,
                              parse_answer, serialize_answer)
from mobilevla.data import load_records, normalize_path, observation_question, policy_question, sft_target, resolve_depth_path

ROOT = Path(__file__).resolve().parents[1]


class ActionContractTests(unittest.TestCase):
    def test_reasoning_cannot_override_final_action(self):
        text = '<think>Do not stop. Turning right would be wrong.</think><answer>turn left 30 degree</answer>'
        self.assertEqual(habitat_action(text), (2, 2))

    def test_missing_reasoning_is_not_valid_format(self):
        self.assertFalse(format_valid('<answer>stop</answer>', 'navigation'))

    def test_unknown_or_unstructured_text_is_not_stop(self):
        for value in ['nonsense', '<action>stop</action>', 'The robot should stop because the goal is near']:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_answer(value)

    def test_legacy_control_requires_explicit_action_label(self):
        legacy = str([0.] * 12)
        with self.assertRaises(ValueError):
            normalize_target(legacy)
        _, parsed = normalize_target(legacy, action_label='stop')
        self.assertEqual(parsed, Action('stop', (0., 0., 0.)))

    def test_legacy_nav_wrapper_is_normalized(self):
        text, parsed = normalize_target('<think>Door on left.</think><action>turn left</action>')
        self.assertEqual(parsed.action, 'turn left')
        self.assertTrue(format_valid(text, 'navigation'))

    def test_gt_uses_answer_not_reasoning_numbers(self):
        text = '<think>1 2 3 4 5 6 7 8 9 10 11 12</think><answer>[0,1,0,"hello"]</answer>'
        _, parsed = normalize_target(text)
        self.assertEqual(parsed.velocity, (0., 1., 0.))
        self.assertEqual(parsed.action, 'hello')

    def test_malformed_and_nonfinite_values_rejected(self):
        for value in ['{"velocity":[true,0,0],"action":"stop"}',
                      '{"velocity":[NaN,0,0],"action":"stop"}',
                      '{"velocity":[1e999,0,0],"action":"stop"}',
                      'move forward 10 degree', 'turn left 0 degree',
                      '<answer>stop</answer><answer>turn left</answer>']:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_answer(value)

    def test_format_requires_task_specific_answer(self):
        self.assertFalse(format_valid('<think>Plan.</think><answer>stop</answer>', 'control'))
        self.assertFalse(format_valid('<think></think><answer>stop</answer>', 'navigation'))
        self.assertFalse(format_valid('<think>A<think>B</think></think><answer>stop</answer>', 'navigation'))

    def test_round_trip(self):
        for value in ['move forward 50 cm', 'turn left 30 degree', 'stop', '[0.1,0,0,"go forward"]']:
            parsed = parse_answer(value)
            self.assertEqual(parse_answer(serialize_answer(parsed)), parsed)

class DataContractTests(unittest.TestCase):
    def test_windows_root_rewrite_and_idempotence(self):
        source = r'C:\dataset\scans\scene\skybox\frame.jpg'
        rgb = normalize_path(source, '/data/rgb')
        self.assertEqual(rgb, '/data/rgb/scene/skybox/frame.jpg')
        self.assertEqual(normalize_path(rgb, '/data/rgb'), rgb)
        self.assertEqual(normalize_path(source, '/data/depth'), '/data/depth/scene/skybox/frame.jpg')

    def test_absolute_rgb_path_resolves_under_matching_depth_root(self):
        self.assertEqual(resolve_depth_path('/data/rgb/scene/frame.jpg', '/data/rgb', '/data/depth'),
                         '/data/depth/scene/frame.png')

    def test_relative_path_keeps_scene_component(self):
        self.assertEqual(normalize_path('scene/frame.jpg', '/data/rgb'), '/data/rgb/scene/frame.jpg')

    def test_wrong_absolute_root_is_not_silently_concatenated(self):
        with self.assertRaises(ValueError):
            normalize_path('/data/rgb/scene/frame.jpg', '/data/depth')

    def test_dataset_blank_lines_and_split_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'data.jsonl'
            path.write_text('\n{"instruction":"go"}\n\n')
            self.assertEqual(load_records(path), [{'instruction': 'go'}])

    def test_sft_and_rl_target_share_action(self):
        text, task = sft_target({'instruction': 'go', 'think': 'Path is clear', 'action': 'move forward 25 cm'})
        self.assertEqual(task, 'navigation')
        self.assertTrue(format_valid(text, task))
        self.assertIn('<answer>', text)

    def test_episode_is_explicit_and_preserves_text(self):
        text, task = sft_target({'task_type': 'episode', 'think': 'Plan', 'answer': 'Reached the kitchen'})
        self.assertEqual(task, 'episode')
        self.assertIn('Reached the kitchen', text)

    def test_observation_question_has_one_placeholder_per_modality_frame(self):
        prompt = observation_question(policy_question('go', 'navigation'), ['rgb', 'rgb', 'depth', 'point'])
        self.assertEqual(prompt.count('<image>'), 4)
        self.assertNotIn('geodesic', prompt)

    def test_annotation_normalizer_runs_without_model_dependencies(self):
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / 'input.json', Path(tmp) / 'output.jsonl'
            source.write_text(json.dumps([{'images': ['scene/frame.jpg'], 'instruction': 'go',
                                          'think': 'Path is clear', 'action': 'move forward 25 cm'}]))
            subprocess.run([sys.executable, str(ROOT / 'scripts/prepare_cot_annotations.py'),
                            '--input', str(source), '--output', str(output), '--task', 'navigation'],
                           check=True, capture_output=True)
            record = load_records(output)[0]
            self.assertIn('<answer>move forward 25 cm</answer>', record['a'])
            self.assertEqual(record['images'], ['scene/frame.jpg'])


if __name__ == '__main__':
    unittest.main()
