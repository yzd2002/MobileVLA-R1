"""Deterministic final-answer parsing; no model or numerical-library imports."""
import ast
import json
import math
import re
from dataclasses import dataclass

ACTIONS = ("go forward", "turn right", "turn left", "stop", "jump", "dance", "hello", "stretch",
           "sit down", "stand up", "crawl", "unload")
STRUCTURE = re.compile(r"\s*<think>(?P<think>.*?)</think>\s*<answer>(?P<answer>.*?)</answer>\s*", re.DOTALL)
ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
NAV_PROMPT = ('Reason in <think>...</think>, then output <answer>move forward N cm</answer>, '
              '<answer>turn left N degree</answer>, <answer>turn right N degree</answer>, '
              'or <answer>stop</answer>. Put only the next action in the answer.')
CONTROL_PROMPT = ('Reason in <think>...</think>, then output <answer>{"velocity": [vx, vy, yaw], '
                  '"action": "label"}</answer>. Velocities must be finite numbers; action must be one of: '
                  + ', '.join(ACTIONS) + '.')

@dataclass(frozen=True)
class Action:
    action: str
    velocity: tuple = None
    amount: float = None
    unit: str = None


def canonical_action(value):
    if not isinstance(value, str):
        raise ValueError("Action label must be a string")
    label = value.strip().lower()
    label = {"move forward": "go forward", "forward": "go forward", "left": "turn left",
             "right": "turn right", "halt": "stop"}.get(label, label)
    if label not in ACTIONS:
        raise ValueError(f"Unknown action label: {value!r}")
    return label


def _velocity(values):
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ValueError("velocity must contain exactly three numbers")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError("velocity must contain finite numbers")
    return tuple(float(v) for v in values)


def parse_answer(text, *, legacy_control=False, action_label=None):
    """Parse only the answer, never keywords or numbers from reasoning.

    Legacy 12-number QUARD labels require a separately supplied discrete label.
    They are not silently interpreted as an action class.
    """
    if not isinstance(text, str):
        raise ValueError("Answer must be text")
    matches = ANSWER.findall(text)
    if len(matches) > 1:
        raise ValueError("Expected one answer block")
    content = matches[0].strip() if matches else text.strip()
    if '<' in content or '>' in content:
        raise ValueError("Malformed or unsupported answer tags")
    if content.startswith(('{', '[')):
        try:
            value = json.loads(content)
        except (ValueError, TypeError):
            try:
                value = ast.literal_eval(content)
            except (ValueError, SyntaxError) as exc:
                raise ValueError("Invalid control answer") from exc
        if isinstance(value, dict):
            return Action(canonical_action(value.get('action')), _velocity(value.get('velocity')))
        if isinstance(value, list) and len(value) == 4:
            return Action(canonical_action(value[3]), _velocity(value[:3]))
        if legacy_control and isinstance(value, list) and len(value) == 12 and action_label is not None:
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
                raise ValueError("Invalid legacy control values")
            return Action(canonical_action(action_label), _velocity(value[:3]))
        raise ValueError("Control answers require velocity and an explicit discrete action")
    match = re.fullmatch(r"(?:the next action is |is )?(move forward|go forward|turn left|turn right|stop|jump|dance|hello|stretch)(?:\s+(\d+(?:\.\d+)?)\s*(cm|degree|degrees))?\.?", content.lower())
    if not match:
        # A standalone label is accepted for navigation annotations.
        return Action(canonical_action(content))
    action, amount, unit = match.groups()
    action = canonical_action(action)
    amount = float(amount) if amount else None
    unit = 'degree' if unit in ('degree', 'degrees') else unit
    if amount is not None:
        if amount <= 0 or not math.isfinite(amount):
            raise ValueError("Action magnitude must be positive and finite")
        if (action == 'go forward' and unit != 'cm') or (action.startswith('turn ') and unit != 'degree') or action not in ACTIONS[:3]:
            raise ValueError("Invalid navigation magnitude/unit")
    return Action(action, amount=amount, unit=unit)


def format_valid(text, task):
    if not isinstance(text, str) or task not in ("control", "navigation"):
        return False
    match = STRUCTURE.fullmatch(text)
    if match is None or not match['think'].strip() or re.search(r'</?(think|answer)>', match['think'] + match['answer']):
        return False
    try:
        parsed = parse_answer(match['answer'])
        return (parsed.velocity is not None) if task == 'control' else (parsed.velocity is None and parsed.action in ACTIONS[:4])
    except ValueError:
        return False


def serialize_answer(parsed):
    if parsed.velocity is not None:
        return json.dumps({'velocity': list(parsed.velocity), 'action': parsed.action})
    label = 'move forward' if parsed.action == 'go forward' else parsed.action
    if parsed.amount is not None:
        label += f' {parsed.amount:g} {parsed.unit}'
    return label


def normalize_target(text, action_label=None):
    """Normalize legacy annotation wrappers without guessing missing labels."""
    reasoning = re.search(r'<think>(.*?)</think>', text, re.DOTALL)
    answer = ANSWER.search(text) or re.search(r'<action>(.*?)</action>', text, re.DOTALL)
    content = answer.group(1) if answer else text
    parsed = parse_answer(content, legacy_control=True, action_label=action_label)
    thought = reasoning.group(1).strip() if reasoning else ''
    return f'<think>{thought}</think>\n<answer>{serialize_answer(parsed)}</answer>', parsed


def habitat_action(response):
    return _habitat_command(parse_answer(response))


def _habitat_command(parsed):
    if parsed.velocity is not None:
        raise ValueError('Habitat navigation requires a navigation answer, not velocity control')
    mapping = {'stop': 0, 'go forward': 1, 'turn left': 2, 'turn right': 3}
    if parsed.action not in mapping:
        raise ValueError('Action is not supported by Habitat navigation')
    quantum = 25 if parsed.action == 'go forward' else 15
    count = max(1, int(math.floor((parsed.amount or quantum) / quantum + 0.5)))
    return mapping[parsed.action], count


NAV_TEXT = re.compile(r"(stop\b)|move forward(?: (\d+) ?cm)?|turn (left|right)(?: (\d+) ?degrees?)?", re.IGNORECASE)


def habitat_plan(text):
    """Primitive Habitat actions for one answer, and whether the answer was valid.

    Only the <answer> block is read when the policy reasons. Distances snap to 25 cm and turns to 15 degrees,
    at most three primitives, as in NaVILA. An unreadable answer stops the episode.
    """
    match = ANSWER.search(text)
    found = NAV_TEXT.search(match[1] if match else ("" if "<think>" in text else text))
    if found is None:
        return [0], False
    if found[1]:
        return [0], True
    turn = found[3]
    amount, unit = int((found[4] if turn else found[2]) or 0), 15 if turn else 25
    count = min(3, max(1, int(amount / unit + 0.5)))
    return [{None: 1, "left": 2, "right": 3}[turn and turn.lower()]] * count, True


class LoopGuard:
    """Detects two dead ends from the robot's own actions and images, never from the simulator state.

    A greedy policy that is unsure about the direction can alternate between left and right forever, and it can
    keep pushing against an obstacle. ``permitted`` returns the plans to choose from in these cases.
    """
    FORWARD = [[1] * n for n in (1, 2, 3)]
    TURNS = [[k] * n for k in (2, 3) for n in (1, 2, 3)]

    def __init__(self):
        self.turns, self.blocked = [], False

    def executed(self, plan, before=None, after=None):
        """Record a plan and, for forward motion, whether the image stayed the same."""
        if plan[0] in (2, 3):
            self.turns = self.turns + list(plan)
            return
        self.blocked = plan[0] == 1 and before is not None and float(abs(before.astype(int) - after).mean()) < 1.0
        if not self.blocked:
            self.turns = []

    def permitted(self, plan):
        if plan[0] == 1 and self.blocked and not self.turns:
            return self.TURNS
        if plan[0] not in (2, 3) or not self.turns or self.blocked:
            return None
        reversals = sum(a != b for a, b in zip(self.turns, self.turns[1:] + [plan[0]]))
        return self.FORWARD if reversals >= 2 or len(self.turns) + len(plan) > 24 else None
