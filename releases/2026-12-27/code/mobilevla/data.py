"""Annotation and path handling without importing the model runtime."""
import json
import re
from pathlib import Path, PurePosixPath

from .actions import normalize_target, NAV_PROMPT, CONTROL_PROMPT, parse_answer, serialize_answer


def normalize_path(raw_path, root=None):
    path = PurePosixPath(str(raw_path).replace('\\', '/'))
    if root is None:
        return str(path)
    root_path = PurePosixPath(str(root).replace('\\', '/'))
    # Already-resolved paths must be idempotent.
    if path.is_relative_to(root_path):
        return str(path)
    parts = path.parts
    if 'scans' in parts:
        parts = parts[parts.index('scans') + 1:]
    elif parts and parts[0].endswith(':'):
        parts = parts[1:]
    elif path.is_absolute():
        raise ValueError(f'Absolute path {path} is outside {root_path}; use paths relative to the modality root')
    if '..' in parts:
        raise ValueError('Observation paths cannot escape their root')
    return str(root_path.joinpath(*parts))


def load_records(source):
    if source is None:
        raise ValueError('Annotation path is not configured; set the dataset environment variable')
    source = Path(source)
    if source.is_dir():
        source = source / 'annotations.json'
    with source.open(encoding='utf-8') as stream:
        if source.suffix == '.jsonl':
            records = [json.loads(line) for line in stream if line.strip()]
        else:
            records = json.load(stream)
    if isinstance(records, dict) and ("episodes" in records or "steps" in records):
        records = list(flatten_annotations(records))
    if not isinstance(records, list) or not records or not all(isinstance(r, dict) for r in records):
        raise ValueError(f'{source} must contain a nonempty list of annotation records')
    return records


def record_target(record):
    if 'a' in record:
        text = record['a']
    else:
        reasoning = record.get('think') or ''
        answer = record.get('answer', record.get('action', record.get('action_label')))
        if answer is None:
            raise ValueError('Annotation requires an answer or action')
        if not isinstance(answer, str):
            answer = json.dumps(answer)
        text = f'<think>{reasoning}</think>\n<answer>{answer}</answer>'
    if not isinstance(text, str):
        text = json.dumps(text)
    return normalize_target(text, action_label=record.get('action_label'))


def policy_question(instruction, task):
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('Instruction is missing')
    if task == 'episode':
        return (f'You are a quadruped robot. Instruction: {instruction.strip()}\n'
                'Explain the episode-level plan in <think>...</think> and summarize the outcome in <answer>...</answer>.')
    if task not in ('navigation', 'control'):
        raise ValueError(f'Unsupported policy task: {task}')
    return f'You are a quadruped robot. Instruction: {instruction.strip()}\n' + (
        CONTROL_PROMPT if task == 'control' else NAV_PROMPT)


def sft_target(record):
    if record.get('task_type') == 'episode':
        text = record.get('a')
        if text is None:
            answer = record.get('answer')
            thought = record.get('think')
            if not isinstance(answer, str) or not isinstance(thought, str):
                raise ValueError('Episode samples need think and answer text')
            text = f'<think>{thought}</think>\n<answer>{answer}</answer>'
        pattern = re.compile(r'\s*<think>(.*?)</think>\s*<answer>(.*?)</answer>\s*', re.DOTALL)
        match = pattern.fullmatch(text)
        if not match or not all(x.strip() for x in match.groups()):
            raise ValueError('Episode target must contain nonempty think and answer blocks')
        return text, 'episode'
    text, parsed = record_target(record)
    return text, 'control' if parsed.velocity is not None else 'navigation'


def observation_question(question, token_types):
    names = {'rgb': 'RGB observations', 'depth': 'Depth maps', 'point': 'Point cloud observations'}
    chunks = []
    for token in ('rgb', 'depth', 'point'):
        count = token_types.count(token)
        if count:
            chunks.append(names[token] + ':\n' + '\n'.join(['<image>'] * count))
    if token_types != sorted(token_types, key=lambda x: ('rgb', 'depth', 'point').index(x)):
        raise ValueError('Observation tokens must be ordered RGB, depth, point')
    return '\n'.join(chunks + [question])


def resolve_depth_path(frame, image_root, depth_root, depth_format='png'):
    raw = PurePosixPath(str(frame).replace('\\', '/'))
    if image_root is not None:
        rgb_root = PurePosixPath(str(image_root).replace('\\', '/'))
        if raw.is_relative_to(rgb_root):
            raw = raw.relative_to(rgb_root)
    return str(Path(normalize_path(str(raw), depth_root)).with_suffix('.' + depth_format.lstrip('.')))


def frame_indices(length, count):
    """Uniform history with a repeated current frame for short sequences."""
    if min(length, count) < 1:
        raise ValueError("At least one frame is required")
    if count == 1:
        return [length - 1]
    return [min(length - 1, i * (max(length, count) - 1) // (count - 1)) for i in range(count)]


def flatten_annotations(parent):
    """Retain identifiers for an exact join to source observations and commands."""
    key = "episodes" if "episodes" in parent else "steps"
    fields = ("dataset", "task_name", "episode_id", "instruction", "task", "split")
    inherited = {k: parent[k] for k in fields if k in parent}
    if not isinstance(parent[key], list):
        raise ValueError(f"Expected a list under {key}")
    for row in parent[key]:
        if not isinstance(row, dict):
            raise ValueError("Each episode or step must be an object")
        if "split" in inherited and row.get("split", inherited["split"]) != inherited["split"]:
            raise ValueError("Conflicting parent and child split metadata")
        record = {**inherited, **row}
        if "steps" in record:
            yield from flatten_annotations(record)
            continue
        if "instruction" not in record and "task" in record:
            record["instruction"] = record["task"]
        record.setdefault("task_type", "episode" if key == "episodes" else "control")
        field = "output" if key == "episodes" else "cot_output"
        if field in record:
            record.setdefault("a", record.pop(field))
        yield record


def trajectory_key(record):
    def identifier(name):
        value = str(record.get(name, "")).strip()
        if not value or value == "None":
            raise ValueError(f"Missing trajectory identifier {name}")
        return str(int(value)) if value.isdecimal() else value
    return (identifier("task_name"), identifier("episode_id"),
            identifier("step_idx") if "step_idx" in record else None)


def trajectory_index(records):
    index = {}
    for row in records:
        key = trajectory_key(row)
        if key in index:
            raise ValueError(f"Duplicate trajectory key {key}")
        if row.get("split", "train") not in ("train", "training"):
            raise ValueError(f"Non-training trajectory {key}")
        index[key] = row
    return index


def align_trajectory(record, index):
    key = trajectory_key(record)
    if key not in index:
        raise ValueError(f"Missing observations or target for {key}")
    row = index[key]
    result = dict(record)
    frames = row.get("images", row.get("frames"))
    if frames is not None:
        result["images"] = frames
    if "step_idx" in record:
        # Never infer a command from the teacher's prose.
        velocity = row.get("velocity", row.get("command"))
        label = row.get("action_label", row.get("action"))
        if velocity is None or not label:
            raise ValueError(f"Expected velocity and action_label for {key}")
        command = velocity if isinstance(velocity, list) and len(velocity) == 12 else dict(velocity=velocity, action=label)
        parsed = parse_answer(json.dumps(command), legacy_control=True, action_label=label)
        thought = re.search(r"<think>(.*?)</think>", record.get("a", ""), re.DOTALL)
        reason = thought[1] if thought else record.get("think", "")
        result["a"] = f"<think>{reason}</think>\n<answer>{serialize_answer(parsed)}</answer>"
    return result


NAVILA_QUESTION = (
    "Imagine you are a robot programmed for navigation tasks. You have been given a video of historical "
    'observations {history}, and current observation <image>\n. {extra}Your assigned task is: "{instruction}" '
    "Analyze this series of images to decide your next action, which could be turning left or right by a specific "
    "degree, moving forward a certain distance, or stop if the task is completed."
)
COT_REQUEST = " Reason about your progress and the scene in <think>...</think>, then give the action in <answer>...</answer>."


def executed_plans(decisions):
    """The plan that was executed after each decision but the last.

    A mixed rollout executes the policy or the expert. The step count and the change of pose tell which.
    """
    import math
    plans = []
    for a, b in zip(decisions, decisions[1:]):
        if a["policy"] == a["expert"]:
            plans.append(a["policy"])
            continue
        turn = (b["pose"][3] - a["pose"][3] + math.pi) % (2 * math.pi) - math.pi
        plans.append([1 if abs(turn) < 0.05 else (2 if turn > 0 else 3)] * (b["t"] - a["t"]))
    return plans


def memory_text(plans, count):
    """The last executed actions in words. The sparse history frames do not show them."""
    names = {1: ("move forward", 25, "cm"), 2: ("turn left", 15, "degree"), 3: ("turn right", 15, "degree")}
    words = [f"{names[p[0]][0]} {names[p[0]][1] * len(p)} {names[p[0]][2]}" for p in plans[-count:] if p[0] in names]
    return "Your most recent actions, oldest first, are: " + (", ".join(words) or "none") + ". "


def vln_prompt(instruction, cot=False, geometry=None, frames=8, memory=0, plans=()):
    """NaVILA's own prompt, extended only by geometry slots, recent actions and the reasoning request."""
    from .model import chat_prompt
    extra = (geometry.prompt if geometry is not None else "") + (memory_text(plans, memory) if memory else "")
    text = NAVILA_QUESTION.format(history="<image>\n" * (frames - 1), extra=extra, instruction=instruction)
    return chat_prompt(text + (COT_REQUEST if cot else ""))


def relative_pose(pose, current):
    """Metres to the right, ahead and up, and the left turn, of ``pose`` seen from ``current``.

    A pose starts with x, y (up), z and the heading, zero along -z and positive to the left.
    """
    import math
    x, up, z = (a - b for a, b in zip(pose[:3], current[:3]))
    c, s = math.cos(current[3]), math.sin(current[3])
    return x * c - z * s, -x * s - z * c, up, pose[3] - current[3]


def map_observation(poses, view, count=7):
    """Up to ``count`` evenly spaced earlier views and the path so far, for the pose of the last decision.

    ``view(i)`` returns the depth map and the image of decision ``i``.
    """
    import numpy as np
    last = len(poses) - 1
    chosen = sorted(set(np.linspace(0, last - 1, count).round().astype(int).tolist())) if last else []
    return dict(past=[(*view(i), relative_pose(poses[i], poses[-1])) for i in chosen],
                track=[relative_pose(p, poses[-1])[:2] for p in poses])


def start_text(track):
    right, ahead = track[0]
    return (f" The start is {abs(ahead):.1f} m {'ahead' if ahead >= 0 else 'behind'} and "
            f"{abs(right):.1f} m to the {'right' if right >= 0 else 'left'}.")


def clearance(depth, hfov=90.0, camera_height=1.25, half_width=0.2, limit=10.0):
    """Free distance in metres for a robot-wide corridor 30 degrees left, ahead and 30 degrees right.

    Only points between 0.2 m and 1.5 m above the floor count as obstacles.
    """
    import numpy as np
    h, w = depth.shape
    focal = w / 2 / np.tan(np.radians(hfov) / 2)
    v, u = np.mgrid[0:h, 0:w]
    x, z = (u + 0.5 - w / 2) / focal * depth, camera_height - (v + 0.5 - h / 2) / focal * depth
    body = (z > 0.2) & (z < 1.5) & (depth > 0.1) & (depth < limit - 0.05)
    x, y, free = x[body], depth[body], []
    for angle in np.radians([-30, 0, 30]):
        along, across = y * np.cos(angle) + x * np.sin(angle), x * np.cos(angle) - y * np.sin(angle)
        hit = along[(abs(across) < half_width) & (along > 0.1)]
        free.append(float(np.quantile(hit, 0.02)) if len(hit) > 20 else limit)
    return free


def reference_paths(data):
    """Reference path and goal of the training episodes, by rollout file name."""
    import gzip
    import json
    from pathlib import Path
    out = {}
    for name, path in (("r2r", "R2R_VLNCE_v1-3_preprocessed/train/train.json.gz"), ("rxr", "RxR_VLNCE_v0/train/train_guide.json.gz")):
        for e in json.load(gzip.open(Path(data) / "datasets" / path))["episodes"]:
            out[f"{name}_{e['episode_id']}.json"] = e["reference_path"], e["goals"][0]["position"]
    return out


def remaining_distance(poses, path, goal):
    """Distance left along the reference path at each decision. A pose ends with the index of the next waypoint."""
    import math
    path = [list(p) for p in path]
    if not path or math.dist(path[-1], goal) > 0.5:
        path.append(list(goal))
    left = [0.0]
    for a, b in zip(path[-2::-1], path[:0:-1]):
        left.insert(0, left[0] + math.dist(a, b))
    out = []
    for pose in poses:
        k = int(pose[4])
        out.append(math.dist(pose[:3], goal) if k >= len(path) else math.dist(pose[:3], path[k]) + left[k])
    return out


def next_waypoint(pose, path, goal, ahead=2.0):
    """Metres to the right and ahead of the point of the reference path that lies at least ``ahead`` metres further on."""
    import math
    rest = [list(p) for p in path[int(pose[4]):]] + [list(goal)]
    here, left = list(pose[:3]), ahead
    for p in rest:
        step = math.dist(here, p)
        if step >= left:
            here = [a + (b - a) * left / step for a, b in zip(here, p)]
            break
        here, left = p, left - step
    return relative_pose(here + [0.0], pose)[:2]


def reasoning_text(depth, pose, path, goal):
    """Structured reasoning for one decision: free space, progress and the next waypoint, from the simulator."""
    total = remaining_distance([[*path[0], 0, 0]], path, goal)[0]
    left = remaining_distance([pose], path, goal)[0]
    share = 5 * round(20 * min(1.0, max(0.0, 1 - left / max(total, 0.1))))
    right, ahead = next_waypoint(pose, path, goal)
    free = clearance(depth)
    return (f"<think>Free space: {free[0]:.1f} m left, {free[1]:.1f} m ahead, {free[2]:.1f} m right. "
            f"Progress: {share}%, {left:.1f} m left to go. "
            f"Next waypoint: {abs(ahead):.1f} m {'ahead' if ahead >= 0 else 'behind'}, "
            f"{abs(right):.1f} m {'right' if right >= 0 else 'left'}.</think>")


def with_reasoning(reasoning, action):
    return f"{reasoning}<answer>{action}</answer>"


def clearance_text(depth):
    left, ahead, right = clearance(depth)
    return f"The free distance is {left:.1f} m to the left, {ahead:.1f} m ahead and {right:.1f} m to the right."


def geometry_prompt(geometry, frames=8):
    """Question for the alignment of geometry tokens. The images are black, so only geometry can answer it."""
    from .model import chat_prompt
    return chat_prompt("The camera is off: " + "<image>\n" * frames + ". " + geometry.prompt +
                       "How far can the robot move to the left, ahead and to the right?" +
                       (" Where did the path start?" if geometry.map else ""))


def history_slots(length, count=8):
    """NaVILA sampling: evenly spaced past and the exact current frame. -1 is black padding for short histories."""
    import numpy as np
    pad = max(0, count - length)
    slots = np.linspace(0, length + pad - 1, num=count - 1, endpoint=False, dtype=int).tolist() + [length + pad - 1]
    return [max(-1, i - pad) for i in slots]


def history_indices(frames, count=8):
    import numpy as np
    return [frames[i] if i >= 0 else np.zeros_like(frames[0]) for i in history_slots(len(frames), count)]


def action_text(plan):
    """NaVILA wording for one to three equal primitives: 0 stop, 1 forward, 2 left, 3 right."""
    if plan[0] == 0:
        return "I think I should stop because I have finished the instruction."
    if plan[0] == 1:
        return f"The next action is move forward {25 * len(plan)} cm."
    return f"The next action is turn {'left' if plan[0] == 2 else 'right'} {15 * len(plan)} degree."
