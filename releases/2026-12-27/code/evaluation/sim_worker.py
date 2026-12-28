"""One Habitat process (Python 3.8, habitat-sim 0.1.7). Talks to the policy over pickled pipes.

The policy needs a recent PyTorch, which cannot share an environment with habitat-sim 0.1.7.
"""
import argparse
import gzip
import json
import os
import pickle
import struct
import sys

PIPE_OUT = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)  # Habitat writes to stdout, so keep the pipe separate.
PIPE_IN = os.fdopen(os.dup(0), "rb")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def send(obj):
    data = pickle.dumps(obj, protocol=4)
    PIPE_OUT.write(struct.pack("<Q", len(data)) + data)
    PIPE_OUT.flush()


def recv():
    head = PIPE_IN.read(8)
    return None if len(head) < 8 else pickle.loads(PIPE_IN.read(struct.unpack("<Q", head)[0]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=("r2r", "rxr"), required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--data", required=True, help="Folder with datasets/ and scene_datasets/")
    p.add_argument("--episodes", required=True, help="JSON file with the episode IDs of this worker")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--expert", action="store_true", help="Label every decision with the reference-path expert")
    p.add_argument("--max-steps", type=int, default=500)
    a = p.parse_args()

    import numpy as np
    from PIL import Image
    import habitat
    from habitat_extensions.config.default import get_extended_config
    import habitat_extensions  # noqa: F401  registers datasets and measures

    here = os.path.dirname(os.path.abspath(__file__))
    name = "vlnce_task.yaml" if a.dataset == "r2r" else "rxr_vlnce_english_task.yaml"
    cfg = get_extended_config(os.path.join(here, "habitat_extensions/config", name))
    cfg.defrost()
    cfg.DATASET.DATA_PATH = os.path.join(a.data, cfg.DATASET.DATA_PATH[len("data/"):])
    cfg.DATASET.SCENES_DIR = os.path.join(a.data, "scene_datasets/")
    cfg.TASK.NDTW.GT_PATH = os.path.join(a.data, cfg.TASK.NDTW.GT_PATH[len("data/"):])
    cfg.DATASET.SPLIT = cfg.TASK.NDTW.SPLIT = a.split
    cfg.DATASET.NUM_CHUNKS, cfg.DATASET.CHUNK_IDX = 1, 0
    cfg.DATASET.EPISODES_ALLOWED = [str(x) for x in json.load(open(a.episodes))]
    cfg.TASK.SENSORS = []
    cfg.ENVIRONMENT.MAX_EPISODE_STEPS = a.max_steps
    if a.expert:
        cfg.TASK.MEASUREMENTS = ["DISTANCE_TO_GOAL", "SUCCESS", "SPL"]
    cfg.SIMULATOR.HABITAT_SIM_V0.GPU_DEVICE_ID = a.gpu
    cfg.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE = False
    cfg.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS = -1
    cfg.freeze()
    env = habitat.Env(cfg)
    sensor = cfg.SIMULATOR.DEPTH_SENSOR

    def frame(obs):
        return np.asarray(Image.fromarray(obs["rgb"][..., :3]).resize((384, 384)))

    def depth(obs):
        d = obs["depth"][..., 0]
        return (d * (sensor.MAX_DEPTH - sensor.MIN_DEPTH) + sensor.MIN_DEPTH if sensor.NORMALIZE_DEPTH else d).astype("float32")

    from expert import ReferenceExpert, heading

    def pose():
        state = env.sim.get_agent_state()
        return [round(float(x), 3) for x in state.position] + [round(heading(state.rotation), 3)]

    total = len(env.episodes)
    for _ in range(total):
        obs = env.reset()
        e = env.current_episode
        message = dict(new=True, episode_id=str(e.episode_id), scene=e.scene_id,
                       instruction=e.instruction.instruction_text, frames=[frame(obs)], depth=depth(obs), pose=pose())
        expert = ReferenceExpert(env.sim, e) if a.expert else None
        if expert:
            message["expert"], message["pose"] = expert.plan(), expert.pose()
        while True:
            send(message)
            actions = recv()
            if actions is None:
                return
            frames = []
            for action in actions:
                obs = env.step(int(action))
                frames.append(frame(obs))
                if expert:
                    expert.update()
                if env.episode_over:
                    break
            message = dict(new=False, frames=frames, depth=depth(obs), pose=pose(), done=env.episode_over)
            if expert and not env.episode_over:
                message["expert"], message["pose"] = expert.plan(), expert.pose()
            if env.episode_over:
                message["metrics"] = {k: float(v) for k, v in env.get_metrics().items() if np.isscalar(v)}
                send(message)
                break
    send(None)


if __name__ == "__main__":
    main()
