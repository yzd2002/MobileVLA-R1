# <img src="./assets/mobilevlar1_logo.png" alt="logo" width="40"/> MobileVLA-R1: Reinforcing Vision-Language-Action for Mobile Robots

> [!NOTE]
> [**MobileVLA-R1 2.0**](https://aigeeksgroup.github.io/MobileVLA-R1-2.0/) is out! Structured reasoning and GRPO bring more reliable mobile robot control. 🤖


This is the official repository for the paper:
> **MobileVLA-R1: Reinforcing Vision-Language-Action for Mobile Robots**
>
> [Ting Huang](https://github.com/Believeht029)\*, [Dongjian Li]()\*, [Rui Yang]()\*, [Zeyu Zhang](https://steve-zeyu-zhang.github.io/)\*<sup>†</sup>, [Zida Yang](), and [Hao Tang](https://ha0tang.github.io/)<sup>#</sup>
>
> \*Equal contribution. <sup>†</sup>Project lead. <sup>#</sup>Corresponding author.
>
> ***ECCV 2026***
> 
> ### [Paper](https://arxiv.org/abs/2511.17889) | [Website](https://aigeeksgroup.github.io/MobileVLA-R1/) | [Data](https://huggingface.co/datasets/AIGeeksGroup/MobileVLA-CoT) | [Models](https://huggingface.co/AIGeeksGroup/MobileVLA-R1) | [HF Paper](https://huggingface.co/papers/2511.17889)



https://github.com/user-attachments/assets/b167ebe6-cd72-470f-9b54-07e6e0989a4e



## ✏️ Citation
If you find our code or paper helpful, please consider starring ⭐ us and citing:
```bibtex
@article{huang2025mobilevla,
  title={MobileVLA-R1: Reinforcing Vision-Language-Action for Mobile Robots},
  author={Huang, Ting and Li, Dongjian and Yang, Rui and Zhang, Zeyu and Yang, Zida and Tang, Hao},
  journal={arXiv preprint arXiv:2511.17889},
  year={2025}
}
```

---

## 🏃 Intro MobileVLA-R1
MobileVLA-R1 is a vision-language-action framework that reasons about space before it acts.
It reads RGB images, depth and a point-cloud map of its surroundings, writes a short chain-of-thought about free space, progress and the next waypoint, and then outputs an executable action.
The reasoning targets are computed from simulator geometry, so every statement has a known correct value.
Training has two stages: supervised learning on closed-loop rollouts labelled by an expert, and GRPO that credits each decision with the progress it makes toward the goal.
At test time, a simple loop guard uses only the robot's own actions and images to leave dead ends.

![image](./assets/structure.png)

## 📰 News

<b>2026/09/06:</b> 🚀 We introduce <a href="https://github.com/AIGeeksGroup/MobileVLA-R1-2.0"><b>MobileVLA-R1 2.0</b></a>!

<b>2026/06/18:</b> 🎉 MobileVLA-R1 has been accepted to <b>ECCV 2026</b>!

<b>2025/12/05:</b> 📣 Our paper has been promoted by <a href="https://mp.weixin.qq.com/s/d9y8Rchx7ZHqfIEIwfmy4A"><b>AI Era</b></a>.

<b>2025/11/30:</b> 🔔 Our paper has been promoted by <a href="https://mp.weixin.qq.com/s/xwNx1-yGbCOwUiVjJ3_IKA"><b>Embodied Intelligent Mind</b></a>.

<b>2025/11/27:</b> 🎉 Our paper has been shared by <a href="https://x.com/_akhaliq/status/1993983918551322807"><b>AK</b></a>.

## TODO List

- [x] Upload our paper to arXiv and build project pages.
- [x] Release MobileVLA-CoT dataset.
- [x] Upload the code.

## 📊 Results on VLN-CE (val-unseen)

| Model | R2R-CE NE ↓ | OS ↑ | SR ↑ | SPL ↑ | RxR-CE NE ↓ | SR ↑ | SPL ↑ | nDTW ↑ |
|---|---|---|---|---|---|---|---|---|
| NaVILA (published) | 5.22 | 62.5 | 54.0 | 49.0 | 6.77 | 49.3 | 44.0 | 58.8 |
| **MobileVLA-R1** | 4.44 | 67.9 | 62.0 | 57.3 | 5.00 | 61.7 | 54.6 | 66.5 |

R2R-CE has 1,839 episodes. RxR-CE uses the 1,223 English (en-US) episodes. In 33 of them the goal cannot be reached on the navigation mesh. They count as failures and are left out of NE only.

## 🛠️ Environment

The policy and the simulator need different Python versions, so they run in two environments. The code expects this layout in one project folder, which `MVLA_ROOT` points to.

```
MVLA_ROOT
├── code/        this repository
├── env/         Python 3.10 with PyTorch, for the policy
├── simenv/      Python 3.8 with habitat-sim 0.1.7, for the simulator
├── base/        navila/  dav2/depth_anything_v2_vitl.pth  hf/
├── data/        datasets/  scene_datasets/  rollouts/
├── ckpt/        the final model
├── runs/        trained models
└── log/         train/ and eval/ logs
```

```bash
conda create -y -p $MVLA_ROOT/env python=3.10
$MVLA_ROOT/env/bin/pip install -e "$MVLA_ROOT/code[geometry]"

conda create -y -p $MVLA_ROOT/simenv -c conda-forge python=3.8
conda install -y -p $MVLA_ROOT/simenv -c aihabitat -c conda-forge habitat-sim=0.1.7 headless
```

Install [habitat-lab 0.1.7](https://github.com/facebookresearch/habitat-lab/tree/v0.1.7) in `simenv`. Then download:

- [NaVILA](https://huggingface.co/a8cheng/navila-llama3-8b-8f) to `base/navila`, and the [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) ViT-L encoder to `base/dav2`.
- The Matterport3D scenes for Habitat to `data/scene_datasets`, after accepting their [terms of use](https://niessner.github.io/Matterport/).
- The [VLN-CE](https://github.com/jacobkrantz/VLN-CE) episodes to `data/datasets/R2R_VLNCE_v1-3_preprocessed` and `data/datasets/RxR_VLNCE_v0`.

## 📦 Model weights

The released archive holds the lossless difference to the public NaVILA checkpoint. Unpack it to `adapter/` and rebuild the full model once. The result is identical to the trained model bit by bit:

```bash
python code/scripts/adapter.py merge --base base/navila --adapter adapter --output ckpt
```

## 🔍 Evaluation

The scripts are Slurm jobs. Each GPU runs one policy process with several simulators.

```bash
export MVLA_ROOT=/path/to/project
cd $MVLA_ROOT
sbatch --gres=gpu:4 code/slurm/eval.sh ckpt r2r_val_unseen --dataset r2r --split val_unseen --workers 20 --guard forward
sbatch --gres=gpu:4 code/slurm/eval.sh ckpt rxr_val_unseen --dataset rxr --split val_unseen --workers 20 --guard forward
```

Results go to `log/eval/NAME`, with one line per episode and the averages in `summary.json`. The loop guard is off without `--guard`.

## 🏋️ Training

### 1. Closed-loop rollouts

Rollouts use the training split only. An expert that follows the reference path labels every state. `--expert-ratio` is the chance that the expert action is executed.

```bash
sbatch --gres=gpu:4 code/slurm/eval.sh base/navila collect_r2r_demo --dataset r2r --split train --collect r2r_demo --expert-ratio 1.0
sbatch --gres=gpu:4 code/slurm/eval.sh runs/PREVIOUS collect_r2 --dataset r2r --split train --collect r2_mix --expert-ratio 0.3 --max-steps 300
```

### 2. Supervised fine-tuning with depth, map and spatial reasoning

```bash
sbatch --gres=gpu:4 code/slurm/train.sh runs/START sft "r2r_demo rxr_demo r1_mix r2_mix r3_mix r3_rxr_mix" \
  --geometry '{"depth":true,"point":true,"map":true}' --cot --data $MVLA_ROOT/data \
  --lr 5e-5 --geometry-lr 5e-4 --stop 3 --memory 6 --micro 4
```

The reasoning targets are written from the depth map, the pose and the reference path:

```
<think>Free space: 0.9 m left, 2.3 m ahead, 1.0 m right. Progress: 40%, 5.3 m left to go. Next waypoint: 2.0 m ahead, 0.3 m right.</think><answer>The next action is move forward 75 cm.</answer>
```

### 3. GRPO with progress credit

Sample several rollouts per training episode, then update the policy.

```bash
sbatch --gres=gpu:4 code/slurm/eval.sh runs/sft collect_g_r2r --dataset r2r --split train --limit 270 --collect g_r2r --sample 1.0 --guard forward --max-steps 300
sbatch --gres=gpu:4 code/slurm/eval.sh runs/sft collect_g_rxr --dataset rxr --split train --limit 120 --collect g_rxr --sample 1.0 --guard forward --max-steps 300
SCRIPT=train_grpo.py sbatch --gres=gpu:4 code/slurm/train.sh runs/sft grpo "g_r2r g_rxr" --lr 5e-5 --data $MVLA_ROOT/data --batch 4 --accumulate 4
```

The final model applies the weight change of this stage twice. Of the two versions (once and twice), the paper reports the one with the higher mean success rate on the two val-unseen splits.

```bash
python code/scripts/scale.py --start runs/sft --end runs/grpo --factor 2 --output ckpt
```

## 🗂️ MobileVLA-CoT

[MobileVLA-CoT](https://huggingface.co/datasets/AIGeeksGroup/MobileVLA-CoT) contains episode-, step- and navigation-level reasoning. Its navigation subset includes trajectories from the R2R validation splits, so the VLN-CE model above does not use it. Do not train on it before evaluating on those splits.

`scripts/cot_engine.py` generates and checks new reasoning traces. It needs `GEMINI_API_KEY` and an explicit `--send-to-gemini`, because the observations leave the machine.

## 🤖 QUARD and Unitree Go2

`evaluation/control.py` runs a QUARD environment adapter or the onboard Go2 client, which does not move the robot by default. The QUARD simulator and the calibrated Go2 drivers are not part of this repository. The results in the paper for these two settings come from an earlier version of the model.

## ✅ Tests

```bash
python -m unittest discover -s tests
```


## 🌟 Star History

[![Star History Chart](https://api.star-history.com/svg?repos=AIGeeksGroup/MobileVLA-R1&type=date&legend=top-left)](https://www.star-history.com/#AIGeeksGroup/MobileVLA-R1&type=date&legend=top-left)

## 😘 Acknowledgement
We thank the authors of [Qwen](https://github.com/QwenLM/Qwen), [NaVILA](https://github.com/AnjieCheng/NaVILA) and [DeepSeek-Math](https://github.com/deepseek-ai/DeepSeek-Math) for their open-source code.
