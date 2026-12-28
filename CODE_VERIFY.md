# MobileVLA-R1 code and experiment verification

**The revised manuscript's headline navigation results are reproducible from the supplied episode logs.** The selected policy succeeded on 1,141 of 1,839 R2R episodes and 754 of 1,223 English (en-US) RxR episodes. All 46 CPU regression tests in the supplied source passed. Two issues prevent end-to-end sign-off on the released instructions. The expert-only collector crashes on its first transition, and the RxR summarizer emits nonfinite values for two published metrics.

## Evidence reviewed

Three independent agents reviewed the manuscript, implementation, logs and model packaging. The primary evidence is the uploaded 20-page PDF and the three December Drive archives. The source under this release directory preserves the supplied files. The review adds a standalone score verifier and a one-transition regression test for expert demonstration collection. [Manuscript](releases/2026-12-27/MobileVLA-R1.pdf) · [Source snapshot](releases/2026-12-27/code)

| Input | SHA-256 |
| --- | --- |
| Revised manuscript PDF | `1e64cfbd0a105a952c75c2f7f4d17a95d0042223cdc6a0a44f1dc886f85e9576` |
| Code archive | `c13dde0f21873da1787b877a9768d7af2004327441dec0a0379d6125c299cef9` |
| Training and evaluation log archive | `a4b285ebd77317d86a3692d9bf761254479c7557643135c502fd383d3121babd` |
| Final adapter tar | `15f845e39c7e8d93564a90cd5796f7a5c574190f92624a2447272d53c21c9045` |

The title page lists the School of Computer Science and Guanghua School of Management at Peking University. No red textual TBD marker was found in this PDF. Red labels in illustrations were checked separately. The invited Overleaf working copy was inaccessible. The affiliation and table checks apply to the compiled PDF identified above.

## Navigation results

Each ID in the final logs occurred exactly once and matched the corresponding official benchmark manifest. R2R uses the full val-unseen split. RxR uses all en-US guide episodes of val-unseen. The official RxR guide file also contains 2,446 en-IN episodes outside that cohort. The public NaVILA evaluation config likewise selects en-US. [Official episode releases](https://github.com/jacobkrantz/VLN-CE#data) · [NaVILA evaluation config](https://github.com/AnjieCheng/NaVILA/blob/76b98f233dd0fff05dfcd69435eec6740febff9d/evaluation/vlnce_baselines/config/rxr_baselines/navila.yaml#L20)

| Final 2× policy | Successes / episodes | NE (m) | Oracle success (%) | SR (%) | SPL (%) | nDTW (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R2R-CE val-unseen | 1,141 / 1,839 | 4.4408 | 67.8630 | 62.0446 | 57.2591 | 67.0709 |
| RxR-CE val-unseen, en-US | 754 / 1,223 | 5.0044 | 66.4759 | 61.6517 | 54.5816 | 66.5375 |

**The decision traces independently support the success counts.** In all 3,062 episodes, the first logged pose agreed with the official start position to rounding precision. Parsing the final action and requiring STOP within 3 m of the goal reproduced every success flag. Parsing each action into primitives and applying the 500-step cap reproduced every episode length and the separately logged simulator step count. Substituting the official precomputed R2R start distance into the SPL formula matched 1,820 of 1,839 episode scores within 0.00001. Habitat obtains this distance from the simulator at reset. The archived logs omit that reset value, so the remaining 19 SPL scores cannot be reconciled from the manifest alone. As a separate check, other runs on the same IDs implied a precise starting distance or a sufficient lower bound for 1,108 R2R and 730 RxR successes. Every one agreed with the final logged SPL to numerical precision. [Action parser](releases/2026-12-27/code/mobilevla/actions.py#L143) · [Habitat success and SPL definitions](https://github.com/facebookresearch/habitat-lab/blob/v0.1.7/habitat/tasks/nav/nav.py#L483-L552)

**RxR denominators matter.** The same 33 episodes have infinite navigation error, undefined SPL and zero success in both candidate runs. Following the manuscript, NE averages the 1,190 finite distances. SR and SPL use all 1,223 episodes, assigning zero SPL to those 33 failures. The archived final summary instead contains `Infinity` for NE and `NaN` for SPL. The independent verifier reproduces the manuscript values and rejects missing, extra or duplicated episode IDs. [Supplied summarizer](releases/2026-12-27/code/evaluation/evaluate.py#L153) · [Independent verifier](verification/recompute_vln.py)

**Checkpoint selection used the reported splits.** The 1× policy had 1,144 R2R successes and 733 RxR successes, compared with 1,141 and 754 for the 2× policy. Their unweighted mean SRs were 61.07% and 61.85%, respectively. Comparing the same episodes, the 2× policy gained 120 successes and lost 123 on R2R. It gained 112 and lost 91 on RxR. The manuscript discloses this selection. The resulting SRs describe the chosen policy on those two cohorts. An independent estimate of the selection procedure's performance requires a fresh holdout or a scale fixed before evaluation. The stated gains over NaVILA use published baseline values. The supplied R2R NaVILA run contains 638 of the expected 1,839 episodes.

## Manuscript cross-checks

| Location | Result |
| --- | --- |
| Table 2 | All eight printed entries in the MobileVLA-R1 row agree with the final episode logs at the displayed precision. The quoted +8.0 and +12.4 percentage-point SR gains follow from the published NaVILA row. |
| Tables 5 and 7 | All printed numerical cells checked against the supplied runs agree to one decimal. The loop-guard comparison has 425 R2R episodes at the step limit with the guard off and 162 with it on. On all 778 val-seen episodes the final 2× policy gained 117 successes and lost 77 relative to RGB-only SFT. The paired SR difference was 5.1414 points with a standard error of 1.7819, matching Section 5.3. |
| Table 6 | Fifteen of sixteen cells match. For progress credit without the stop penalty, the logged SPL after selecting the 400 IDs in the archived val-seen subset is 63.249902%. Rounded directly to one decimal it is **63.2%**. The draft prints **63.3%**. |
| Section 4.3 and Figure 6 | The final SFT log reaches 8,261/8,261 updates. The GRPO log reaches 1,041/1,041 and reports 272 groups used and 66,629 training actions. The final collection has 1,252 R2R rollouts over 179 official train IDs and 744 RxR rollouts over 106 official train IDs, totaling 1,996 over 285 episodes as reported in Section 5. Only 200 groups contain eight logged rollouts. The other 85 contain one to seven. Each of eight archived ranks targeted 270 R2R and 120 RxR episodes, or 3,120 rollouts in total. The README sampling commands launch four ranks at their default settings, one draw per rank. Reproducing the archived schedule requires eight ranks and the original stopping or retention rule. [Launcher](releases/2026-12-27/code/slurm/eval.sh#L13) |
| Sections 4 and 5, multimodal projections | The paper describes one linear projection per modality. The RGB checkpoint uses NaVILA’s patch downsampling, layer normalization and two linear layers separated by GELU. The depth and point features do use linear projections. Specify the RGB architecture in the text accompanying Eq. 2. [RGB projector](releases/2026-12-27/code/mobilevla/model.py#L26) |
| Section 5.3, spatial reasoning | The SFT R2R log has 78,533 decisions. For 78,532 predictions with all three labeled directions, clearance MAEs are 0.2123, 0.4345 and 0.2032 m, and the median baselines are 0.853473, 1.763297 and 0.844972 m. One prediction repeated the ahead label. The logged poses omit the reference waypoint index used by the released target functions, leaving the 29-degree waypoint and remaining-distance error claims unverified. [Target functions](releases/2026-12-27/code/mobilevla/data.py#L293) |
| Table 1 and Section 3 | The pinned public dataset contains 18,386 Episode, 68,717 Step and 38,043 Nav annotations. Table 1 reports approximately 78,000 Step samples, so the released Step subset needs a count or version explanation. The Nav file includes 2,574 val-seen and 5,068 val-unseen rows. The revised manuscript explicitly excludes this corpus from its current VLN training. [Public annotation revision](https://huggingface.co/datasets/AIGeeksGroup/MobileVLA-CoT/tree/1f80df559fa088010fd6654ceceda000084f644f) |
| Table 3, QUARD | The revised PDF correctly prints **0.70** for the mean of its six displayed rates (0.698333). Rates of 0.89, 0.71, 0.65 and 0.58 remain incompatible with a single set of 25 binary outcomes per task. Possible pooling across runs would require different denominators in the caption. This is an earlier policy and the supplied archives contain no QUARD trial outcomes. |
| Table 4, Go2 | These measurements also concern an earlier policy. If each environment/difficulty cell represents one scenario of five or six tasks with five binary trials each, SRs of 0.91 and 0.86 cannot arise from either 25 or 30 trials after rounding. Per-cell counts and aggregation rules are needed. The reported 205–245 ms latency implies at most 4.08–4.88 sequential decisions/s. A 5 Hz target, an asynchronous controller and measured command delivery are distinct quantities. Historical timestamps were unavailable. |

## Code and training reproducibility

- **CPU checks passed.** All 46 tests passed with zero skips using CPython 3.10.22, PyTorch 2.7.1+cpu, Transformers 4.51.3, PEFT 0.15.2 and Accelerate 1.6.0. The suite exercises small-model generation, GRPO math, adapter/scale operations and mock control paths. [Test suite](releases/2026-12-27/code/tests)
- **Expert demonstrations cannot be collected with the documented command as shipped.** A one-episode simulator fixture exercised the normal evaluation entry point with `--collect demo --split train --expert-ratio 1 --workers 1`. It sent the first expert action, then raised `KeyError: 'last'` on the next frame. The expert branch bypasses the bookkeeping assignment reached by the learned-policy branch. Record the dispatched expert plan before continuing and rerun a complete demonstration. Historical collection logs show successful trials but cannot identify which source revision produced them. [Collector and step bookkeeping](releases/2026-12-27/code/evaluation/evaluate.py#L247) · [Reproduce the failure](verification/test_expert_collection.py)
- **GRPO replay can change the sampled input and completion.** Collection saves JPEG frames, millimetre-quantized depth and decoded text. The trainer loads those frames and tokenizes the text again before computing behavior-policy and reference log probabilities. A controlled replay changed 439,194 of 442,368 RGB channel values, rounded depth from 1.2345 m to 1.234 m, and replaced a sampled terminal ID of 128009 with 128001. Exact importance ratios require the original sampling probabilities and token IDs, plus matching observations. The test establishes the mismatch. Its effect on final scores is unknown. [Rollout storage](releases/2026-12-27/code/evaluation/evaluate.py#L112) · [Training replay](releases/2026-12-27/code/train_grpo.py#L132)
- **Fresh training and inference remain unverified.** This review recomputed archived outputs and ran CPU code checks. It did not repeat 8B training, licensed-scene Habitat rollouts or physical robot trials. The handoff contains training and evaluation logs, the final adapter, and source code. It omits the decision-level training rollouts and intermediate checkpoints referenced by the training recipe. [Training instructions](releases/2026-12-27/code/README.md)

## Model release

The December model is a delta against the pinned NaVILA base. It includes a trained RGB projector, geometry/map parameters, LLM deltas and the policy configuration. It enables depth, points, a 12×12 map, spatial reasoning and six-action memory. The previous model on the public Hub at `0c757f3e` uses RGB-only configurations. Use the December adapter for this manuscript. Loading it also requires the public NaVILA base, the Depth Anything V2 ViT-L encoder and the Point Transformer package/preset. [December adapter](https://drive.google.com/file/d/1OSKV5synt6CwTicmMJJULy2p86TXbyQ7/view) · [Pinned base](https://huggingface.co/a8cheng/navila-llama3-8b-8f/tree/b2294e96581454468d6b94f38201f4f965ef48b7) · [Previous Hub revision](https://huggingface.co/AIGeeksGroup/MobileVLA-R1/tree/0c757f3e9d1b95d8416b42e7089e1c04f3e6118a)

## Repeat the score checks

Place the author-supplied `MobileVLA-R1-log.tar.gz` in the repository root and verify its SHA-256 against the table above. Run these commands after setting `BENCHMARKS` to the directory containing the official unpacked VLN-CE episode releases. The official R2R v1-3 minimal release also provides the same val-unseen IDs.

```bash
tar -xzf MobileVLA-R1-log.tar.gz
python verification/recompute_vln.py log/eval/r2r_val_unseen_grpo_cot_x2_forward \
  --dataset r2r --episodes "$BENCHMARKS/R2R_VLNCE_v1-3_preprocessed/val_unseen/val_unseen.json.gz"
python verification/recompute_vln.py log/eval/rxr_val_unseen_grpo_cot_x2_forward \
  --dataset rxr --episodes "$BENCHMARKS/RxR_VLNCE_v0/val_unseen/val_unseen_guide.json.gz"

cd releases/2026-12-27/code
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -v
```

To reproduce the collector finding, run `python verification/test_expert_collection.py` from the repository root in the same Python environment. The test feeds the real collection entry point one expert-guided transition and expects it to save one demonstration. The December snapshot fails this additional test at line 254.
