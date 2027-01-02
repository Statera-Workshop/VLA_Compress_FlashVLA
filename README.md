# VLA_Compress_FlashVLA

**PAI-SG Phase 11 `FlashVLA` - S-verification FAILED - challengers welcome**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| FlashVLA | `control.action_policy` | supervised (imitation) | from_scratch action expert on a frozen public VLM, S budget | fail(below_min) | 0.120 | 0 / 6 |

## Method

Nothing is trained for the compression: half of the image tokens are kept by an SVD information-contribution score, and steady motion reuses the rest of the previous chunk. Reference as above for an ignored instruction; minimum = the larger of reference + 0.20 and 0.9 x the success of the uncompressed policy of the same run (see `result.json`). Base shared by the VLA repositories of this phase: frozen public SmolVLM-256M-Instruct (first 12 language layers, Apache-2.0) and a flow-matching action expert (4 layers, 384 wide), the layout of SmolVLA at a smaller size. In all of them two pointer queries made from the instruction attend to the image tokens, trained with an auxiliary loss on the demonstrated block and plate positions (not part of the papers). **These are not the SmolVLA weights and not the authors' base model.**

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Think twice, act once: Token-aware compression and action reuse for efficient inference in vision-language-action models, 2025

## Results

Data: synthetic 2D table world written for this check (3 blocks and 2 plates of 5 different colours, instruction "put the <colour> block on the <colour> plate"); 6,000 frames from a noisy scripted expert; 200 fixed test scenes in closed loop.

Value: closed-loop success rate (right block released on the right plate within 48 steps).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `va_flashvla_v2` | 0.120 | 0.165 | 0.585 | 0.624 -> 0.041 | fail(below_min) |
| 778 | `va_flashvla_v2_s778` | 0.835 | 0.165 | 0.895 | 0.415 -> 0.013 | fail(below_min) |
| 779 | `va_flashvla_v2_s779` | 0.130 | 0.165 | 0.608 | 0.624 -> 0.038 | fail(below_min) |
| 780 | `va_flashvla_v2_s780` | 0.830 | 0.165 | 0.900 | 0.392 -> 0.013 | fail(below_min) |
| 781 | `va_flashvla_v2_s781` | 0.820 | 0.165 | 0.891 | 0.383 -> 0.013 | fail(below_min) |
| 782 | `va_flashvla_v2_s782` | 0.075 | 0.165 | 0.594 | 0.609 -> 0.039 | fail(below_min) |

All 6 finished seeds: mean 0.468, range 0.075 - 0.835 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| trained_params | 14618117 |
| base | SmolVLM-256M-Instruct (first 12 language layers, frozen) + flow-matching expert |
| bs | 32 |
| demos | 6000 |
| simple_reference | 0.165 |
| train_min | 15.0 |
| success_uncompressed | 0.65 |
| success_pruning_path_keeping_all | 0.66 |
| image_tokens_kept_of_64 | 32.0 |
| reused_chunks | 0.0173 |
| peak_vram_gb | 2.16 |

</details>

One synthetic task with simple graphics and idealised gripping. This says nothing about LIBERO, SimplerEnv or real robots, and speed-ups claimed in the paper were not measured.

## Earlier version (kept)

First version: an error of ours, not a result of the method. The instruction stands before the image, so under the causal mask its attention to the image was always zero; the token score was undefined and instruction tokens were dropped. Version 2 computes this relevance without the causal mask.

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `va_flashvla` | 0.030 | 0.165 | 0.590 | 0.618 -> 0.039 | fail(below_min) |

## Known failures - challengers welcome

**This method did not pass the S rule here (seed 777).** The failed runs are published as they are:

- seed 777 (`va_flashvla_v2`): fail(below_min) - 0.11999999731779099 < 0.585
- seed 778 (`va_flashvla_v2_s778`): fail(below_min) - 0.8349999785423279 < 0.8955
- seed 779 (`va_flashvla_v2_s779`): fail(below_min) - 0.12999999523162842 < 0.6075
- seed 780 (`va_flashvla_v2_s780`): fail(below_min) - 0.8299999833106995 < 0.9
- seed 781 (`va_flashvla_v2_s781`): fail(below_min) - 0.8199999928474426 < 0.891
- seed 782 (`va_flashvla_v2_s782`): fail(below_min) - 0.07499999552965164 < 0.594

If you can make it pass on the same data and budget, please open an Issue or a Pull Request with your change and the resulting `results/<run>/` files.

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs.

## Weights

Release v1.0: `va_flashvla_v2_model.pth` (58.5 MB), SHA-256 `89601b7f2421aed5cf24d27bade218122dbc0f7b29f7144b0fef9fac2486947b`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_vla.py --model flashvla --name va_flashvla_v2
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
