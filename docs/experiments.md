# Experiments: LoRA rank and training-set size

Phase 5 of the project. **This plan was written on 25 December 2026, before any of these runs was started.** Results will be added
below it.

**Questions.** Does the LoRA rank matter for this task? Would more training documents help, or is the model already near what
this data can give?

Everything here uses training and validation data only. **Nothing here replaces the final test result** or changes the model it was
made with ([final_test.md](final_test.md)). If a variant turns out better, that is a validation finding and is reported
next to the final result.

## Runs

The reference is the model of phase 4: rank 16, all 3,966 training documents, checkpoint 496 (epoch 2). It is not trained again; its
validation answers are used as they are. Each run changes one thing.

| Run | Rank | Alpha | Training documents | Steps per epoch | Stops at step |
| --- | --- | --- | --- | --- | --- |
| reference (phase 4, epoch 2) | 16 | 32 | 3,966 | 248 | 496 |
| `rank8` | **8** | 16 | 3,966 | 248 | 496 |
| `rank32` | **32** | 64 | 3,966 | 248 | 496 |
| `data50` | 16 | 32 | **1,983** | 124 | 248 |
| `data25` | 16 | 32 | **992** | 62 | 124 |

- **Two epochs with the schedule of three.** The reference is a run of three epochs, looked at after the second. Its learning rate
  had not reached zero there. A run planned for two epochs would have another schedule, which would be a second change. So each run
  follows the schedule of a three-epoch run and is stopped after epoch 2.
- **Alpha moves with the rank**, so that alpha / rank stays at 2 as in [training.md](training.md). With a fixed alpha, the
  size of the update would change too.
- **The smaller training sets** are chosen by a fixed random order of the PMIDs (seed 0). The 992 documents are part of the 1,983.
- **Fewer documents also means fewer steps**, because the number of epochs is kept. The size runs answer "what if there had been less
  data", not "what does the same amount of training do on less data".
- `data25` saves twice per epoch instead of four times, because 62 steps cannot be split into four equal parts. This does not change the
  training.
- Seed, prompt, loss mask, learning rate, batch size, package versions, merging and generation (batch size 16) are those of phase 4.

## How the runs are judged

- **Metric:** mean field F1 on the 464 validation documents, with crowd labels.
- **Comparison:** each run minus the reference, with a paired 95% bootstrap interval (2,000 resamples, seed 0), as in
  [evaluation.md](evaluation.md). That gives four comparisons, and all four are reported.
- **A difference counts as shown only if its interval does not contain 0.** Otherwise the text says "no difference shown", which does not
  mean that the two are equal.
- Mean unique-token F1, the F1 of each field and the number of outputs that hit the token limit are reported, but do not decide.
- Only the checkpoint at the end of epoch 2 is scored in each run.
- A run is repeated only for a technical fault, and the fault is written down here.

## Limits known in advance

- **One seed per run.** The intervals cover the choice of documents, not how much a second training run would differ. A small difference
  between two ranks can be chance even if its interval excludes 0.
- **The reference has a small advantage.** Its epoch was picked on these same validation documents, those of the other runs were not.
- The scores are against crowd labels.
- With two sizes and the full set, the data curve has only three points.

## Cost (estimate)

From the 4 h 47 min of the 744 steps of phase 4: about 3.2 hours each for `rank8` and `rank32`, 1.6 for `data50` and 0.8 for
`data25`. With merging and generation that is **about 10 GPU hours** of the 30 that Kaggle gives per week.

## Commands

```bash
uv run python scripts/build_training_upload.py --out-dir outputs/phase5/kaggle_upload
# on Kaggle, through notebooks/phase5_experiments.ipynb, once per run
python train_qlora.py train --out /kaggle/working/run-rank8 --stop-after-epoch 2 --rank 8
python train_qlora.py train --out /kaggle/working/run-rank32 --stop-after-epoch 2 --rank 32
python train_qlora.py train --out /kaggle/working/run-data50 --stop-after-epoch 2 --train-share 0.5
python train_qlora.py train --out /kaggle/working/run-data25 --stop-after-epoch 2 --train-share 0.25 --saves-per-epoch 2
# on the laptop, once per run
uv run python scripts/evaluate.py outputs/phase5/rank8_val.jsonl \
    --compare outputs/phase4/tuned_val_epoch2.jsonl --out outputs/phase5/val_rank8_vs_reference.json
```

## Results

Run on 26 and 27 December 2026, once each, on Kaggle T4 GPUs. **Validation only: these numbers are not test results**, and the final
test result stays as it is. All numbers with their intervals: `docs/experiments_val.json`. Brackets are 95% bootstrap intervals.

**In short.** The rank matters little: rank 8 is slightly worse, and for rank 32 no difference is shown. The amount of data matters more:
a quarter of the documents is clearly worse. With half of them the score is lower too, but that difference is not shown.

| Run minus reference | **Mean field F1 (decides)** | Shown? | Mean unique-token F1 |
| --- | --- | --- | --- |
| `rank8` | -0.011 [-0.021, -0.002] | yes, lower | -0.011 [-0.022, -0.002] |
| `rank32` | +0.003 [-0.012, +0.016] | no | +0.001 [-0.015, +0.014] |
| `data50` | -0.015 [-0.032, +0.006] | no | -0.015 [-0.034, +0.007] |
| `data25` | -0.046 [-0.064, -0.029] | yes, lower | -0.045 [-0.066, -0.027] |

The other metrics do not decide:

| Metric | Reference | `rank8` | `rank32` | `data50` | `data25` |
| --- | --- | --- | --- | --- | --- |
| Rank, training documents | 16, 3,966 | 8, 3,966 | 32, 3,966 | 16, 1,983 | 16, 992 |
| Validation loss at the end of epoch 2 | 0.233 | 0.237 | 0.229 | 0.253 | 0.277 |
| **Mean field F1** | 0.619 [0.597, 0.642] | 0.608 [0.585, 0.632] | 0.622 [0.599, 0.644] | 0.604 [0.581, 0.628] | 0.573 [0.551, 0.595] |
| Mean unique-token F1 | 0.637 [0.614, 0.661] | 0.626 [0.603, 0.650] | 0.638 [0.614, 0.661] | 0.622 [0.598, 0.647] | 0.592 [0.568, 0.614] |
| Population F1 | 0.759 [0.741, 0.777] | 0.748 [0.727, 0.767] | 0.757 [0.738, 0.776] | 0.739 [0.717, 0.758] | 0.708 [0.684, 0.728] |
| Intervention F1 | 0.627 [0.602, 0.652] | 0.621 [0.595, 0.645] | 0.623 [0.596, 0.651] | 0.598 [0.573, 0.622] | 0.590 [0.564, 0.617] |
| Control F1 | 0.372 [0.294, 0.456] | 0.357 [0.278, 0.439] | 0.380 [0.301, 0.462] | 0.371 [0.290, 0.456] | 0.306 [0.233, 0.381] |
| Outcomes F1 | 0.718 [0.698, 0.736] | 0.706 [0.686, 0.726] | 0.726 [0.708, 0.744] | 0.709 [0.690, 0.729] | 0.691 [0.672, 0.711] |
| JSON valid | 1.000 [1.000, 1.000] | 0.998 [0.994, 1.000] | 1.000 [1.000, 1.000] | 0.991 [0.983, 0.998] | 0.974 [0.959, 0.987] |
| Hallucinated values | 0.004 [0.002, 0.006] | 0.005 [0.003, 0.008] | 0.003 [0.001, 0.004] | 0.005 [0.003, 0.007] | 0.007 [0.005, 0.009] |
| Control missed | 0.423 [0.338, 0.507] | 0.454 [0.370, 0.543] | 0.392 [0.313, 0.477] | 0.408 [0.328, 0.492] | 0.577 [0.492, 0.664] |
| Sample size accuracy | 0.973 [0.951, 0.992] | 0.973 [0.953, 0.992] | 0.977 [0.958, 0.993] | 0.973 [0.953, 0.992] | 0.939 [0.908, 0.968] |
| Outputs that hit the token limit | 0 | 1 | 0 | 2 | 8 |
| Outputs that are not valid JSON | 0 | 1 | 0 | 4 | 12 |

| Run minus reference | Population F1 | Intervention F1 | Control F1 | Outcomes F1 |
| --- | --- | --- | --- | --- |
| `rank8` | -0.011 [-0.023, -0.000] | -0.007 [-0.017, +0.004] | -0.015 [-0.049, +0.016] | -0.011 [-0.021, -0.003] |
| `rank32` | -0.002 [-0.014, +0.008] | -0.004 [-0.018, +0.009] | +0.009 [-0.047, +0.058] | +0.008 [+0.000, +0.016] |
| `data50` | -0.020 [-0.036, -0.006] | -0.030 [-0.047, -0.013] | -0.001 [-0.064, +0.075] | -0.008 [-0.019, +0.002] |
| `data25` | -0.052 [-0.074, -0.032] | -0.038 [-0.054, -0.019] | -0.066 [-0.133, -0.010] | -0.027 [-0.040, -0.014] |

**What this shows**

1. **Rank 16 was a reasonable choice.** Rank 8 loses 0.011, and its interval ends just below 0. Such a small difference can still be
   chance, because each rank was trained once. Doubling the rank to 32 brought no gain that these runs can show. That does not prove
   that ranks 16 and 32 are equal.
2. **992 documents are too few.** The model loses 0.046, all four fields are lower and it misses more of the labelled controls (0.577
   against 0.423). It also wrote 12 answers that are not valid JSON, against none for the reference.
3. **The gain from more data seems to get smaller.** Mean field F1 goes from 0.573 to 0.604 to 0.619 as the documents double twice: first
   +0.031, then +0.015. The second step is not shown on the average, although population and intervention F1 alone are lower with half
   the data. The model may still gain a little from more documents, but these runs did not test more than 3,966.

**What it does not show**

- **One run and one seed per setting.** A second training run could move any of these scores by an amount that was not measured.
- **The reference has a small advantage**, because its epoch was picked on these same documents. This can make the other runs look
  slightly worse than they are, which matters most for the small difference of `rank8`.
- **Less data also meant fewer training steps** (248 and 124 instead of 496). The runs cannot separate the two effects.
- The scores are against crowd labels, and none of these models was run on the test set.

**The settings do not change.** The model of phase 4 stays the final model.

**Checks before scoring.** Each run answered the same 464 documents in the same order, with the planned rank, alpha, documents and stop
step, and its log shows no crash and no memory error. No run was repeated. The four runs took 10.7 GPU hours, close to the estimate
of 10.
