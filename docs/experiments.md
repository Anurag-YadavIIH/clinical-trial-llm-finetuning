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

Not run yet.
