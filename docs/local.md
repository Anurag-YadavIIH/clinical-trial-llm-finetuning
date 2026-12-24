# Local model: GGUF and Ollama

Phase 6 of the project. The goal is to run the fine-tuned model on the laptop (GTX 1050 with 4 GB, 8 GB RAM) and to measure what the
4-bit version costs in quality.

This page uses validation data only. The final test is made with the float16 model on Kaggle ([final_test.md](final_test.md)), not with
this version.

## Steps

1. **Merge and convert on Kaggle**, with `notebooks/phase6_convert.ipynb` and no GPU, because the merge needs more free memory than the
   laptop has. Checkpoint 496 is merged into the float16 base model with the script of the final test, converted to GGUF (f16) with
   llama.cpp v1.2.0 and quantised to Q4_K_M. The notebook is private, and only the Q4_K_M file is downloaded.
2. **Put the file** in `outputs/phase6/`, which git ignores, and compare its SHA-256 with `gguf_info.json`.
3. **Create the model** in Ollama with `serving/Modelfile`. It holds the instructions and greedy decoding without a repeat
   penalty. The chat format comes from the GGUF file. **Requests must turn thinking off** (`"think": false`, or `--think=false` with
   `ollama run`): it is on by default, and the prompt then lacks the 4 tokens of the empty think block used in training.
4. **Score it** on the validation prompts. The script stops if a prompt has another number of tokens than on Kaggle.

```bash
ollama create pico-extract -f serving/Modelfile
uv run python scripts/run_ollama.py --prompts outputs/phase4/kaggle_upload/val_zero_shot.jsonl \
    --reference outputs/phase4/tuned_val_epoch2.jsonl --out outputs/phase6/local_val.jsonl
uv run python scripts/evaluate.py outputs/phase6/local_val.jsonl \
    --compare outputs/phase4/tuned_val_epoch2.jsonl --out outputs/phase6/val_local_vs_kaggle.json
```

## How it is judged

The local version is compared with the float16 answers of the same checkpoint on the same validation documents: mean field F1 with a
paired 95% interval, valid JSON and hallucinated values. Speed and memory are reported as measured on the laptop.

The model is not published, because it was trained on data without a stated licence.

## Results

**These are validation scores against crowd labels, not the final result.** All 464 documents were run on 25 December 2026 with Ollama
0.40.25. Every prompt had the same number of tokens as on Kaggle. All numbers: `docs/local_val.json`. Brackets are 95% bootstrap
intervals, and differences are paired.

| Metric | Kaggle, float16 | Laptop, 4-bit | Difference |
| --- | --- | --- | --- |
| **Mean field F1** | 0.619 [0.597, 0.642] | 0.608 [0.587, 0.630] | **-0.011 [-0.026, +0.003]** |
| Mean unique-token F1 | 0.637 [0.614, 0.661] | 0.620 [0.599, 0.641] | -0.017 [-0.033, -0.003] |
| Population F1 | 0.759 | 0.737 | -0.023 [-0.040, -0.007] |
| Intervention F1 | 0.627 | 0.604 | -0.023 [-0.043, -0.003] |
| Control F1 | 0.372 | 0.383 | +0.011 [-0.045, +0.062] |
| Outcomes F1 | 0.718 | 0.710 | -0.008 [-0.017, +0.002] |
| Control named where none is labelled | 0.120 | 0.180 | +0.060 [+0.030, +0.094] |
| Control missed | 0.423 | 0.308 | -0.115 [-0.172, -0.062] |
| Sample size accuracy | 0.973 | 0.966 | -0.008 [-0.023, +0.008] |
| JSON valid | 1.000 | 0.994 | -0.006 [-0.015, +0.000] |
| Hallucinated values | 0.004 | 0.006 | +0.002 [-0.001, +0.004] |

| On the laptop (GTX 1050, 4 GB) | Measured |
| --- | --- |
| File size | 1.1 GB (float16: 3.4 GB) |
| Memory | 1.6 GB, all of it on the graphics card, with a context of 4,096 tokens |
| Time per document | 5.0 s at the median, 8.8 s at the 95th percentile, without loading the model |
| Speed | 44.5 output tokens per second |

**What this shows**

1. **The 4-bit version is usable, with a small cost.** The drop in mean field F1 is not shown, because its interval includes 0. But the
   drops in population F1, intervention F1 and unique-token F1 are small and do exclude 0, so "no loss" would be wrong.
2. **It answers differently, not only a little worse.** It lists more phrases: 18% more for intervention and 49% more for control. So
   it misses fewer controls, and names more that are not labelled. Only 25 of 464 answers are identical in every field.
3. **Three answers were not valid JSON**, two of them because they hit the token limit. The float16 model had none.

**Limits**

- The two versions differ in more than the 4-bit weights: another program, another GPU and one document at a time instead of 16. The
  f16 GGUF file was not scored, so the effects cannot be separated.
- With this many metrics, some intervals exclude 0 by chance.
- The final test result belongs to the float16 model and does not carry over to this version.

**Problem on a laptop with 8 GB RAM.** Ollama keeps earlier prompts in RAM, up to 8 GB. After 53 documents that had grown to 4.6 GB and the
model crashed. `scripts/run_ollama.py` therefore unloads the model every 10 documents, and the run continued from the saved
answers. A single request is not affected.
