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
3. **Create the model** in Ollama with `serving/Modelfile`. It holds the chat format of training (thinking off), the instructions and
   greedy decoding without a repeat penalty.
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

Not run yet.
