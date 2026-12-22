# pico-extract-llm

Fine-tune a small open instruct model (1.5B to 3B parameters) with QLoRA to
extract structured study data from PubMed abstracts, and measure honestly
whether fine-tuning helps. Phase 1 decisions are in docs/data.md: read it
before starting any phase.

## Rules
- Do one phase, then stop and wait for Anurag.
- Never invent results. Leave metrics blank until a run produces them.
- Report it plainly if fine-tuning does not beat the baseline.
- The test set is locked. Choose settings on validation only.
- medical-research-agent is read-only until phase 7.
- Do not create or push to a GitHub repo until Anurag says so.
- Keep training dependencies separate from evaluation and serving ones.
- Never commit abstracts, labels, model weights, checkpoints or .env files.
- Do not use em dashes in any writing.

## Hardware and storage
- Laptop: GTX 1050, 4 GB VRAM. Use it for evaluation code and serving only.
- Training: one free Kaggle or Colab T4 GPU, through a notebook.
- Keep environments, model files and caches on the D drive, not C. Check
  HF_HOME before downloading any model.

## Phases
1. Data: done.
2. Evaluation: JSON validity, per-field precision, recall and F1 on token
   overlap, sample-size accuracy, hallucinated-value rate, bootstrap 95%
   confidence intervals.
3. Baselines: the base model zero-shot and few-shot, plus a larger hosted
   model, all on the same test set. Zero-shot and few-shot prompts must state
   the labelling convention (copy every distinct mention verbatim). Few-shot
   is the main baseline that fine-tuning must beat. See docs/evaluation.md.
4. Training: QLoRA with transformers, peft, trl and bitsandbytes, in a
   notebook for one free T4. Save checkpoints, resume after disconnects, log
   to MLflow.
5. Ablation: LoRA rank and training-set size, chosen on validation only.
6. Serving: merge and quantise, run through Ollama, report latency and memory
   on the GTX 1050.
7. Integration: optional provider in medical-research-agent.
