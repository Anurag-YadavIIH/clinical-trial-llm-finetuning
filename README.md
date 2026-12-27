# Clinical Trial Data Extraction with a Fine-Tuned LLM

The goal of this project is to train a small open language model to read the abstract of a clinical trial and return its key facts as structured data: who was studied, what was tested, what it was compared with, what was measured and how many people took part. People who review medical evidence often collect these facts by hand from one paper after another, so a small model that does it reliably, with its mistakes measured openly, could save them a lot of work.

These facts follow PICO, the standard way to describe a clinical study: **P**opulation, **I**ntervention, **C**omparison and **O**utcome. This is a research project, not a tool for clinical use.

In technical terms: fine-tune an open instruct model (1.5B to 3B parameters) with QLoRA on PubMed abstracts, and measure whether it beats prompting the same model and a larger hosted model. The test set is labelled by medical experts.

**Result:** on 183 expert-labelled abstracts, the fine-tuned Qwen3-1.7B reaches a mean field F1 of 0.602, against 0.478 for the same model with a few-shot prompt and 0.471 with a zero-shot prompt. Both gains are clear by the rule fixed before the test. For control groups, no gain is shown.

The model extracts four lists of phrases copied from the abstract (population, intervention, control, outcomes) and the sample size as a number. The fields come from the `ExtractedStudy` schema of a separate project, medical-research-agent, after checking which ones the labels in the EBM-NLP 2.0 dataset support. Comparison is narrowed to placebo-type controls, and study design is dropped because 99.6% of the abstracts are randomised trials. The reasons are in [docs/data.md](docs/data.md).

## Setup

You need Git, [uv](https://docs.astral.sh/uv/) and Python 3.10 or newer (uv can install Python for you).

```bash
git clone https://github.com/Anurag-YadavIIH/clinical-trial-llm-finetuning.git
cd clinical-trial-llm-finetuning
uv sync
uv run pytest -q
```

This installs the project and runs its tests. Tests that need the dataset or the training packages are skipped.

**The trained model is not published**, because it was trained on data without a stated licence. To use it, you have to train it yourself with the steps below.

## How to reproduce

1. **Get the data.** Download EBM-NLP 2.0 and build the splits with `uv run python scripts/build_dataset.py`. The steps are in [docs/data.md](docs/data.md#rebuild).
2. **Run the baselines.** Build the prompts, run Qwen3-1.7B on a GPU ([notebook](notebooks/phase3_baselines.ipynb)) and the hosted model with your own Groq key, see [docs/baselines.md](docs/baselines.md).
3. **Train.** One run took 4 h 47 min on a free Kaggle T4, see [docs/training.md](docs/training.md) and the [notebook](notebooks/phase4_training.ipynb).
4. **Run the final test.** The plan, commands and results are in [docs/final_test.md](docs/final_test.md).
5. **Optional: run the model on a laptop** with Ollama, see [docs/local.md](docs/local.md).

The notebooks read their files from private Kaggle datasets, so you need to upload your own copies and attach them to the notebook. Another training run will not give exactly the same numbers.

## Status

| Phase | State |
| --- | --- |
| 1. Data: dataset choice, field check, PMID splits, locked test set | done, see [docs/data.md](docs/data.md) |
| 2. Evaluation: scorer, metric definitions, checks on validation | done, see [docs/evaluation.md](docs/evaluation.md) |
| 3. Baselines: prompts, scripts and rules | done, see [docs/baselines.md](docs/baselines.md) |
| 4. QLoRA training | done, epoch 2 chosen on validation, see [docs/training.md](docs/training.md) |
| Final test of phases 3 and 4, against expert labels | done, fine-tuning helps, see [docs/final_test.md](docs/final_test.md#results) |
| 5. Ablation: LoRA rank and training-set size | done on validation, settings unchanged, see [docs/experiments.md](docs/experiments.md#results) |
| 6. Serving with Ollama | done, 4-bit version runs on a GTX 1050, see [docs/local.md](docs/local.md) |
| 7. Integration into medical-research-agent | done, merged into the main version of [that project](https://github.com/Anurag-YadavIIH/medical-research-agent#optional-local-extraction-with-ollama) as an option, off by default |

## Results

Mean field F1 measures how well the extracted words match the labelled words, averaged over the four text fields: 1 is perfect, 0 is no match.

### Final test: 183 abstracts labelled by medical experts

The systems, settings and success rule were written down before the test ([docs/final_test.md](docs/final_test.md)), and the test set was scored once.

| System | Mean field F1 (95% interval) | JSON valid | Hallucinated values |
| --- | --- | --- | --- |
| **Qwen3-1.7B, fine-tuned** | **0.602** (0.572 to 0.633) | 0.989 | 0.005 |
| Qwen3-1.7B, few-shot | 0.478 (0.443 to 0.515) | 0.995 | 0.164 |
| Qwen3-1.7B, zero-shot | 0.471 (0.436 to 0.502) | 0.995 | 0.116 |
| gpt-oss-120b on Groq, few-shot | 0.505 (0.476 to 0.534) | 1.000 | 0.038 |
| Crowd labels, human reference | 0.707 (0.675 to 0.734) | 1.000 | 0.000 |

**Fine-tuning helps.** The fine-tuned model is ahead of few-shot by 0.124 (95% interval 0.083 to 0.162) and of zero-shot by 0.131 (0.087 to 0.181). The rule asked for both intervals to lie above 0. It is also ahead of the much larger hosted model by 0.097 (0.056 to 0.139), but that comparison is only for scale: the hosted model used the same prompt as the small one, and nothing was adjusted for it.

What the test also shows:

- **Control is still weak.** Its F1 is 0.398, no gain over prompting is shown, and the model misses 20 of the 53 labelled controls.
- **It often gives a sample size when there may be none.** It is right in 143 of the 146 documents with a labelled number. Where the experts gave no clear total, it left the field empty in only 15 of 37.
- **It stays below the crowd labels**, by 0.105.
- **It is one training run with one seed**, and the public abstracts may have been seen by any of the models before.
- **The 4-bit laptop version was not run on the test set.** These scores are for the full float16 model.

### Validation: 464 abstracts with crowd labels

These scores were used to choose the epoch. They cannot be compared directly with the test scores, because the labels come from different people.

| Model | JSON valid | Mean field F1 | Hallucinated values |
| --- | --- | --- | --- |
| Qwen3-1.7B, zero-shot | 0.998 | 0.463 | 0.126 |
| Qwen3-1.7B, few-shot | 0.989 | 0.475 | 0.157 |
| Qwen3-1.7B, fine-tuned (epoch 2) | 1.000 | 0.619 | 0.004 |

On validation, the fine-tuned model is ahead of few-shot prompting by 0.144 (95% interval 0.110 to 0.178) and of zero-shot by 0.156 (0.128 to 0.186). Training took 4 h 47 min on one free Kaggle T4 GPU. Validation loss after each of the three epochs was 0.248, 0.233 and 0.236.

Epoch 2 was chosen by a rule fixed before training: epoch 3 scored 0.622, and when two epochs agree to within 0.005 the earlier one is taken.

What the validation scores do not show:

- **Epoch 2 was picked on these same documents**, so its score is slightly too good.
- **Control is weak here too.** The model misses 42% of the labelled controls, and its gain on this field over few-shot is not shown (+0.074, interval -0.054 to +0.199).
- **Few hallucinated values means faithful copying, not correct answers.** A real phrase in the wrong field does not count.
- **Sample size is only half checked.** The model is right in 97% of the documents with a labelled number. It also gives a number in 154 of the 202 documents without one. The crowd labels cannot show whether that is a mistake, which is why the final test checks it against the experts.
- **Part of the gain can be annotation style**, and this is one training run with one seed.

The output files do not record which checkpoint made them, so the epoch numbers rest on the file names and the order in the Kaggle log. All numbers, intervals and limits: [docs/baselines.md](docs/baselines.md) and [docs/training.md](docs/training.md).

### Does the LoRA rank or the amount of data matter?

Four more training runs, scored on the same 464 validation abstracts. They do not change the final test result.

| Training run | Mean field F1 | Difference from the reference (95% interval) |
| --- | --- | --- |
| Reference: rank 16, all 3,966 abstracts | 0.619 | |
| Rank 8 | 0.608 | -0.011 (-0.021 to -0.002) |
| Rank 32 | 0.622 | +0.003 (-0.012 to +0.016) |
| Half of the abstracts (1,983) | 0.604 | -0.015 (-0.032 to +0.006) |
| A quarter of the abstracts (992) | 0.573 | -0.046 (-0.064 to -0.029) |

- **The rank matters little.** Rank 8 is slightly worse, and no difference is shown for rank 32.
- **The amount of data matters more.** A quarter of the data is clearly worse. With half of it the score is lower, but that difference is not shown.
- **Limits:** each setting was trained once, and the reference has a small advantage because its epoch was picked on these same abstracts.

The plan was written before the runs. Plan, all numbers and limits: [docs/experiments.md](docs/experiments.md).

### How does it compare with an OpenAI model?

An extra run after the final test, for scale. It does not change the final test result. gpt-6-luna got the same few-shot prompt as the base model, on the same 464 validation abstracts.

| System | Mean field F1 (95% interval) | Sample size correct | Hallucinated values |
| --- | --- | --- | --- |
| Qwen3-1.7B, few-shot | 0.475 (0.450 to 0.502) | 0.870 | 0.157 |
| gpt-6-luna, few-shot | 0.562 (0.545 to 0.581) | 0.840 | 0.005 |
| **Fine-tuned Qwen3-1.7B** | **0.619 (0.597 to 0.642)** | 0.973 | 0.004 |

- **The fine-tuned model scores higher on this task and in this labelling style**, by 0.057 (0.028 to 0.084).
- **It had an advantage, so this does not show that it is the better model.** It was trained on this labelling style, and its epoch was picked on these same abstracts. gpt-6-luna saw three examples, and the prompt was not tuned for it. Part or all of the gap may be that advantage.
- **Control groups:** no clear difference in F1. gpt-6-luna misses fewer real ones (9% against 42%), but names one more often where there is none (35% against 12%).
- **Cost:** about $0.20 for the 464 abstracts.

The plan was written before the run. Plan, all numbers and limits: [docs/openai_comparison.md](docs/openai_comparison.md).

## How this was built

Built by Anurag Yadav, with help from Claude Code, an AI coding assistant.

## Data

The abstracts and labels are not in this repository. EBM-NLP has no stated licence and PubMed abstracts are copyrighted, so the repository holds only code, PMID lists and hashes. See [docs/data.md](docs/data.md) for how to download and rebuild the data.

## Credits and licence

- **Dataset:** EBM-NLP 2.0, from Benjamin Nye, Junyi Jessy Li, Roma Patel, Yinfei Yang, Iain Marshall, Ani Nenkova and Byron Wallace, [A Corpus with Multi-Level Annotations of Patients, Interventions and Outcomes to Support Language Processing for Medical Literature](https://aclanthology.org/P18-1019/), ACL 2018. Its [repository](https://github.com/bepnye/EBM-NLP) states no licence.
- **Base model:** [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) by the Qwen team, under the Apache 2.0 licence.
- **This repository:** the code is under the [MIT licence](LICENSE). The licence does not cover the EBM-NLP dataset, the PubMed abstracts or the Qwen model.
