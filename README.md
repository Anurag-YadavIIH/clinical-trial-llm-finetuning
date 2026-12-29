# Clinical Trial Data Extraction with a Fine-Tuned LLM

A small open language model, fine-tuned to read the abstract of a clinical trial and return its key facts as structured data.

> This is a research project. It is not a tool for clinical use.

## At a glance

- **What:** Qwen3-1.7B, fine-tuned with QLoRA to extract PICO data (who was studied, what was tested, what it was compared with, what was measured) and the sample size, as JSON.
- **Question:** people who review medical evidence often collect these facts by hand. Does fine-tuning a small model do this better than prompting it?
- **Result:** yes. On 183 abstracts labelled by medical experts, the mean field F1 rose from 0.478 with a few-shot prompt to **0.602**, and made-up values fell from 16.4% to **0.5%**. Control groups did not clearly improve.
- **How:** the test plan was written before the test, and the locked test set was scored once.
- **Built with:** Python, PyTorch, Hugging Face Transformers, PEFT, TRL, bitsandbytes, MLflow, Ollama, Kaggle GPUs, GitHub Actions.

![Bar charts of the final test. Mean field F1: fine-tuned Qwen3-1.7B 0.602, gpt-oss-120b 0.505, few-shot 0.478, zero-shot 0.471, crowd labels 0.707. Made-up values: 0.5%, 3.8%, 16.4%, 11.6% and 0.0%.](docs/figures/final_test.png)

*Mean field F1 measures how well the extracted words match the experts' words, averaged over the four text fields: 1 is perfect, 0 is no match. A made-up value is one that does not appear in the abstract. Crowd labels were made by people and are shown as a reference.*

## In plain words

Medical researchers combine many trials to find out whether a treatment works. First, someone has to read each paper and note the same few facts. I trained a small model on 3,966 abstracts that people had already labelled, so that it can take these notes itself. Then I tested it on abstracts it had not been trained on, labelled by medical experts. It did clearly better than the same model without training, and it almost never made something up. It still misses many control groups, so a person needs to check its answers.

## See an example

![A made-up abstract next to the model's answer. Population, intervention, outcomes and the sample size of 120 are found. The control field is empty although the abstract names usual care.](docs/figures/example.png)

*I wrote this abstract for the picture, because real ones are copyrighted. The answer is the model's first and only try. It finds the people, the treatment, the outcomes and the sample size, but it leaves the control field empty and puts "usual care" inside an intervention phrase. That is its known weak spot. The raw answer is in [docs/example_answer.json](docs/example_answer.json).*

## How it works

![Diagram of the project in six steps: data, baselines, fine-tuning, final test, laptop version, and use in the Medical Research Agent.](docs/figures/pipeline.png)

The model copies four lists of phrases from the abstract (population, intervention, control, outcomes) and gives the sample size as a number. I kept only the fields that the labels in the dataset support. "Control" means placebo, usual care and similar groups, not a second active drug. The reasons are in [docs/data.md](docs/data.md).

## What I found

### Fine-tuning helps

| System, 183 test abstracts | Mean field F1 (95% interval) | Valid JSON | Made-up values |
| --- | --- | --- | --- |
| **Qwen3-1.7B, fine-tuned** | **0.602** (0.572 to 0.633) | 98.9% | 0.5% |
| Qwen3-1.7B, few-shot prompt | 0.478 (0.443 to 0.515) | 99.5% | 16.4% |
| Qwen3-1.7B, zero-shot prompt | 0.471 (0.436 to 0.502) | 99.5% | 11.6% |
| gpt-oss-120b on Groq, few-shot prompt | 0.505 (0.476 to 0.534) | 100% | 3.8% |
| Crowd labels, human reference | 0.707 (0.675 to 0.734) | 100% | 0.0% |

The fine-tuned model is ahead of few-shot prompting by 0.124 (95% interval 0.083 to 0.162) and of zero-shot prompting by 0.131 (0.087 to 0.181). The rule fixed before the test asked for both intervals to lie above 0. The much larger gpt-oss-120b is there only for scale: it got the same prompt as the small model, and I did not tune anything for it. Details: [docs/final_test.md](docs/final_test.md#results).

### Control groups are still the weak spot

![Dot chart of F1 for each field, fine-tuned against few-shot. Population 0.78 against 0.59, outcomes 0.71 against 0.49, intervention 0.53 against 0.45, control 0.40 against 0.38 with wide intervals that overlap.](docs/figures/fields.png)

Population and outcomes improved the most. For control groups no gain is shown, and the model misses 20 of the 53 that the experts labelled. The gain for intervention may come mostly from finding repeated mentions.

### A quarter of the data is not enough

![Line charts of mean field F1 on validation. By training abstracts: 992 gives 0.573, 1,983 gives 0.604, 3,966 gives 0.619. By LoRA rank: 8 gives 0.608, 16 gives 0.619, 32 gives 0.622.](docs/figures/experiments.png)

I trained four more versions and scored them on 464 validation abstracts. With a quarter of the data the score is clearly lower, by 0.046 (0.029 to 0.064). With half of it no clear difference is shown. The adapter size (LoRA rank) matters little: rank 8 is slightly worse, and rank 32 is not clearly different. Details: [docs/experiments.md](docs/experiments.md#results).

### Compared with an OpenAI model

| System, 464 validation abstracts | Mean field F1 (95% interval) | Sample size correct | Made-up values |
| --- | --- | --- | --- |
| **Qwen3-1.7B, fine-tuned** | **0.619** (0.597 to 0.642) | 97.3% | 0.4% |
| gpt-6-luna, few-shot prompt | 0.562 (0.545 to 0.581) | 84.0% | 0.5% |
| Qwen3-1.7B, few-shot prompt | 0.475 (0.450 to 0.502) | 87.0% | 15.7% |

The fine-tuned model scores higher on this task and in this labelling style, by 0.057 (0.028 to 0.084). **This does not show that it is the better model.** It was trained on this labelling style, and I chose its training epoch on these same abstracts, while gpt-6-luna saw three examples. For control groups, gpt-6-luna misses fewer real ones (9% against 42%) but names one more often where there is none (35% against 12%). The run cost about $0.20. Details: [docs/openai_comparison.md](docs/openai_comparison.md#results).

Validation scores cannot be compared directly with the test scores, because the labels come from different people.

## Why you can trust the numbers

- **Locked test set.** The code refuses to load the test set by accident and checks its hash. No abstract is in both the training and the test data, and a search for near-copies found none.
- **Plan first.** The systems, settings and success rule were [written down before the test](docs/final_test.md), and the test set was scored once.
- **Uncertainty shown.** Every main score has a 95% interval from 2,000 bootstrap samples, and systems are compared on the same abstracts.
- **Checked scorer.** The metrics are defined and tested in [docs/evaluation.md](docs/evaluation.md). The tests run on every push.
- **Charts from data.** [scripts/make_figures.py](scripts/make_figures.py) draws every score in the charts from the result files in `docs/`.

## Limitations

- **Control groups:** see above. The F1 is 0.398.
- **Sample size:** the model is right in 143 of the 146 test abstracts with a labelled number. Where the experts gave no clear total, it correctly left the field empty in only 15 of 37, so check this value.
- **Copying is not the same as being right.** A real phrase in the wrong field does not count as made up.
- **One training run with one seed.** Another run will not give exactly the same numbers.
- **Public abstracts.** Any of the models may have seen them before.
- **The laptop version was not run on the test set.** On validation, the 4-bit version scores 0.608 against 0.619 for the full model.

## Quick start

You need Git, [uv](https://docs.astral.sh/uv/) and Python 3.10 or newer (uv can install Python for you).

```bash
git clone https://github.com/Anurag-YadavIIH/clinical-trial-llm-finetuning.git
cd clinical-trial-llm-finetuning
uv sync
uv run pytest -q
```

This installs the project and runs its tests. Tests that need the dataset or the training packages are skipped.

**The trained model is not published**, because it was trained on data without a stated licence. To use it, train it yourself:

1. **Get the data.** Download EBM-NLP 2.0 and build the splits: [docs/data.md](docs/data.md#rebuild).
2. **Run the baselines.** Prompt Qwen3-1.7B on a GPU ([notebook](notebooks/phase3_baselines.ipynb)) and the hosted model with your own Groq key: [docs/baselines.md](docs/baselines.md).
3. **Train.** One run took 4 h 47 min on a free Kaggle T4: [docs/training.md](docs/training.md) and the [notebook](notebooks/phase4_training.ipynb).
4. **Run the final test.** Plan, commands and results: [docs/final_test.md](docs/final_test.md).
5. **Optional: run it on a laptop** with Ollama. On a GTX 1050 it takes about 5 seconds per abstract: [docs/local.md](docs/local.md).

The notebooks read their files from private Kaggle datasets, so you need to upload your own copies and attach them.

## Repository map

| Folder | What it holds |
| --- | --- |
| [src/pico_extract](src/pico_extract) | Data preparation, prompts, scoring and training code |
| [scripts](scripts) | Commands for each step, from building the data to drawing the charts |
| [notebooks](notebooks) | Kaggle notebooks for the baselines, training, experiments and final test |
| [docs](docs) | Decisions, plans and full results, with the numbers as JSON |
| [splits](splits) | PMID lists for training, validation and test, and the test lock |
| [serving](serving) | Ollama setup for the laptop version |
| [tests](tests) | Automated tests |

## Status

All planned phases are done: data, evaluation, baselines, training, final test, experiments, laptop version and integration. The model is an optional extractor, off by default, in my [Medical Research Agent](https://github.com/Anurag-YadavIIH/medical-research-agent#optional-local-extraction-with-ollama).

## How this was built

Built by Anurag Yadav, with help from Claude Code, an AI coding assistant.

## Data, credits and licence

The abstracts and labels are not in this repository. EBM-NLP has no stated licence and PubMed abstracts are copyrighted, so the repository holds only code, results, PMID lists and hashes. See [docs/data.md](docs/data.md#rebuild) for how to download and rebuild the data.

- **Dataset:** EBM-NLP 2.0, from Benjamin Nye, Junyi Jessy Li, Roma Patel, Yinfei Yang, Iain Marshall, Ani Nenkova and Byron Wallace, [A Corpus with Multi-Level Annotations of Patients, Interventions and Outcomes to Support Language Processing for Medical Literature](https://aclanthology.org/P18-1019/), ACL 2018. Its [repository](https://github.com/bepnye/EBM-NLP) states no licence.
- **Base model:** [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) by the Qwen team, under the Apache 2.0 licence.
- **This repository:** the code is under the [MIT licence](LICENSE). The licence does not cover the EBM-NLP dataset, the PubMed abstracts or the Qwen model.

## Contact

Anurag Yadav, [GitHub](https://github.com/Anurag-YadavIIH)
