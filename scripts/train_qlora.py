"""QLoRA fine-tuning of the baseline model. Made for one free Kaggle T4; the plan is docs/training.md.

    python train_qlora.py trial --out /kaggle/working/trial
    python train_qlora.py train --out /kaggle/working/run
    python train_qlora.py train --out /kaggle/working/run --previous /kaggle/input
    python train_qlora.py train --out /kaggle/working/run --rank 8 --stop-after-epoch 2
    python train_qlora.py merge --checkpoint run/checkpoint-248 --out merged

trial  longest documents (peak memory), time per step, and a stopped and resumed run compared with an
       uninterrupted one. Writes trial.json. Trains nothing that is kept.
train  the full run. Continues from the newest complete checkpoint in --out or, with --previous, in the
       saved output of an earlier run.
merge  puts an adapter into the float16 base model, ready for generate_hf.py.

The experiments of docs/experiments.md use --rank, --train-share, --saves-per-epoch and
--stop-after-epoch. Without them the run is the one of docs/training.md.

This file imports nothing from the repository. It expects train.jsonl, val.jsonl and manifest.json next
to it (or in --data-dir).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
IGNORE = -100
SIZE_KEY = '"sample_size": '
MAX_HOURS = 8  # above this, ask before starting the full run
DONE = "complete.json"  # written last, so a checkpoint without it was cut off

RECIPE = {
    "rank": 16,
    "alpha": 32,
    "dropout": 0.05,
    "target_modules": "all-linear",  # PEFT leaves out the output layer
    "learning_rate": 2e-4,
    "warmup_share": 0.03,
    "epochs": 3,
    "saves_per_epoch": 4,
    "max_length": 2048,
    "seed": 0,
}


# ---- examples and the loss mask ---------------------------------------------------------


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]


def sample_size_chars(answer: str) -> tuple[int, int]:
    """Where the value of sample_size stands in the answer. It is the last key of the object."""
    start = answer.rfind(SIZE_KEY) + len(SIZE_KEY)
    end = len(answer) - 1
    if (
        start < len(SIZE_KEY)
        or answer[end] != "}"
        or json.loads(answer)["sample_size"] != json.loads(answer[start:end])
    ):
        raise ValueError("sample_size is not the last value of the answer")
    return start, end


def answer_labels(
    ids: list[int], offsets: list[tuple[int, int]], answer: str, train_sample_size: bool
) -> list[int]:
    """The answer's token ids, with the sample-size value set to IGNORE when it cannot be trusted."""
    if train_sample_size:
        return list(ids)
    start, end = sample_size_chars(answer)
    hidden = [s < end and e > start for s, e in offsets]
    covered = "".join(answer[s:e] for (s, e), h in zip(offsets, hidden, strict=True) if h)
    if covered.strip() != answer[start:end]:
        raise ValueError(f"a token joins the sample size with its surroundings: {covered!r}")
    return [IGNORE if h else i for i, h in zip(ids, hidden, strict=True)]


def encode(tokenizer, row: dict) -> dict[str, list[int]]:
    """Input ids and labels of one document. Only the answer and its end token are trained.

    The prompt is built exactly as in generate_hf.py, thinking off, so the model reads the same tokens in
    training and in use. Prompt and answer are tokenised apart, as they are when a model answers."""
    prompt = tokenizer.apply_chat_template(
        row["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    enc = tokenizer(row["answer"], add_special_tokens=False, return_offsets_mapping=True)
    labels = answer_labels(enc["input_ids"], enc["offset_mapping"], row["answer"], row["train_sample_size"])
    end = [tokenizer.eos_token_id]
    return {
        "input_ids": prompt_ids + enc["input_ids"] + end,
        "labels": [IGNORE] * len(prompt_ids) + labels + end,
    }


def encode_all(tokenizer, rows: list[dict], max_length: int) -> tuple[list[dict], list[str]]:
    """Encoded documents, and the PMIDs left out because they are too long. Nothing is cut."""
    encoded = [(r["pmid"], encode(tokenizer, r)) for r in rows]
    kept = [e for _, e in encoded if len(e["input_ids"]) <= max_length]
    return kept, [p for p, e in encoded if len(e["input_ids"]) > max_length]


def recipe_with(args) -> dict:
    """RECIPE with the options of an experiment. Without options it is RECIPE itself, so that the settings
    of the phase 4 run stay the same. Alpha follows the rank, which keeps alpha / rank at 2."""
    recipe = dict(RECIPE)
    if args.rank is not None:
        recipe |= {"rank": args.rank, "alpha": args.rank * RECIPE["alpha"] // RECIPE["rank"]}
    if args.saves_per_epoch is not None:
        recipe["saves_per_epoch"] = args.saves_per_epoch
    if args.train_share != 1:
        if not 0 < args.train_share < 1:
            raise SystemExit("STOP: --train-share must be above 0 and at most 1")
        recipe["train_share"] = args.train_share
    if args.stop_after_epoch is not None:
        if not 1 <= args.stop_after_epoch < RECIPE["epochs"]:
            raise SystemExit(f"STOP: --stop-after-epoch must be from 1 to {RECIPE['epochs'] - 1}")
        recipe["stop_after_epoch"] = args.stop_after_epoch
    return recipe


def take_share(rows: list[dict], share: float, seed: int) -> list[dict]:
    """A fixed random part of the documents, in their old order. A smaller part lies inside a larger one."""
    if share == 1:
        return rows

    def key(row: dict) -> str:
        return hashlib.sha256(f"{seed}:{row['pmid']}".encode()).hexdigest()

    chosen = {r["pmid"] for r in sorted(rows, key=key)[: round(share * len(rows))]}
    return [r for r in rows if r["pmid"] in chosen]


# ---- run folder: settings, complete checkpoints, continuing an earlier session -----------


def complete_checkpoints(run: Path) -> list[Path]:
    """Finished checkpoints of a run folder, oldest first."""
    found = [p.parent for p in run.glob(f"checkpoint-*/{DONE}")]
    return sorted(found, key=lambda p: int(p.name.split("-")[1]))


def check_settings(run: Path, settings: dict) -> None:
    """Never continue a run with other settings, data or package versions."""
    path = run / "settings.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != settings:
            changed = sorted(k for k in old.keys() | settings.keys() if old.get(k) != settings.get(k))
            raise SystemExit(f"STOP: {run} was made with other settings: {', '.join(changed)}")
    run.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


def restore(previous: Path, run: Path, settings: dict) -> None:
    """Copy the furthest earlier run with the same settings into `run`. A Kaggle input is read-only, and the
    new session must be able to add to the checkpoints and to the MLflow file."""
    earlier = [p.parent for p in previous.rglob("settings.json") if complete_checkpoints(p.parent)]
    if not earlier:
        raise SystemExit(f"STOP: no complete checkpoint in {previous}. Leave out --previous to start again.")
    same = [p for p in earlier if json.loads((p / "settings.json").read_text(encoding="utf-8")) == settings]
    if not same:
        raise SystemExit(f"STOP: the runs in {previous} were made with other settings.")

    def step(folder: Path) -> int:
        done = complete_checkpoints(folder)
        return int(done[-1].name.split("-")[1]) if done else 0

    best = max(same, key=step)
    if step(best) <= step(run):
        return  # this session is already further
    for checkpoint in complete_checkpoints(best):
        # contents only: a read-only input must not make the copy read-only
        shutil.copytree(checkpoint, run / checkpoint.name, copy_function=shutil.copyfile, dirs_exist_ok=True)
    for name in ("mlflow.db", "mlflow_run_id.txt"):
        if (best / name).exists():
            shutil.copyfile(best / name, run / name)
    print(f"continuing the run in {best} from step {step(run)}", flush=True)


# ---- model ------------------------------------------------------------------------------


def load_base(model: str, revision: str, four_bit: bool, dtype):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quantization = None
    if four_bit:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    return AutoModelForCausalLM.from_pretrained(
        model,
        revision=revision,
        dtype=dtype,
        quantization_config=quantization,
        device_map={"": 0} if four_bit else None,
    )


def add_adapter(base, recipe: dict):
    """The base model, frozen, with new LoRA weights in float32."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    config = LoraConfig(
        r=recipe["rank"],
        lora_alpha=recipe["alpha"],
        lora_dropout=recipe["dropout"],
        target_modules=recipe["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(base, config)


def check_adapter(model) -> int:
    """The number of trained weights. Stops unless exactly the LoRA weights are trained, all in float32:
    the fp16 gradient scaler cannot work on float16 weights, and small updates would be rounded away."""
    import torch

    trained = {n: p for n, p in model.named_parameters() if p.requires_grad}
    other = [n for n in trained if "lora_" not in n]
    wrong = sorted({str(p.dtype) for p in trained.values() if p.dtype != torch.float32})
    if not trained or other or wrong:
        raise SystemExit(
            f"STOP: expected only float32 LoRA weights to train; found {len(trained)} trained tensors, "
            f"other dtypes {wrong}, not LoRA {other[:3]}"
        )
    return sum(p.numel() for p in trained.values())


# ---- training ---------------------------------------------------------------------------


def make_callbacks(settings: dict, mlflow_on: bool) -> list:
    from transformers import TrainerCallback

    class Checks(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, **kwargs):
            # here and not earlier: a resumed run has loaded its checkpoint by now
            print(f"{check_adapter(model):,} trained weights, all float32", flush=True)

        def on_save(self, args, state, control, model=None, **kwargs):
            check_adapter(model)
            folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            done = {"step": state.global_step, "epoch": state.epoch, "settings": settings}
            (folder / DONE).write_text(json.dumps(done, indent=2) + "\n", encoding="utf-8")

        def on_log(self, args, state, control, logs=None, **kwargs):
            if mlflow_on:
                import mlflow

                values = {k: float(v) for k, v in (logs or {}).items() if isinstance(v, (int, float))}
                mlflow.log_metrics(values, step=state.global_step)

    class StepTimes(TrainerCallback):
        """Seconds of each optimiser step, measured after the GPU has finished it."""

        def __init__(self):
            self.seconds: list[float] = []

        def on_step_begin(self, args, state, control, **kwargs):
            wait_for_gpu()
            self.start = time.perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            wait_for_gpu()
            self.seconds.append(time.perf_counter() - self.start)

    return [Checks(), StepTimes()]


def stop_after(step: int):
    """Ends the run at `step`. The learning rate still follows the schedule of the whole run."""
    from transformers import TrainerCallback

    class StopAfter(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step >= step:
                control.should_training_stop = True

    return StopAfter()


def wait_for_gpu() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def make_trainer(
    model,
    tokenizer,
    train: list[dict],
    val: list[dict],
    out: Path,
    settings: dict,
    *,
    mlflow_on=False,
    **steps,
):
    """An SFTTrainer on ready-made tokens and labels. `steps` sets the length of the run and its saves."""
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    config = SFTConfig(
        output_dir=str(out),
        per_device_train_batch_size=settings["batch_size"],
        per_device_eval_batch_size=settings["batch_size"],
        gradient_accumulation_steps=settings["accumulation"],
        learning_rate=settings["learning_rate"],
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        fp16=torch.cuda.is_available(),
        bf16=False,  # TRL turns it on by default, and a T4 has no native bfloat16
        use_cpu=not torch.cuda.is_available(),
        gradient_checkpointing=True,
        max_length=settings["max_length"],
        dataset_kwargs={"skip_prepare_dataset": True},  # the tokens and labels are final
        prediction_loss_only=True,
        logging_steps=5,
        report_to="none",
        seed=settings["seed"],
        data_seed=settings["seed"],
        disable_tqdm=True,
        **steps,
    )
    return SFTTrainer(
        model=model,
        args=config,
        train_dataset=Dataset.from_list(train),
        eval_dataset=Dataset.from_list(val),
        processing_class=tokenizer,
        callbacks=make_callbacks(settings, mlflow_on),
    )


def step_times(trainer) -> list[float]:
    return next(c.seconds for c in trainer.callback_handler.callbacks if type(c).__name__ == "StepTimes")


def steps_per_epoch(documents: int, batch_size: int, accumulation: int) -> int:
    return math.ceil(math.ceil(documents / batch_size) / accumulation)


def run_length(documents: int, settings: dict) -> dict:
    """Steps of the full run. A save must fall exactly on each epoch end, where the candidates are."""
    per_epoch = steps_per_epoch(documents, settings["batch_size"], settings["accumulation"])
    if per_epoch % settings["saves_per_epoch"]:
        raise SystemExit(f"STOP: {per_epoch} steps per epoch cannot be split into equal save intervals")
    total = per_epoch * settings["epochs"]
    return {"per_epoch": per_epoch, "total": total, "save_every": per_epoch // settings["saves_per_epoch"]}


def new_model(args, settings: dict):
    import torch
    from transformers import set_seed

    set_seed(settings["seed"])  # the first LoRA weights are random
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = add_adapter(load_base(args.model, args.revision, settings["four_bit"], dtype), settings)
    check_adapter(model)
    return model


def free_memory() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def start_mlflow(run: Path, settings: dict, facts: dict) -> None:
    """One MLflow run per training run, also over several sessions. Numbers and hashes only."""
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{(run / 'mlflow.db').resolve().as_posix()}")
    mlflow.set_experiment("pico-extract-qlora")
    id_file = run / "mlflow_run_id.txt"
    if id_file.exists():
        mlflow.start_run(run_id=id_file.read_text(encoding="utf-8").strip())
    else:
        active = mlflow.start_run(run_name=run.name)
        id_file.write_text(active.info.run_id + "\n", encoding="utf-8")
        mlflow.log_params(settings)
    mlflow.set_tags(facts)  # tags may change between sessions, for example the GPU


def full_run(args, tokenizer, train, val, settings: dict, facts: dict) -> None:
    import mlflow
    import torch

    length = run_length(len(train), settings)
    epochs = settings.get("stop_after_epoch", settings["epochs"])
    last = length["per_epoch"] * epochs
    if last < length["total"]:
        length["stop"] = last
    if args.previous:
        restore(args.previous, args.out, settings)
    check_settings(args.out, settings)
    (args.out / "length.json").write_text(json.dumps(length) + "\n", encoding="utf-8")
    done = complete_checkpoints(args.out)
    print(f"{length}, continuing from {done[-1].name if done else 'the start'}", flush=True)

    start_mlflow(args.out, settings, facts)
    trainer = make_trainer(
        new_model(args, settings),
        tokenizer,
        train,
        val,
        args.out,
        settings,
        mlflow_on=True,
        max_steps=length["total"],
        warmup_steps=round(settings["warmup_share"] * length["total"]),
        save_strategy="steps",
        save_steps=length["save_every"],
        eval_strategy="steps",
        eval_steps=length["save_every"],
    )
    if last < length["total"]:
        trainer.add_callback(stop_after(last))
    if not done or int(done[-1].name.split("-")[1]) < last:
        trainer.train(resume_from_checkpoint=str(done[-1]) if done else None)
    if torch.cuda.is_available():
        mlflow.log_metric("peak_memory_gib", torch.cuda.max_memory_allocated() / 2**30)
    mlflow.end_run()
    ends = [length["per_epoch"] * (i + 1) for i in range(epochs)]
    print("finished; candidates:", ", ".join(f"checkpoint-{s}" for s in ends), flush=True)


# ---- trial ------------------------------------------------------------------------------


def adapter_state(model) -> dict:
    return {n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def distance(a: dict, b: dict) -> float:
    """Euclidean distance between two sets of weights, over all of them together."""
    return math.sqrt(sum(float((a[n].double() - b[n].double()).square().sum()) for n in a))


def resume_trial(args, tokenizer, train, val, settings: dict) -> dict:
    """Six steps in one go, against three steps, a fresh start from the saved checkpoint, and three more."""
    folders = {name: args.out / f"resume_{name}" for name in ("whole", "stopped")}
    for f in folders.values():
        shutil.rmtree(f, ignore_errors=True)
    steps = {
        "max_steps": 6,
        "warmup_steps": 1,
        "save_strategy": "steps",
        "save_steps": 3,
        "eval_strategy": "no",
    }
    states, checkpoint = {}, None
    for name, folder in folders.items():
        model = new_model(args, settings)
        if name == "whole":
            before = adapter_state(model)
        trainer = make_trainer(model, tokenizer, train, val, folder, settings, **steps)
        trainer.train(resume_from_checkpoint=checkpoint)
        states[name] = adapter_state(model)
        if name == "whole":
            # only the unfinished half is handed over, as after a stopped session
            source = complete_checkpoints(folder)[0]
            checkpoint = str(shutil.copytree(source, folders["stopped"] / source.name))
        steps_done = trainer.state.global_step
        del trainer, model
        free_memory()
    whole, stopped = states["whole"], states["stopped"]
    moved, differ = distance(whole, before), distance(whole, stopped)
    return {
        "steps": steps_done,
        "weight_change_by_training": moved,
        "difference_after_resuming": differ,
        # A GPU does not add numbers in a fixed order, so equal means far smaller than the training itself.
        # All weights count together: the largest single difference is noise even between identical runs.
        "same": moved > 0 and differ <= 0.05 * moved,
    }


def trial(args, tokenizer, train, val, settings: dict, facts: dict) -> None:
    import torch

    cuda = torch.cuda.is_available()
    args.out.mkdir(parents=True, exist_ok=True)
    per_step = settings["batch_size"] * settings["accumulation"]
    report: dict = {"settings": settings, "facts": facts}
    quiet = {"save_strategy": "no", "eval_strategy": "no", "warmup_steps": 1}

    # 1. The longest documents: if these fit, everything fits.
    longest = sorted(train, key=lambda e: -len(e["input_ids"]))[:per_step]
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    model = new_model(args, settings)
    trainer = make_trainer(
        model, tokenizer, longest, val, args.out / "longest", settings, max_steps=3, **quiet
    )
    try:
        trainer.train()
    except torch.cuda.OutOfMemoryError as e:
        raise SystemExit("STOP: out of memory on the longest documents. Use --batch-size 4 --accum 4.") from e
    report["longest_documents"] = {
        "tokens": [len(e["input_ids"]) for e in longest],
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2) if cuda else None,
        "gpu_total_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2) if cuda else None,
    }
    del trainer, model
    free_memory()

    # 2. Time on documents in their usual order. The first two steps include start-up work.
    model = new_model(args, settings)
    n = args.timing_steps
    trainer = make_trainer(
        model, tokenizer, train, val, args.out / "timing", settings, max_steps=n + 2, **quiet
    )
    trainer.train()
    seconds = step_times(trainer)[2:]
    start = time.perf_counter()
    trainer.evaluate()
    wait_for_gpu()
    evaluation = time.perf_counter() - start
    length = run_length(len(train), settings)
    per = sum(seconds) / len(seconds)
    evaluations = settings["epochs"] * settings["saves_per_epoch"]
    hours = (per * length["total"] + evaluation * evaluations) / 3600
    report["time"] = {
        "steps_measured": len(seconds),
        "seconds_per_step": round(per, 3),
        "slowest_step": round(max(seconds), 3),
        "seconds_per_evaluation": round(evaluation, 1),
        "steps_of_full_run": length["total"],
        "estimated_hours": round(hours, 2),
        "above_limit": hours > MAX_HOURS,
    }
    del trainer, model
    free_memory()

    # 3. Stop and resume.
    report["resume"] = resume_trial(args, tokenizer, train, val, settings)
    (args.out / "trial.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("longest_documents", "time", "resume")}, indent=2))
    if hours > MAX_HOURS:
        print(f"STOP: the full run would take more than {MAX_HOURS} hours. Decide on uploads first.")
    if not report["resume"]["same"]:
        raise SystemExit("STOP: the resumed run differs from the uninterrupted one.")


# ---- merge ------------------------------------------------------------------------------


def merge(args) -> None:
    """Base model in float16 plus adapter, as one model of the same precision as the baselines."""
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    base = load_base(args.model, args.revision, False, torch.float16)
    merged = PeftModel.from_pretrained(base, args.checkpoint).merge_and_unload(safe_merge=True)
    merged.to(torch.float16).save_pretrained(args.out)
    AutoTokenizer.from_pretrained(args.model, revision=args.revision).save_pretrained(args.out)
    print(f"merged {args.checkpoint} into {args.out}")


# ---- command line -----------------------------------------------------------------------


def verified_manifest(data_dir: Path) -> dict:
    """The manifest, after checking that the data files are the ones it describes."""
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    for name in ("train.jsonl", "val.jsonl"):
        if hashlib.sha256((data_dir / name).read_bytes()).hexdigest() != manifest["sha256"][name]:
            raise SystemExit(f"STOP: {name} does not match manifest.json; build the upload folder again.")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("trial", "train", "merge"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--previous", type=Path, help="saved output of an earlier session to continue")
    ap.add_argument("--checkpoint", type=Path, help="for merge")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2, help="batch size x accum stays 16")
    ap.add_argument("--rank", type=int, help="LoRA rank; alpha becomes twice the rank")
    ap.add_argument("--train-share", type=float, default=1, help="part of the training documents to use")
    ap.add_argument("--saves-per-epoch", type=int)
    ap.add_argument("--stop-after-epoch", type=int, help="end early, with the schedule of the whole run")
    ap.add_argument("--timing-steps", type=int, default=20)
    ap.add_argument("--no-4bit", action="store_true", help="only for tests on a CPU")
    args = ap.parse_args()
    recipe = recipe_with(args)

    # Kaggle can show two GPUs, and one process may use only one. Must be set before torch starts.
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    if args.command == "merge":
        merge(args)
        return

    import bitsandbytes
    import peft
    import torch
    import transformers
    import trl
    from transformers import AutoTokenizer

    manifest = verified_manifest(args.data_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    rows = {name: read_jsonl(args.data_dir / f"{name}.jsonl") for name in ("train", "val")}
    rows["train"] = take_share(rows["train"], args.train_share, recipe["seed"])
    data = {name: encode_all(tokenizer, r, recipe["max_length"]) for name, r in rows.items()}
    for name, (kept, too_long) in data.items():
        print(f"{name}: {len(kept)} documents, left out as too long: {too_long or 'none'}", flush=True)
    train, val = data["train"][0], data["val"][0]
    settings = recipe | {
        "model": args.model,
        "revision": args.revision,
        "batch_size": args.batch_size,
        "accumulation": args.accum,
        "four_bit": not args.no_4bit,
        "prompt_hash": manifest["prompt_hash"],
        "train_sha256": manifest["sha256"]["train.jsonl"],
        "val_sha256": manifest["sha256"]["val.jsonl"],
        "train_documents": len(train),
        "val_documents": len(val),
        "transformers": transformers.__version__,
        "trl": trl.__version__,
        "peft": peft.__version__,
        "bitsandbytes": bitsandbytes.__version__,
    }
    facts = {
        "git_commit": manifest["git_commit"],
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)",
        "torch": torch.__version__,
        "sample_size_kinds": json.dumps(manifest["sample_size_kinds"]["train"]),
        "left_out_as_too_long": len(data["train"][1]),
    }
    print(json.dumps(facts, indent=2), flush=True)
    (full_run if args.command == "train" else trial)(args, tokenizer, train, val, settings, facts)


if __name__ == "__main__":
    main()
