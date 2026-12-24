"""Checks that need the training packages and the real tokenizer. Skipped in CI; run them with

uv run --group train pytest tests/test_training_torch.py
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("trl")
pytest.importorskip("peft")

from safetensors.torch import load_file  # noqa: E402

from pico_extract.data.splits import load_split  # noqa: E402
from pico_extract.training.examples import training_row  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import generate_hf  # noqa: E402
import train_qlora as tq  # noqa: E402

DATA = ROOT / "data/processed"
BASELINE = ROOT / "outputs/phase3/qwen_val_zero_shot.jsonl"
needs_data = pytest.mark.skipif(not (DATA / "val.jsonl").exists(), reason="dataset not built locally")


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return transformers.AutoTokenizer.from_pretrained(
            tq.MODEL, revision=tq.REVISION, local_files_only=True
        )
    except OSError:
        pytest.skip("the Qwen3 tokenizer is not in the local cache")


@pytest.fixture(scope="module")
def val():
    return [training_row(r) for r in load_split("val", DATA, ROOT / "splits")]


def tiny_model(dtype=torch.float32, vocab=200):
    torch.manual_seed(0)
    config = transformers.Qwen3Config(
        vocab_size=vocab,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        tie_word_embeddings=True,
    )
    return transformers.Qwen3ForCausalLM(config).to(dtype)


# ---- prompt and loss mask with the real tokenizer ---------------------------------------


@needs_data
def test_training_prompt_has_the_same_tokens_as_the_baseline_script(tokenizer, val):
    """generate_hf.py runs with a stand-in model that only records the tokens it is given."""
    seen = []

    class Recorder:
        device = "cpu"
        generation_config = SimpleNamespace(eos_token_id=[tokenizer.eos_token_id])

        def generate(self, input_ids, attention_mask, **kwargs):
            seen.append(input_ids[0][attention_mask[0].bool()].tolist())
            return torch.cat([input_ids, torch.tensor([[tokenizer.eos_token_id]])], dim=1)

    for row in val[:50]:
        generate_hf.generate_batch(Recorder(), tokenizer, [row], 1)
        enc = tq.encode(tokenizer, row)
        assert enc["input_ids"][: len(seen[-1])] == seen[-1]
        assert enc["labels"][: len(seen[-1])] == [tq.IGNORE] * len(seen[-1])
        assert tokenizer.decode(enc["input_ids"][len(seen[-1]) :]) == row["answer"] + tokenizer.eos_token


@needs_data
@pytest.mark.skipif(not BASELINE.exists(), reason="baseline outputs are not on this machine")
def test_prompt_length_equals_the_one_recorded_in_the_kaggle_run(tokenizer, val):
    recorded = {r["pmid"]: r["prompt_tokens"] for r in tq.read_jsonl(BASELINE)}
    lengths = {}
    for row in val:
        enc = tq.encode(tokenizer, row)
        answer = len(tokenizer(row["answer"], add_special_tokens=False)["input_ids"]) + 1
        lengths[row["pmid"]] = len(enc["input_ids"]) - answer
    assert lengths == recorded


@needs_data
def test_masked_tokens_are_exactly_the_sample_size(tokenizer, val):
    for row in val:
        enc = tq.encode(tokenizer, row)
        answer = tokenizer(row["answer"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        labels = enc["labels"][-len(answer) :]
        hidden = [t for t, lab in zip(answer, labels, strict=True) if lab == tq.IGNORE]
        assert tokenizer.decode(hidden).strip() == ("" if row["train_sample_size"] else "null")


# ---- float32 adapter --------------------------------------------------------------------


def test_adapter_is_float32_on_4bit_layers_with_float16_compute(tmp_path):
    pytest.importorskip("bitsandbytes")
    tiny_model(torch.float16).save_pretrained(tmp_path)
    config = transformers.BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = transformers.AutoModelForCausalLM.from_pretrained(
        tmp_path, dtype=torch.float16, quantization_config=config, device_map={"": "cpu"}
    )
    model = tq.add_adapter(base, tq.RECIPE)
    assert type(model.get_base_model().model.layers[0].mlp.up_proj.base_layer).__name__ == "Linear4bit"
    assert tq.check_adapter(model) > 0
    names = {n.split(".lora_")[0].rsplit(".", 1)[1] for n, p in model.named_parameters() if p.requires_grad}
    # every linear layer except the output layer
    assert names == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def test_merged_model_answers_like_the_adapter(tokenizer, tmp_path):
    tiny_model().save_pretrained(tmp_path / "base")
    tokenizer.save_pretrained(tmp_path / "base")
    model = tq.add_adapter(tiny_model(), tq.RECIPE).eval()
    for n, p in model.named_parameters():
        if "lora_B" in n:  # zero before training; make the adapter matter
            torch.nn.init.normal_(p, std=0.5)
    model.save_pretrained(tmp_path / "adapter")
    args = SimpleNamespace(
        model=str(tmp_path / "base"),
        revision="main",
        checkpoint=tmp_path / "adapter",
        out=tmp_path / "merged",
    )
    tq.merge(args)
    merged = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "merged", dtype="auto")
    assert merged.dtype == torch.float16
    ids = torch.arange(1, 30)[None]
    with torch.inference_mode():
        base, adapter, both = (m.float().eval()(ids).logits for m in (tiny_model(), model, merged))
    assert (adapter - both).abs().max() < 0.05 * (adapter - base).abs().max()


def test_check_refuses_a_half_precision_adapter():
    model = tq.add_adapter(tiny_model(), tq.RECIPE)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.half()
    with pytest.raises(SystemExit, match="float16"):
        tq.check_adapter(model)


def test_check_refuses_other_trained_weights():
    model = tq.add_adapter(tiny_model(), tq.RECIPE)
    model.get_base_model().model.norm.weight.requires_grad = True
    with pytest.raises(SystemExit, match="norm"):
        tq.check_adapter(model)


# ---- training ---------------------------------------------------------------------------


@pytest.fixture
def small_run(tokenizer):
    settings = tq.RECIPE | {"batch_size": 2, "accumulation": 2}
    rows = [
        {"input_ids": [1, 2, 3 + i, 4, 5], "labels": [tq.IGNORE, tq.IGNORE, 3 + i, tq.IGNORE, 5]}
        for i in range(24)
    ]
    return settings, rows


def train(model, tokenizer, rows, out, settings, resume=None, **steps):
    trainer = tq.make_trainer(model, tokenizer, rows, rows[:4], out, settings, **steps)
    trainer.train(resume_from_checkpoint=resume)
    return trainer


def test_the_trainer_keeps_the_mask(tokenizer, small_run, tmp_path):
    settings, rows = small_run
    model = tq.add_adapter(tiny_model(), settings)
    steps = {"max_steps": 1, "save_strategy": "no", "eval_strategy": "no"}
    trainer = tq.make_trainer(model, tokenizer, rows, rows[:4], tmp_path, settings, **steps)
    batch = next(iter(trainer.get_train_dataloader()))
    expected = {tuple(r["input_ids"]): r["labels"] for r in rows}
    for ids, labels in zip(batch["input_ids"].tolist(), batch["labels"].tolist(), strict=True):
        assert labels == expected[tuple(ids)]


def test_distance_counts_all_weights_together():
    a = {"x": torch.zeros(4), "y": torch.zeros(2, 2)}
    b = {"x": torch.tensor([3.0, 0, 0, 0]), "y": torch.tensor([[0, 4.0], [0, 0]])}
    assert tq.distance(a, b) == 5  # 3-4-5 triangle
    assert tq.distance(a, a) == 0


def test_resumed_run_equals_the_uninterrupted_one(tokenizer, small_run, tmp_path):
    settings, rows = small_run
    steps = {"max_steps": 4, "save_strategy": "steps", "save_steps": 2, "eval_strategy": "no"}

    def fresh():
        transformers.set_seed(0)
        return tq.add_adapter(tiny_model(), settings)

    whole = train(fresh(), tokenizer, rows, tmp_path / "whole", settings, **steps)
    saved = tq.complete_checkpoints(tmp_path / "whole")
    assert [p.name for p in saved] == ["checkpoint-2", "checkpoint-4"]
    assert json.loads((saved[0] / tq.DONE).read_text())["step"] == 2

    resumed = train(fresh(), tokenizer, rows, tmp_path / "resumed", settings, resume=str(saved[0]), **steps)
    assert resumed.state.global_step == 4
    a, b = tq.adapter_state(whole.model), tq.adapter_state(resumed.model)
    start = tq.adapter_state(fresh())
    assert any(not torch.equal(a[n], start[n]) for n in a)  # the run did change the weights
    assert all(torch.equal(a[n], b[n]) for n in a)  # on a CPU the two runs are identical


def test_run_stopped_early_equals_the_whole_run_up_to_that_step(tokenizer, small_run, tmp_path):
    """The schedule must be the one of the whole run, so the weights at the stop must be the same."""
    settings, rows = small_run
    steps = {"max_steps": 6, "save_strategy": "steps", "save_steps": 2, "eval_strategy": "no"}
    states = {}
    for name, stop in (("whole", None), ("early", 4)):
        transformers.set_seed(0)
        model = tq.add_adapter(tiny_model(), settings)
        trainer = tq.make_trainer(model, tokenizer, rows, rows[:4], tmp_path / name, settings, **steps)
        if stop:
            trainer.add_callback(tq.stop_after(stop))
        trainer.train()
        states[name] = trainer.state.global_step
    assert states == {"whole": 6, "early": 4}
    a, b = (
        load_file(tmp_path / name / "checkpoint-4" / "adapter_model.safetensors")
        for name in ("whole", "early")
    )
    assert a.keys() == b.keys() and all(torch.equal(a[n], b[n]) for n in a)
    assert (tmp_path / "early" / "checkpoint-4" / tq.DONE).exists()
