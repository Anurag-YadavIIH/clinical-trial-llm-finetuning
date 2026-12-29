"""Draw the README figures from the result files in docs/.

uv run --no-project --with matplotlib==3.10.3 python scripts/make_figures.py

Every score in the charts is read from docs/*.json. The example figure shows the saved answer in
docs/example_answer.json, which the 4-bit laptop version gave to a made-up abstract.
"""

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = DOCS / "figures"

INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b4b4b4"
PALE_BLUE, PALE_GRAY = "#e8f1fd", "#f5f5f5"

plt.rcParams.update(
    {
        "font.family": ["Inter", "DejaVu Sans"],
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": SOFT,
        "xtick.color": SOFT,
        "ytick.color": INK,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
    }
)


def load(name):
    return json.loads((DOCS / name).read_text(encoding="utf-8"))


def score(system, metric):
    """Value and its distance to both ends of the 95% interval."""
    entry = system["metrics"][metric]
    value, (low, high) = entry["value"], entry["ci"]
    return value, value - low, high - value


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=180, metadata={"Software": None})
    plt.close(fig)


def heading(fig, title, subtitle, left):
    fig.text(left, 0.955, title, fontsize=15, fontweight="bold", va="top")
    fig.text(left, 0.875, subtitle, fontsize=10.5, color=SOFT, va="top")


def final_test():
    systems = load("final_test.json")["systems"]
    rows = [
        ("tuned_test", "Qwen3-1.7B, fine-tuned", BLUE),
        ("hosted_test_few_shot", "gpt-oss-120b, few-shot", GRAY),
        ("qwen_test_few_shot", "Qwen3-1.7B, few-shot", GRAY),
        ("qwen_test_zero_shot", "Qwen3-1.7B, zero-shot", GRAY),
        ("crowd_test", "Crowd labels (people)", "white"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True, width_ratios=[1.5, 1])
    fig.subplots_adjust(left=0.215, right=0.97, top=0.7, bottom=0.13, wspace=0.1)
    heading(
        fig,
        "Fine-tuning raised the score and cut made-up values",
        "Final test: 183 abstracts labelled by medical experts, scored once. Black lines: 95% intervals.",
        0.02,
    )
    panels = [
        ("mean_field_f1", "Mean field F1 (higher is better)", 1, "{:.3f}", 0.8),
        ("hallucinated", "Made-up values, % (lower is better)", 100, "{:.1f}%", 23),
    ]
    for ax, (metric, title, scale, form, limit) in zip(axes, panels, strict=True):
        for y, (key, _, color) in enumerate(rows):
            value, below, above = (x * scale for x in score(systems[key], metric))
            person = key == "crowd_test"
            ax.barh(y, value, height=0.56, color=color, edgecolor=SOFT if person else color, linewidth=1)
            ax.errorbar(value, y, xerr=[[below], [above]], color=INK, capsize=3, linewidth=1.2)
            weight = "bold" if key == "tuned_test" else "normal"
            ax.text(value + above + limit * 0.015, y, form.format(value), va="center", fontweight=weight)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=8)
        ax.set_xlim(0, limit)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.tick_params(length=0)
        ax.spines["bottom"].set_visible(False)
    axes[0].set_yticks(range(len(rows)), [label for _, label, _ in rows])
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    axes[0].invert_yaxis()
    save(fig, "final_test.png")


def fields():
    systems = load("final_test.json")["systems"]
    names = ["population", "outcomes", "intervention", "control"]
    fig, ax = plt.subplots(figsize=(10, 4.3))
    fig.subplots_adjust(left=0.13, right=0.97, top=0.72, bottom=0.15)
    heading(
        fig,
        "Three of the four text fields improved; control groups stay weak",
        "F1 for each field on the 183 test abstracts. Lines: 95% intervals.",
        0.02,
    )
    series = [
        ("tuned_test", "Fine-tuned", BLUE, "o", -0.16),
        ("qwen_test_few_shot", "Few-shot prompt, same model", ORANGE, "s", 0.16),
    ]
    for key, label, color, marker, shift in series:
        for y, name in enumerate(names):
            value, below, above = score(systems[key], f"{name}.f1")
            ax.errorbar(
                value,
                y + shift,
                xerr=[[below], [above]],
                fmt=marker,
                color=color,
                markersize=9,
                capsize=3,
                linewidth=2,
                label=label if y == 0 else None,
            )
            ax.text(value + above + 0.01, y + shift, f"{value:.2f}", va="center", fontsize=10.5)
    ax.set_yticks(range(len(names)), [name.capitalize() for name in names])
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 (1 is perfect)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.tick_params(length=0)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncols=2, frameon=False, handletextpad=0.4)
    save(fig, "fields.png")


def experiments():
    systems = load("experiments_val.json")["systems"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.7, bottom=0.15, wspace=0.1)
    heading(
        fig,
        "The amount of training data mattered more than the adapter size",
        "Mean field F1 on 464 validation abstracts, one training run per point. Lines: 95% intervals.",
        0.02,
    )
    panels = [
        ("Training abstracts (LoRA rank 16)", ["data25", "data50", "reference"], ["992", "1,983", "3,966"]),
        ("LoRA rank (all 3,966 abstracts)", ["rank8", "reference", "rank32"], ["8", "16", "32"]),
    ]
    for ax, (title, keys, labels) in zip(axes, panels, strict=True):
        points = [score(systems[key], "mean_field_f1") for key in keys]
        values = [p[0] for p in points]
        errors = [[p[1] for p in points], [p[2] for p in points]]
        ax.errorbar(range(3), values, yerr=errors, fmt="o-", color=BLUE, markersize=9, capsize=3, linewidth=2)
        for x, value in enumerate(values):
            ax.text(x + 0.07, value - 0.004, f"{value:.3f}", va="top", fontsize=10.5)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=8)
        ax.set_xticks(range(3), labels)
        ax.set_xlim(-0.3, 2.45)
        ax.set_ylim(0.5, 0.7)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_ylabel("Mean field F1 (axis starts at 0.50)")
    save(fig, "experiments.png")


def box(ax, x, y, width, height, title, lines, fill=PALE_GRAY, edge="#d0d0d0"):
    shape = "round,pad=0,rounding_size=0.12"
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle=shape, facecolor=fill, edgecolor=edge))
    ax.text(x + 0.18, y + height - 0.2, title, fontsize=11.5, fontweight="bold", va="top")
    ax.text(
        x + 0.18, y + height - 0.6, "\n".join(lines), fontsize=9.6, color="#444444", va="top", linespacing=1.5
    )


def arrow(ax, start, end):
    style = {"arrowstyle": "-|>", "mutation_scale": 14, "color": SOFT, "linewidth": 1.4}
    ax.add_patch(FancyArrowPatch(start, end, shrinkA=0, shrinkB=0, **style))


def canvas(height):
    fig = plt.figure(figsize=(10, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def pipeline():
    fig, ax = canvas(4.1)
    ax.text(0.2, 3.9, "How the project works", fontsize=15, fontweight="bold", va="top")
    top = [
        ("1. Data", ["EBM-NLP 2.0", "3,966 train, 464 validation", "183 test, locked by hash"]),
        ("2. Baselines", ["Qwen3-1.7B, prompt only", "gpt-oss-120b on Groq", "Same scorer for all"]),
        ("3. Fine-tuning", ["QLoRA, rank 16", "One free Kaggle T4", "4 h 47 min"]),
    ]
    bottom = [
        ("6. Real use", ["Optional extractor in my", "Medical Research Agent"]),
        ("5. Laptop version", ["4-bit GGUF in Ollama", "1.6 GB of GPU memory", "About 5 s per abstract"]),
        ("4. Final test", ["Plan written first", "Expert labels", "Scored once"]),
    ]
    width, height, step = 2.9, 1.42, 3.35
    for i, (title, lines) in enumerate(top):
        fill, edge = (PALE_BLUE, BLUE) if i == 2 else (PALE_GRAY, "#d0d0d0")
        box(ax, 0.2 + i * step, 1.98, width, height, title, lines, fill, edge)
    for i, (title, lines) in enumerate(bottom):
        fill, edge = (PALE_BLUE, BLUE) if i == 2 else (PALE_GRAY, "#d0d0d0")
        box(ax, 0.2 + i * step, 0.15, width, height, title, lines, fill, edge)
    for i in range(2):
        arrow(ax, (0.2 + i * step + width + 0.05, 2.69), (0.2 + (i + 1) * step - 0.05, 2.69))
        arrow(ax, (0.2 + (i + 1) * step - 0.05, 0.86), (0.2 + i * step + width + 0.05, 0.86))
    arrow(ax, (0.2 + 2 * step + width / 2, 1.94), (0.2 + 2 * step + width / 2, 1.61))
    save(fig, "pipeline.png")


def example():
    data = load("example_answer.json")
    answer = data["answer"]
    fig, ax = canvas(5.5)
    ax.text(0.2, 5.3, "One real answer, including a mistake", fontsize=15, fontweight="bold", va="top")
    note = "The abstract is made up. The answer is the first and only one from the 4-bit laptop version."
    ax.text(0.2, 4.93, note, fontsize=10.5, color=SOFT, va="top")
    box(ax, 0.2, 0.2, 3.95, 4.35, "Abstract", [], PALE_GRAY)
    text = textwrap.fill(data["abstract"], 47)
    ax.text(0.38, 3.98, text, fontsize=9.6, color="#444444", va="top", linespacing=1.55)
    arrow(ax, (4.2, 2.37), (4.6, 2.37))
    box(ax, 4.65, 0.2, 5.15, 4.35, "Extracted by the model", [], PALE_BLUE, BLUE)
    y = 3.98
    for name in ("population", "intervention", "control", "outcomes", "sample_size"):
        value = answer[name]
        lines = value if isinstance(value, list) else [str(value)]
        ax.text(4.83, y, name.replace("_", " ").capitalize(), fontsize=9.6, fontweight="bold", va="top")
        if not lines:
            lines = ["(empty) Missed: the abstract names usual care"]
        color = INK if value else "#b3261e"
        for line in lines:
            ax.text(6.05, y, line, fontsize=9.6, color=color, va="top")
            y -= 0.235
        y -= 0.1
    save(fig, "example.png")


if __name__ == "__main__":
    example()
    final_test()
    fields()
    experiments()
    pipeline()
