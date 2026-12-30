"""Render the frozen pilot, with units and pairing explicit."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path("results")
data = json.loads((folder / "summary.json").read_text("utf8"))
with (folder / "items.csv").open(encoding="utf8") as f:
    rows = {r["label"]: r for r in csv.DictReader(f)}

ink, grey, rust, teal, hair = "#12283d", "#455f72", "#ad472d", "#007569", "#dee6eb"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink, "font.size": 12})


def canvas(title, intro):
    fig, ax = plt.subplots(figsize=(11.4, 5.3), dpi=150)
    fig.subplots_adjust(left=0.27, right=0.935, top=0.74, bottom=0.18)
    fig.text(0.042, 0.895, title, fontsize=20, weight="bold")
    fig.text(0.044, 0.817, intro, fontsize=12, color=grey)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=10, colors=ink)
    ax.set_ylim(3.55, -0.55)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=hair)
    return fig, ax


def legend(fig, labels):
    for x, c, s in zip([0.043, 0.284], [rust, teal], labels):
        fig.text(x, 0.062, "●  " + s, color=c, weight="bold", fontsize=11)


def scores():
    fig, ax = canvas(
        "A glossary supplied the word family, not the distinction",
        "Matching responses out of three: one sutra excerpt, one Code heading and one dictionary example.",
    )
    ax.set_yticks(
        range(4),
        ["Word family", "Grammatical category", "Morphology", "Contextual meaning"],
    )
    ax.set_xticks(range(4))
    ax.set_xlim(-0.04, 3.18)
    for arm, col, offset in [("blind", rust, -0.14), ("_aid", teal, 0.14)]:
        for y, field in enumerate(["family", "pos_ok", "morph_ok", "match"]):
            hits, n = data["groups"][arm][field]
            ax.plot(
                [0, hits], [y + offset] * 2, color=col, lw=4, solid_capstyle="round"
            )
            ax.plot(hits, y + offset, "o", color=col, ms=9, clip_on=False)
            ax.text(
                hits + 0.065,
                y + offset,
                str(hits) + "/" + str(n),
                va="center",
                color=col,
                fontsize=11,
                weight="bold",
            )
    legend(fig, ["Blind", "Glossary supplied"])
    fig.text(
        0.95,
        0.062,
        "Strict rubric  /  provisional coding",
        ha="right",
        color=grey,
        fontsize=10,
    )
    fig.savefig(folder / "scores.png")
    plt.close(fig)


def scripts():
    fig, ax = canvas(
        "The same target took more tokens in Manchu script",
        "Each row pairs the same passage. Labels summarize the model’s guesses, not correct translations.",
    )
    labels = {
        "jooligan": "Code noun alone",
        "sutra_sentence": "Sutra sentence",
        "code": "Code heading",
        "silver_phrase": "Silver phrase",
    }
    ax.set_yticks(range(4), [labels[a] for a, _ in data["paired"]["E4"]["pairs"]])
    ax.set_xticks(range(2, 12, 2))
    ax.set_xlim(-0.4, 12)
    for y, (left, right) in enumerate(data["paired"]["E4"]["pairs"]):
        a, b = rows[left], rows[right]
        roman, script = int(a["tokens"]), int(b["tokens"])
        ax.plot([roman, script], [y, y], color=hair, lw=4)
        ax.scatter([roman, script], [y, y], c=[rust, teal], s=86, zorder=3)
        ax.text(
            roman - 0.2,
            y,
            a["reading"] + "  " + str(roman),
            ha="right",
            va="center",
            color=rust,
            weight="bold",
            fontsize=11,
        )
        ax.text(
            script + 0.2,
            y,
            str(script) + "  " + b["reading"],
            va="center",
            color=teal,
            weight="bold",
            fontsize=11,
        )
    legend(fig, ["Roman letters", "Manchu script"])
    fig.text(
        0.95,
        0.062,
        "Tokens overlapping the target span",
        ha="right",
        color=grey,
        fontsize=10,
    )
    fig.savefig(folder / "scripts.png")
    plt.close(fig)


if __name__ == "__main__":
    scores()
    scripts()
