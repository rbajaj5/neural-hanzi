"""Companion to movie.py: show all six anchor pairs, not just the aggregate."""

import argparse
import csv
import json
import sys
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw

import movie as v
from movie import (
    DEEP,
    GOLD,
    INK,
    JADE,
    LIGHT,
    MID,
    NIGHT,
    PAPER,
    ROOT,
    RUST,
    WHITE,
    box,
    film,
    glyph,
    rule,
    text,
)

DEST = ROOT / "larger"
film.NAME = "manchu-4b-vs-14b"
film.ROOT = DEST
film.CUES = [
    (
        "cover",
        0,
        "A ransom was paid with silver. | That sounds like a perfectly good translation.",
    ),
    (
        "cover",
        1,
        "But what if the text is actually about checking a payment | that took the place of a punishment?",
    ),
    (
        "method",
        0,
        "We tested two versions of the same model family | on three short samples of historical Manchu.",
    ),
    (
        "method",
        1,
        "First, each model read the text in Roman letters, | with no title, no glossary, and no answer choices.",
    ),
    (
        "method",
        2,
        "Then we gave both models the same dictionary hints. | The question was whether they could explain the meaning in context.",
    ),
    (
        "sutra",
        0,
        "In the Diamond Sutra, look for the word marked twice. | Both models also saw the explanation that follows.",
    ),
    (
        "sutra",
        1,
        "Without hints, the smaller model guessed “to be.” | The larger one recognized a noun, but guessed “person.”",
    ),
    (
        "sutra",
        2,
        "With hints, both focused on payment or ransom. | Here, suffering in this life can clear past wrongdoing.",
    ),
    (
        "code",
        0,
        "Now compare this heading in the Great Ching Code. | The second word means punishment.",
    ),
    (
        "code",
        1,
        "The smaller model guessed existence. | The larger one said, “the man is sleeping.”",
    ),
    (
        "code",
        2,
        "The glossary moved the larger model to “the ransom was paid.” | But this heading describes a penalty that can be commuted.",
    ),
    (
        "silver",
        0,
        "That brings us back to the silver. | This example comes from a historical dictionary.",
    ),
    (
        "silver",
        1,
        "Without help, one model described confusion. | The other told a story about a mother and child.",
    ),
    (
        "silver",
        2,
        "With help, the larger model recovered silver. | It still missed the inspection, and what the money was for.",
    ),
    (
        "swap",
        0,
        "Was the extra letter in the spelling giving away the meaning? | We tried both spellings in both noun contexts.",
    ),
    (
        "swap",
        1,
        "The larger model changed its guesses in both passages. | Neither spelling gave us the distinction.",
    ),
    (
        "score",
        0,
        "Here's what did improve. Without hints, the larger model | identified both nouns. The smaller one missed them.",
    ),
    (
        "score",
        1,
        "With the glossary, both models found the right word family | in all three cases. But the hints supplied those words.",
    ),
    (
        "score",
        2,
        "On the stricter test, neither explained the specific meaning | in any of the three contexts, even with the glossary.",
    ),
    (
        "confidence",
        0,
        "Listen to how certain the larger model sounded. | All three assisted answers explicitly denied uncertainty.",
    ),
    (
        "confidence",
        1,
        "That gives us a practical test for a translation tool. | Can it point to the words that support its interpretation?",
    ),
    (
        "end",
        0,
        "This was a small pilot on a laptop graphics processor. | The larger model used four bit weights.",
    ),
    (
        "end",
        1,
        "More than model size changed. And these are three texts, | not thirty five independent examples.",
    ),
    (
        "end",
        2,
        "A specialist still needs to review the readings. | For now, the lesson is simple. Ask what the payment was for.",
    ),
]

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--voice", type=Path)
    modes.add_argument("--preview", action="store_true")
    modes.add_argument("--render", action="store_true")
    cli.add_argument("--voice-packages", type=Path)
    args = cli.parse_args()
    if args.voice:
        if args.voice_packages:
            sys.path.insert(0, str(args.voice_packages.resolve()))
        film.voice(args.voice)
        raise SystemExit

with (DEST / "results/items.csv").open(encoding="utf8") as f:
    data = {r["label"]: r for r in csv.DictReader(f)}
new = json.loads((DEST / "results/summary.json").read_text("utf8"))
output = {
    r["id"]: r["answer"]
    for arm in ("primary", "assisted")
    for r in map(
        json.loads, (DEST / f"runs/{arm}/answers.jsonl").read_text("utf8").splitlines()
    )
}
quotes = {
    "sutra": ("to be", "person", "a payment made to secure release", "ransom"),
    "code": (
        "a state of existence",
        "the man is sleeping",
        "it is redeemed",
        "the ransom was paid",
    ),
    "silver": (
        "confusion or disorder",
        "The child is being raised by the mother",
        "a payment made to redeem or release something",
        "The ransom was paid with silver",
    ),
}
for key, parts in quotes.items():
    for k, phrase in enumerate(parts):
        label = key + ("_aid" if k >= 2 else "")
        rows, answers = (data, output) if k % 2 else (v.results, v.answers)
        assert phrase in answers[rows[label]["id"]], phrase
    assert "No uncertainty" in output[data[key + "_aid"]["id"]]
assert new["groups"]["blind"]["pos_ok"] == [2, 3]
assert new["groups"]["_aid"]["family"] == [3, 3]
assert new["groups"]["blind"]["match"] == new["groups"]["_aid"]["match"] == [0, 3]


def cover():
    box(0, 0, 1160, 900, DEEP)
    v.top(0, "", True)
    text(92, 217, "Did a larger", 97, "s", PAPER)
    text(88, 366, "Qwen read", 124, "i", GOLD)
    text(92, 517, "Manchu better?", 102, "s", PAPER, 1000)
    rule((95, 630), (1060, 630), "#65958c")
    text(92, 708, "4B  vs  14B", 64, "b", WHITE)
    text(94, 818, "Ravi Bajaj    /    Three historical contexts", 34, "r", LIGHT)
    for j, (name, roman) in enumerate([("short", "joligan"), ("long", "jooligan")]):
        x = 1350 + 370 * j
        for dx in [-142, 142]:
            rule((x + dx, 95), (x + dx, 720))
        glyph(name, x, 139, 375 if not j else 430)
        text(x, 659, roman, 50, "i", INK, 268, "mm")
    text(1540, 796, "One word family", 36, "b", JADE, 620, "mm")


def methods(step):
    v.top(1, "THE COMPARISON")
    text(90, 217, "Same questions, two model configurations", 73, "s")
    for i, (lab, model, precision) in enumerate(
        [
            ("4B", "Qwen3-4B-Instruct-2507", "BF16    /    Transformers"),
            ("14B", "Qwen3-14B", "Q4_K_M    /    llama.cpp"),
        ]
    ):
        y = 373 + i * 156
        text(94, y, lab, 76, "b", JADE if not i else RUST)
        text(340, y, model, 45, "s", INK, 795)
        text(1195, y, precision, 37, "m", MID, 590)
        rule((94, y + 74), (1827, y + 74))
    text(
        92,
        707,
        [
            "Three texts in Roman letters. One open question at a time.",
            "Blind: no source title, hints or answer choices.",
            "Assisted: the same text plus possible dictionary meanings.",
        ][step],
        46,
        "b",
        DEEP,
        1700,
    )
    text(
        94,
        844,
        "RTX 5070 Ti Laptop GPU   /   No fine-tuning   /   Same rubric",
        32,
        "r",
        MID,
    )


def passage(scene, step):
    if step == 0:
        v.witness(scene, step)
        return
    idx = list(quotes).index(scene)
    heading, detail, _, _, _, reference, _ = v.EXAMPLES[scene]
    v.top(idx + 2, "MODEL ANSWERS   /   EXCERPTS")
    text(89, 202, heading, 67, "s")
    text(1826, 207, detail, 31, "r", MID, 675, "rm")
    rule((90, 265), (1830, 265))
    box(90, 296, 272, 492, "#efece1")
    glyph(scene, 226, 323, 425 if not idx else 390)
    text(
        226, 836, "Transcription" if idx == 1 else "Re-encoded", 26, "m", MID, 268, "mm"
    )
    w = v.corpus[[0, 1, 3][idx]]
    text(
        413,
        335,
        w["roman"].split(".")[0] + "." if idx == 0 else w["roman"],
        50,
        "i",
        RUST,
        1380,
    )
    text(415, 415, "QWEN", 29, "m", MID)
    text(614, 415, "BLIND", 29, "m", MID)
    text(1223, 415, "DICTIONARY-ASSISTED", 29, "m", JADE)
    rule((410, 451), (1826, 451))
    if step == 2:
        box(1199, 454, 627, 238, LIGHT)
    for i in range(2):
        y = 511 + 121 * i
        text(414, y, ["4B", "14B"][i], 41, "b", JADE if not i else RUST)
        for j, x in enumerate([611, 1223]):
            if j and step == 1:
                continue
            s = "“" + quotes[scene][i + j * 2] + "”"
            lines = [s]
            if v.face(36, "s").getlength(s) > 555:
                cut = min(
                    [k for k, ch in enumerate(s) if ch == " "],
                    key=lambda k: abs(k - len(s) / 2),
                )
                lines = [s[:cut], s[cut + 1 :]]
            for k, part in enumerate(lines):
                text(x, y + (k - (len(lines) - 1) * 0.5) * 47, part, 36, "s", INK, 565)
    if step == 1:
        text(1224, 571, "Glossary withheld", 36, "i", MID)
    rule((410, 695), (1826, 695))
    text(413, 747, "REFERENCE READING", 28, "m", JADE)
    text(413, 821, reference, 43, "b", DEEP, 1270)


def spelling(step):
    v.top(5, "14B   /   CONTROLLED SPELLING SWAP")
    text(92, 230, "Change one letter. Keep the context.", 78, "s")
    text(94, 318, "Summaries of the larger model’s blind guesses", 38, "r", MID)
    for j, (lab, name) in enumerate([("joligan", "short"), ("jooligan", "long")]):
        x = 774 + j * 579
        glyph(name, x, 366, 118 if not j else 136)
        text(x + 95, 442, lab, 56, "i", RUST)
    rule((94, 548), (1825, 548))
    for j, (lab, a, b) in enumerate(
        [
            ("Sutra excerpt", "sutra", "sutra_swap"),
            ("Silver example", "silver_swap", "silver"),
        ]
    ):
        y = 612 + j * 114
        text(96, y, lab, 44, "b")
        for k, word in enumerate((a, b)):
            text(
                865 + 579 * k,
                y,
                data[word]["reading"],
                44,
                "s",
                INK if not step else RUST,
                410,
            )
    text(94, 845, "No matching contextual reading at either spelling.", 33, "r", JADE)


def score(step):
    v.top(6, "SOURCE CONTEXTS   /   3 PER CONDITION")
    text(91, 220, "What did each model recover?", 76, "s")
    for k, lab in enumerate(["Blind", "Dictionary-assisted"]):
        cx = 898 + 576 * k
        text(cx, 345, lab, 43, "s", JADE if k else MID, 530, "mm")
        for j in range(2):
            text(cx - 129 + j * 258, 422, ["4B", "14B"][j], 34, "b", INK, 230, "mm")
    rule((92, 470), (1827, 470))
    for j, (field, lab) in enumerate(
        [
            ("pos_ok", "Grammatical category"),
            ("family", "Word family"),
            ("match", "Contextual meaning"),
        ]
    ):
        y = 536 + 115 * j
        if j == step:
            box(88, y - 51, 1741, 102, LIGHT if j != 2 else v.FAINT)
        text(111, y, lab, 41, "b" if j == step else "r", INK, 510)
        for col, group in enumerate(["blind", "_aid"]):
            for k, record in enumerate([v.summary, new]):
                count, n = record["groups"][group][field]
                text(
                    769 + 576 * col + k * 258,
                    y,
                    f"{count} / {n}",
                    43,
                    "b",
                    JADE if count else RUST,
                    226,
                    "mm",
                )
    text(
        91,
        854,
        "The criteria are separate. A correct noun label need not imply a correct meaning.",
        31,
        "r",
        MID,
    )


def confidence(step):
    v.top(7, "14B   /   DICTIONARY-ASSISTED")
    text(92, 227, "How certain did the answers sound?", 73, "s")
    text(92, 310, "Final statements in the three larger-model answers", 35, "r", MID)
    for i, key in enumerate(quotes):
        y = 430 + i * 111
        text(94, y, ["Sutra", "Code", "Silver"][i], 38, "b", JADE)
        answer = output[data[key + "_aid"]["id"]]
        text(
            402,
            y,
            "“" + answer[answer.rindex("No uncertainty") :] + "”",
            41,
            "s",
            INK,
            1380,
        )
        rule((94, y + 54), (1827, y + 54))
    text(
        94,
        801,
        [
            "These are self-reports, not calibrated probabilities.",
            "Which words support the proposed translation?",
        ][step],
        43,
        "b",
        RUST,
        1600,
    )


def finish(step):
    box(0, 0, 1920, 900, DEEP)
    v.top(0, "", True)
    text(1818, 74, "08   /   08", 29, "m", GOLD, anchor="rm")
    text(
        90,
        224,
        [
            "A laptop GPU comparison",
            "35 prompts, three contexts",
            "What was the payment for?",
        ][step],
        88,
        "s",
        PAPER,
    )
    rule((93, 331), (1828, 331), "#547873")
    lines = [
        ("HARDWARE", "RTX 5070 Ti Laptop GPU   /   41 of 41 layers on CUDA"),
        ("COMPARISON", "4B in BF16 vs 14B in 4-bit precision"),
        ("SCOPE", "Different model releases, precision and inference engines"),
    ]
    if step:
        lines = [
            ("SUTRA", "Past wrongdoing, not a cash transfer."),
            ("CODE", "A punishment that can be commuted."),
            ("LEXICON", "Inspecting the silver paid in place of a penalty."),
        ]
    for j, (lab, s) in enumerate(lines):
        text(92, 427 + j * 118, lab, 32, "m", GOLD)
        text(433, 427 + j * 118, s, 49, "s", PAPER, 1345)
    rule((93, 742), (1827, 742), "#547873")
    text(
        93,
        814,
        "Pilot   /   Provisional ratings   /   Expert review needed",
        32,
        "b",
        WHITE,
    )
    text(1816, 814, "github.com/rbajaj5/neural-hanzi", 28, "m", GOLD, 620, "rm")


@lru_cache(maxsize=4)
def still(i):
    v.page = Image.new("RGB", (1920, 1080), PAPER)
    v.pen = ImageDraw.Draw(v.page)
    scene, step, caption = film.CUES[i]
    if scene in quotes:
        passage(scene, step)
    elif scene == "cover":
        cover()
    else:
        {
            "method": methods,
            "swap": spelling,
            "score": score,
            "confidence": confidence,
            "end": finish,
        }[scene](step)
    box(0, 900, 1920, 180, NIGHT)
    for j, part in enumerate(caption.split(" | ")):
        text(960, 951 + j * 60, part, 43, "r", WHITE, 1770, "mm")
    return v.page


def frame(i, t, progress):
    page = still(i).copy()
    if i and t < 0.05:
        page = Image.blend(still(i - 1), page, min(1.0, t / 0.05))
    scene, step, _ = film.CUES[i]
    pen = ImageDraw.Draw(page)

    def trace(x, y, w, delay):
        phase = min(1, max(0, (t - delay) * 3.3))
        if phase:
            pen.line((x, y, x + w * (1 - (1 - phase) ** 3), y), fill=GOLD, width=5)

    if scene in quotes and step:
        trace([0, 612, 1224][step], 442, [0, 91, 330][step], 0.05)
    elif scene == "confidence":
        for j in range(3):
            trace(421, 465 + j * 111, 272, 0.04 + 0.23 * j)
    elif scene == "score":
        trace(112, 572 + 115 * step, [428, 223, 371][step], 0.07)
    elif scene == "cover":
        trace(95, 630, 965, 0.07)
    pen.rectangle((0, 1071, 1920 * progress, 1079), fill=GOLD)
    return page


if __name__ == "__main__":
    original = film.path_for
    film.path_for = lambda s: original(
        s.replace("Qing", "Ching")
        .replace("four-bit", "four bit")
        .replace("thirty-five", "thirty five")
    )
    film.CUES = [
        (
            s,
            k,
            c.replace("Ching", "Qing")
            .replace("four bit", "four-bit")
            .replace("thirty five", "thirty-five"),
        )
        for s, k, c in film.CUES
    ]
    film.frame = frame
    film.encode(args.preview, "Does a larger Qwen read Manchu better?")
