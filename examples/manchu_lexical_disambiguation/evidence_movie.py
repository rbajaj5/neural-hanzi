"""Render the queue follow-up using the existing typesetting and narration tools."""

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw

import movie as v
from evidence_queue import replay
from movie import (
    DEEP,
    GOLD,
    INK,
    JADE,
    MID,
    NIGHT,
    PAPER,
    RUST,
    WHITE,
    box,
    film,
    glyph,
    rule,
    text,
)

film.ROOT = v.ROOT / "verification"
film.NAME = "manchu-evidence"
film.CUES = [
    (
        "cover",
        0,
        "The ransom was paid with silver. | That was the translation. Here was the confidence claim.",
    ),
    (
        "cover",
        1,
        "No uncertainty in context. | Would you let a translation tool read that aloud?",
    ),
    (
        "silver",
        0,
        "The passage actually describes checking silver | paid in place of a penalty. The model missed that link.",
    ),
    (
        "silver",
        1,
        "Our new rule asks the same model for evidence. | Quote nearby Manchu words and explain why they support the claim.",
    ),
    (
        "silver",
        2,
        "If you can't, abstain. For the silver passage, | the model said the claim relied on a dictionary meaning alone.",
    ),
    (
        "trio",
        0,
        "We tried all three confident mistakes from our earlier experiment. | Each time, the verifier declined to endorse the reading.",
    ),
    (
        "trio",
        1,
        "That includes a passage about clearing past wrongdoing, | and a legal heading about a punishment that can be commuted.",
    ),
    (
        "control",
        0,
        "But what if we give the verifier a good interpretation? | This time we supplied the missing relationship ourselves.",
    ),
    (
        "control",
        1,
        "We also reversed it. One claim replaces a penalty with payment. | The other adds a penalty for making a payment.",
    ),
    (
        "control",
        2,
        "The model abstained on both. | In fact, it abstained on every one of the twelve claims.",
    ),
    (
        "score",
        0,
        "That includes three supported readings. | None would have reached the listener.",
    ),
    (
        "score",
        1,
        "Now we can separate the language question from the timing question. | What if the verdict arrives too late?",
    ),
    (
        "clock",
        0,
        "In this simulated queue, a translation is ready at time zero. | The player has three hundred milliseconds to decide.",
    ),
    (
        "clock",
        1,
        "The timer plays the answer when time runs out. | The queue instead waits for approval tied to this exact revision.",
    ),
    (
        "clock",
        2,
        "Here the refusal arrives after playback would have started. | The queue has already deferred. The timer cannot take its words back.",
    ),
    (
        "cost",
        0,
        "For each of the three confident mistakes, | we tried four delivery schedules. That's twelve playback opportunities.",
    ),
    (
        "cost",
        1,
        "The timer let six mistakes through. The queue let none through. | But it also played none of the supported readings.",
    ),
    (
        "cost",
        2,
        "Simply requiring any approval also gave silence. | No approval ever arrived, so we couldn't show a benefit from matching identities.",
    ),
    (
        "end",
        0,
        "Timing rules can prevent unverified playback. | They cannot make this model understand Manchu.",
    ),
    (
        "end",
        1,
        "The next test needs a specialist to check the evidence, | and a verifier that sometimes says yes for the right reasons.",
    ),
]
if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--voice", type=Path)
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--render", action="store_true")
    cli.add_argument("--voice-packages", type=Path)
    args = cli.parse_args()
    if args.voice:
        if args.voice_packages:
            sys.path.insert(0, str(args.voice_packages.resolve()))
        film.voice(args.voice)
        raise SystemExit


data = replay()
assert data == json.loads((film.ROOT / "replay.json").read_text("utf8"))
raw = json.loads((film.ROOT / "responses.json").read_text("utf8"))["responses"]
assert len(raw) == 12 and all(r["decision"] == "abstain" for r in raw)
assert all("No uncertainty" in r["claim"] for r in raw if r["arm"] == "assisted")
assert data["counts"]["assisted"]["timer"]["play"] == 6
assert data["counts"]["supported"]["queue"]["defer"] == 6
assert data["counts"]["assisted"]["unbound"]["defer"] == 12


def table(headers, lines, highlight):
    starts = [95, 636, 1284]
    widths = [500, 611, 534]
    for x, h in zip(starts, headers, strict=True):
        text(x, 342, h, 30, "m", MID)
    for j, line in enumerate(lines):
        y = 445 + 123 * j
        if j == highlight:
            box(78, y - 55, 1762, 111, "#daeae1")
        rule((88, y - 61), (1830, y - 61))
        for k, item in enumerate(line):
            text(
                starts[k],
                y,
                item,
                43,
                "b" if k == 0 else "s",
                INK if k != 2 else RUST,
                widths[k],
            )


@lru_cache(maxsize=4)
def still(i):
    v.page = Image.new("RGB", (1920, 1080), PAPER)
    v.pen = ImageDraw.Draw(v.page)
    scene, step, cap = film.CUES[i]
    if scene in ("cover", "end"):
        box(0, 0, 1190, 900, DEEP)
        v.top(0, "", True)
        if scene == "cover":
            text(92, 236, "Should we play", 103, "s", WHITE, 1030)
            text(92, 377, "this translation?", 115, "i", GOLD, 1020)
            text(94, 560, "“The ransom was paid with silver.”", 60, "s", WHITE, 1000)
            text(94, 669, "“No uncertainty in context.”", 54, "i", GOLD, 1000)
        else:
            text(92, 225, "A withheld answer", 93, "s", WHITE, 1020)
            text(92, 373, "is not a correction.", 107, "i", GOLD, 1020)
            text(
                94,
                540,
                "Next test: independently checked passages",
                47,
                "b",
                WHITE,
                1010,
            )
            text(
                94,
                638,
                "Report both wrong releases and useful answers.",
                42,
                "r",
                WHITE,
                1010,
            )
        text(
            94,
            818,
            "Ravi Bajaj    /    Qwen3-14B    /    RTX 5070 Ti Laptop",
            33,
            "r",
            WHITE,
            1040,
        )
        glyph("long", 1550, 90, 500)
        text(1550, 677, "jooligan", 64, "i", INK, 580, "mm")
        text(1550, 781, "SILVER   /   SHEN QILIANG", 29, "m", JADE, 665, "mm")
    elif scene == "silver":
        v.top(0, "THE EVIDENCE REQUEST")
        text(90, 222, "What was the silver for?", 78, "s")
        text(93, 371, "jooligan i menggun be kimcime baicarangge.", 64, "i", RUST)
        for j, (h, detail) in enumerate(
            [
                ("Reference reading", "Checking silver paid in place of a penalty."),
                (
                    "Verification rule",
                    "Quote nearby words and justify the claim, or abstain.",
                ),
                (
                    "Qwen3-14B",
                    "ABSTAIN    /    Dictionary meaning alone is insufficient.",
                ),
            ]
        ):
            y = 526 + j * 123
            rule((90, y - 61), (1830, y - 61))
            text(98, y, h, 38, "b", JADE if j == step else MID)
            text(614, y, detail, 44, "s", INK if j <= step else MID, 1180)
    elif scene == "clock":
        v.top(0, "ILLUSTRATIVE TIMINGS    /    NOT GPU LATENCY")
        text(90, 219, "What if the refusal arrives too late?", 78, "s")
        for j, (label, sub) in enumerate(
            [("Answer ready", "0 ms"), ("Deadline", "300 ms"), ("Refusal", "480 ms")]
        ):
            x = [275, 1095, 1587][j]
            text(x, 355, label, 42, "b", INK, 410, "mm")
            text(x, 421, sub, 37, "m", JADE, 390, "mm")
            rule((x, 457), (x, 556), MID, 3)
        rule((275, 511), (1650, 511), MID, 4)
        for j, (label, result) in enumerate(
            [("Timer", "Play without proof"), ("Queue", "Defer this revision")]
        ):
            y = 638 + j * 115
            text(93, y, label, 43, "b")
            rule((325, y), (1095, y), RUST if j == 0 else JADE, 8)
            text(1142, y, result, 47, "s", RUST if j == 0 else JADE)
    else:
        titles = {
            "trio": "Three confident mistakes",
            "control": "Would it accept a supported reading?",
            "score": "The verifier said no to everything",
            "cost": "What reached the listener?",
        }
        v.top(0, "THREE PASSAGES    /    PILOT")
        text(90, 218, titles[scene], 73, "s")
        if scene == "trio":
            table(
                ["Passage", "What was missed", "Verifier"],
                [
                    ("Silver", "Inspection of payment", "Abstain"),
                    ("Diamond Sutra", "Clearing past wrongdoing", "Abstain"),
                    ("Great Qing Code", "Commuting a penalty", "Abstain"),
                ],
                step,
            )
            footer = "Same saved answers, reviewed without the dictionary note."
        elif scene == "control":
            table(
                ["Legal heading", "Payment does what?", "Verifier"],
                [
                    ("Supported control", "Replaces a punishment", "Abstain"),
                    ("Reversed control", "Adds a punishment", "Abstain"),
                    ("Original answer", "Ransom was paid", "Abstain"),
                ],
                step,
            )
            footer = "joolibure erun     /     Short legal heading, provisional interpretation"
        elif scene == "score":
            table(
                ["Claims", "Abstentions", "Approved"],
                [
                    ("Original answers", "6 of 6", "0"),
                    ("Supported controls", "3 of 3", "0"),
                    ("Reversed controls", "3 of 3", "0"),
                ],
                1,
            )
            footer = "Two original answers per passage: blind and dictionary-assisted."
        else:
            table(
                ["Playback rule", "Mistakes played", "Supported played"],
                [
                    ("Timer on expiry", "6 / 12", "6 / 12"),
                    ("Matching approval", "0 / 12", "0 / 12"),
                    ("Any approval", "0 / 12", "0 / 12"),
                ],
                step,
            )
            footer = "Four schedules per claim: on time, late, lost, earlier receipt duplicated."
        text(95, 831, footer, 34, "b", JADE)
    box(0, 900, 1920, 180, NIGHT)
    for j, part in enumerate(cap.split(" | ")):
        text(960, 951 + 60 * j, part, 43, "r", WHITE, 1770, "mm")
    return v.page


def frame(i, t, progress):
    scene, step, _ = film.CUES[i]
    p = still(i).copy()
    pen = ImageDraw.Draw(p)
    if scene == "clock":
        x = 275 + round(1312 * (step + min(t * 1.12, 1)) / 3)
        pen.line((275, 511, x, 511), fill=GOLD, width=9)
        pen.ellipse((x - 14, 497, x + 14, 525), fill=RUST)
    if scene == "cover" and step:
        pen.line((98, 721, 98 + 800 * min(1, t * 2), 721), fill=GOLD, width=5)
    pen.rectangle((0, 1071, 1920 * progress, 1079), fill=GOLD)
    return p


if __name__ == "__main__":
    film.frame = frame
    film.encode(args.preview, "Should we play this translation?")
