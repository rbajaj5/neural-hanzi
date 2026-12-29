"""Narrated, frame-locked replay of the sentence experiment."""

import argparse
import csv
import json
import math
import os
import subprocess
import time
import wave
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "build"
FPS = 24
SR = 24000
VOICE = "af_heart"
NAME = "tea-or-water"
CUES = [
    (
        "open",
        0,
        "I asked for water. Then I changed my mind and asked for tea. | Which drink would you serve if my messages came in backwards?",
    ),
    (
        "open",
        1,
        "A robot can read both sentences correctly and still get the order wrong. | Let's watch it happen at a simulated drinks counter.",
    ),
    (
        "forms",
        0,
        "First, compare two ways of writing the same Vietnamese request. | On the left, give me water. On the right, do not give me water.",
    ),
    (
        "forms",
        1,
        "In Uyghur, read from right to left. The verb changes at the end. | In the Cyrillic Mongolian example, a separate word marks the prohibition.",
    ),
    (
        "forms",
        2,
        "Here are traditional Mongolian and Manchu, read down the page. | The columns share a layout, but these are different languages.",
    ),
    (
        "forms",
        3,
        "Our last three examples are Mandarin, Japanese and Korean. | In every row, the word for water appears on both sides.",
    ),
    (
        "forms",
        4,
        "These are constructed sentences. Our program recognizes a fixed list, | not arbitrary speech. Changing the script should not change the decision.",
    ),
    (
        "trace",
        4,
        "Now follow one order from the experiment. Version one asks for water. | Four ticks later, the customer says, don't give me water. Give me tea.",
    ),
    (
        "trace",
        5,
        "The correction travels quickly. At tick five, | the dispenser already has the request for tea.",
    ),
    (
        "trace",
        7,
        "At tick seven, the older message finally arrives. | The latest arrival now says water. The highest version still says tea.",
    ),
    (
        "trace",
        8,
        "Service opens. The first policy pours water. | The second picks the highest version it has seen, and pours tea.",
    ),
    (
        "trace",
        11,
        "A third policy waits for the order register to confirm the final version. | That confirmation comes at tick eleven. Now it serves tea.",
    ),
    (
        "trace",
        20,
        "The fourth policy waits until the deadline. It also serves tea. | But waiting longer cannot recover a message that never arrives.",
    ),
    (
        "score",
        0,
        "We replayed four thousand ninety six orders per condition on the GPU. | A quarter were cancelled. That left three thousand seventy two drinks to serve.",
    ),
    (
        "score",
        1,
        "With delays and missing updates, arrival order got five hundred ninety four drinks wrong. | Keeping the highest version helped only a little.",
    ),
    (
        "score",
        2,
        "Waiting until the deadline served the most correct drinks. | It also served a hundred wrong drinks, and acted on sixty eight cancellations.",
    ),
    (
        "score",
        3,
        "Requiring confirmation prevented both errors here. | The cost was a hundred seventy seven live requests left unserved.",
    ),
    (
        "outage",
        0,
        "Now keep the very same requests, but drop about a quarter | of the final version confirmations. What happens to service?",
    ),
    (
        "outage",
        1,
        "The confirmation policy now leaves eight hundred ninety five drinks unserved. | Even simple arrival order serves more correct drinks in this condition.",
    ),
    (
        "counter",
        0,
        "One last test. What if a message loses the word that means don't, | but keeps the right version number?",
    ),
    (
        "counter",
        1,
        "All four policies serve the water. Even a perfect queue record | cannot fix an instruction that was changed before the check.",
    ),
    (
        "end",
        0,
        "So ask two questions before acting. What does the sentence mean? | And is it still the customer's order? We tested the second with a small, fixed language.",
    ),
]


def path_for(words):
    return CACHE / (sha256((VOICE + words).encode()).hexdigest()[:18] + ".npy")


def voice(assets):
    os.environ["ONNX_PROVIDER"] = "CPUExecutionProvider"
    from kokoro_onnx import Kokoro

    engine = Kokoro(str(assets / "kokoro-v1.0.onnx"), str(assets / "voices-v1.0.bin"))
    for i, (_, _, words) in enumerate(CUES):
        path = path_for(words)
        if not path.exists():
            samples, sr = engine.create(
                words.replace(" | ", " "), voice=VOICE, speed=1.0, lang="en-us"
            )
            assert sr == SR and np.isfinite(samples).all() and len(samples) > SR
            np.save(path, samples)
            print(i, round(len(samples) / SR, 2), flush=True)


def stamp(frame):
    secs, ms = divmod(round(1000 * frame / FPS), 1000)
    return f"00:{secs // 60:02}:{secs % 60:02},{ms:03}"


def track():
    spans = []
    tick = 0
    with wave.open(str(CACHE / "voice.wav"), "wb") as out:
        out.setparams((1, 2, SR, 0, "NONE", "none"))
        for i, (_, _, words) in enumerate(CUES):
            pcm = np.load(path_for(words))
            duration = math.ceil(len(pcm) / 1000) + (35 if i == len(CUES) - 1 else 12)
            samples = np.pad(
                pcm * 0.83 / np.abs(pcm).max(),
                (5000, 1000 * duration - len(pcm) - 5000),
            )
            out.writeframes((samples * 32767).astype("<i2").tobytes())
            spans.append((tick, tick + duration))
            tick += duration
    return spans


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    cli = argparse.ArgumentParser()
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--voice", type=Path)
    modes.add_argument("--preview", action="store_true")
    modes.add_argument("--render", action="store_true")
    args = cli.parse_args()
    if args.voice:
        voice(args.voice)
        raise SystemExit

forms = json.loads((ROOT / "sentences.json").read_text(encoding="utf8"))
run = json.loads((ROOT / "run.json").read_text())
wit = run["witness"]
with (ROOT / "summary.csv").open() as src:
    stats = {
        (d["channel"], d["policy"]): d
        for d in csv.DictReader(src)
        if d["scene"] == "all"
    }
keys = ("arrival", "version", "confirmed", "deadline")
names = ("Last arrival", "Highest version", "Confirmation", "Deadline")
W, H = 1920, 1080
BG = "#f6f6ef"
INK = "#102f2e"
GREEN = "#006d5d"
MINT = "#94ebbd"
SKY = "#9cdafa"
BLUE = "#1265a0"
WATER = "#3189c9"
GOLD = "#f2ba58"
TEA = "#b15a18"
RED = "#b03337"
CORAL = "#ff9281"
FADE = "#4c6967"
LINE = "#ccdad3"
PALE = "#e0f0e6"
WHITE = "#ffffff"


@lru_cache(None)
def font(n, k):
    name = {
        "b": "segoeuib",
        "h": "seguibl",
        "r": "segoeui",
        "c": "consolab",
        "s": "georgiab",
    }[k]
    return ImageFont.truetype(
        str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / (name + ".ttf")), n
    )


def txt(x, y, s, n=34, c=INK, k="b", anchor="lm", width=1800):
    while font(n, k).getlength(s) > width:
        n -= 1
    assert n >= 21, s
    f = font(n, k)
    box = p.textbbox((x, y), s, font=f, anchor=anchor)
    assert box[0] >= 0 and box[2] < W and box[1] >= 0 and box[3] < H, (s, box)
    p.text((x, y), s, fill=c, font=f, anchor=anchor)


def rect(x, y, w, h, c, r=0):
    p.rounded_rectangle((x, y, x + w, y + h), radius=r, fill=c)


def line(*points, c=LINE, w=3):
    p.line(points, fill=c, width=w, joint="curve")


def dot(x, y, r, c):
    p.ellipse((x - r, y - r, x + r, y + r), fill=c)


@lru_cache(None)
def crop(i, kind):
    img = Image.open(CACHE / f"{i}-{kind}.png").convert("RGBA")
    return img.crop(img.getbbox())


@lru_cache(None)
def glyph(i, kind, w, h):
    img = crop(i, kind)
    k = min(w / img.width, h / img.height)
    return img.resize(
        (round(img.width * k), round(img.height * k)), Image.Resampling.LANCZOS
    )


def show(i, kind, x, y, w, h):
    pic = glyph(i, kind, w, h)
    page.paste(pic, (round(x - pic.width / 2), round(y - pic.height / 2)), pic)


def title(tag, headline, info):
    txt(76, 54, "NEURAL HANZI     /     " + tag.upper(), 27, GREEN, "c")
    txt(1840, 54, info, 27, FADE, "c", "rm")
    line(76, 95, 1844, 95)
    txt(73, 161, headline, 62, INK, "s", width=1780)


def glass(x, y, size, kind, level=1, dark=True):
    # Cup lip and base remain fixed while the liquid rises.
    def polygon(coords, c):
        p.polygon([(x + size * u, y + size * v) for u, v in coords], fill=c)

    outline = WHITE if dark else INK
    polygon([(-47, -48), (47, -48), (34, 52), (-34, 52)], outline)
    polygon(
        [(-41, -41), (41, -41), (29, 45), (-29, 45)],
        "#ddecf0" if kind == 1 else "#f6e8d5",
    )
    if level > 0:
        h = 44 - 70 * level
        width = 28 + 9 * level
        polygon(
            [(-width, h), (width, h), (28, 44), (-28, 44)], WATER if kind == 1 else TEA
        )
        line(
            x - 17 * size,
            y + (h + 10) * size,
            x - 14 * size,
            y + (h + 23) * size,
            c=WHITE,
            w=max(2, int(size * 4)),
        )
        dot(x + 15 * size, y + 31 * size, 3 * size, SKY if kind == 1 else GOLD)


def hero(t, end=False):
    rect(0, 0, W, 900, INK)
    txt(88, 80, "NEURAL HANZI    /    QUEUE LAB     02", 30, MINT, "c")
    txt(
        90,
        268,
        "Tea or water?" if not end else "Two checks.",
        104,
        WHITE,
        "s",
        width=905,
    )
    txt(92, 414, "The last message" if not end else "Read the request.", 58, SKY, "b")
    txt(
        92,
        497,
        "isn’t always the latest." if not end else "Verify the order.",
        58,
        WHITE,
        "b",
    )
    rect(94, 577, 478, 80, PALE, 9)
    show(6, "request", 202, 617, 180, 40)
    line(316, 590, 316, 644, c=GREEN, w=2)
    show(6, "tea", 446, 617, 180, 40)
    txt(94, 715, "7 languages    /    9 written forms", 37, WHITE)
    txt(94, 775, "RAVI BAJAJ     ·     SYNTHETIC CUDA REPLAY", 27, MINT, "c")
    # Two delivery gates, with visible command revision numbers.
    for j in range(2):
        x = 1220 + 394 * j
        accent = [SKY, GOLD][j]
        txt(x, 146, ["V1   WATER", "V2   TEA"][j], 34, accent, "c", "mm")
        rect(x - 150, 232, 300, 54, accent, 9)
        rect(x - 39, 285, 78, 51, accent, 9)
        if not end:
            progress = min(1, max(0, (t - 0.32 * j) * 1.8))
        else:
            progress = 1 if j else 0
        if 0 < progress < 1:
            line(x, 325, x, 558, c=accent, w=10)
            dot(x, 397 + 90 * ((t * 10) % 1), 9, accent)
        glass(x, 603, 3.06, j + 1, progress)
        txt(x, 825, ["Original", "Correction"][j], 32, accent, "b", "mm")
    line(1018, 780, 1820, 780, c="#779992", w=6)


def languages(step, t):
    title(
        "Sentence pairs",
        "A small change reverses the request" if step < 4 else "The same test with tea",
        "CONTROLLED TEXT    /    " + str(step + 1) + " OF 5",
    )
    if step == 4:
        for j in range(9):
            x = 75 + (j % 3) * 595
            y = 236 + (j // 3) * 212
            rect(x, y, 574, 196, WHITE, 8)
            txt(
                x + 18,
                y + 28,
                forms[j]["name"] + "   /   " + forms[j]["script"],
                25,
                GREEN,
                "b",
                width=525,
            )
            for z, typ in enumerate(("tea", "no-tea")):
                show(
                    j, typ, x + 145 + 280 * z, y + 115, 245, 108 if j in (4, 5) else 44
                )
            line(x + 282, y + 65, x + 282, y + 165, w=2)
        txt(
            955,
            877,
            "Left: Give me tea.     /     Right: Do not give me tea.",
            26,
            FADE,
            "b",
            "mm",
        )
        return
    ids = [[0, 1], [2, 3], [4, 5], [6, 7, 8]][step]
    vertical = step == 2
    if vertical:
        for r, i in enumerate(ids):
            x = 79 + r * 898
            rect(x, 242, 865, 622, WHITE, 8)
            txt(
                x + 432,
                293,
                forms[i]["name"] + "   /   " + forms[i]["script"],
                34,
                GREEN,
                "b",
                "mm",
            )
            for z, typ in enumerate(("request", "negation")):
                cx = x + 216 + 432 * z
                txt(
                    cx,
                    373,
                    ["Give me water.", "Do not give me water."][z],
                    29,
                    [BLUE, RED][z],
                    "b",
                    "mm",
                )
                show(i, typ, cx, 613, 113, 361)
                rect(
                    cx - 135,
                    829,
                    270,
                    6,
                    [BLUE, RED][z] if (t < 0.47) == (z == 0) else LINE,
                )
        return
    txt(724, 289, "Give me water.", 36, BLUE, "b", "mm")
    txt(1472, 289, "Do not give me water.", 36, RED, "b", "mm")
    for r, i in enumerate(ids):
        h = 512 // len(ids)
        y = 337 + r * h
        cy = y + h // 2
        line(76, y, 1844, y, w=2)
        txt(76, cy - 19, forms[i]["name"], 34, INK)
        txt(76, cy + 28, forms[i]["script"], 25, FADE, "r", width=303)
        for j, typ in enumerate(("request", "negation")):
            x = [724, 1472][j]
            if (t < 0.48) == (j == 0):
                rect(x - 354, y + 10, 708, h - 20, ["#e1eff6", "#f9e9e4"][j], 7)
            show(i, typ, x, cy, 655, 61)
    line(76, 848, 1844, 848, w=2)


def timeline(q):
    title(
        "Order 1177",
        "One customer, two versions",
        "MATCHED REPLAY    /    TICK " + str(int(q)),
    )

    def x(t):
        return 415 + t * 49

    for i, (v, word, color, issue, arrive) in enumerate(
        [
            ("V1", "Water", BLUE, 0, wit["arrival1"]),
            ("V2", "Tea instead", TEA, 4, wit["arrival2"]),
            ("OK", "V2 is final", GREEN, 4, wit["seal"]),
        ]
    ):
        y = 276 + 75 * i
        txt(79, y, v, 29, color, "c")
        txt(140, y, word, 30, INK)
        line(x(0), y, x(12), y, w=2)
        if q >= issue:
            dot(x(issue), y, 7, color)
            line(x(issue), y, x(min(q, arrive)), y, c=color, w=7)
            dot(x(min(q, arrive)), y, 12, color)
        if q >= arrive:
            txt(x(12) + 35, y, "Received at " + str(arrive), 25, color, "b")
    for tick in (0, 4, 5, 7, 8, 11, 20):
        txt(x(tick), 485, str(tick), 25, FADE, "c", "mm")
    line(x(8), 235, x(8), 442, c=INK, w=2)
    txt(x(8), 220, "Service opens", 22, INK, "b", "mm")
    line(x(q), 454, x(q), 467, c=GREEN, w=6)
    dot(x(q), 455, 7, GREEN)
    rect(1450, 241, 389, 199, WHITE, 6)
    txt(
        1644,
        274,
        "VIETNAMESE    /    V1" if q < 4 else "VIETNAMESE    /    V2",
        23,
        FADE,
        "c",
        "mm",
    )
    if q < 4:
        show(0, "request", 1644, 357, 324, 45)
    else:
        show(0, "negation", 1644, 331, 335, 42)
        show(0, "tea", 1644, 393, 319, 42)
    for i, key in enumerate(keys):
        x0 = 74 + i * 448
        y = 548
        done = q >= wit[key + "_tick"]
        kind = wit[key]
        good = kind == wit["expected"]
        bg = (PALE if good else "#f9e3da") if done else WHITE
        rect(x0, y, 426, 307, bg, 8)
        txt(x0 + 213, y + 42, names[i], 32, INK, "b", "mm")
        if done:
            glass(x0 + 213, y + 150, 1.06, kind, 1, False)
            answer = ("Tea" if good else "Water") + " at " + str(wit[key + "_tick"])
            c = GREEN if good else RED
        else:
            for j in range(3):
                dot(
                    x0 + 172 + j * 41,
                    y + 150,
                    10,
                    GREEN if int(q * 3) % 3 == j else LINE,
                )
            c = FADE
            answer = "Waiting"
            if q >= 5 and i < 2:
                answer = "V1 in front" if i == 0 and q >= 7 else "V2 in front"
        txt(x0 + 213, y + 253, answer, 31, c, "b", "mm")


def results(step):
    title(
        "Delayed delivery",
        "Waiting changes both errors and service",
        "4,096 ORDERS    /    SAME SCHEDULES",
    )
    txt(
        76,
        245,
        "3,072 active requests and 1,024 cancellations. Timely messages: all four policies chose correctly.",
        31,
        FADE,
        "r",
    )
    for x, s in zip(
        (420, 697, 963, 1230, 1530, 1820),
        ("Policy", "Correct", "Wrong drink", "Unserved", "After cancel", "Wait*"),
    ):
        txt(x, 333, s, 31, FADE, "b", "rm")
    for j, key in enumerate(keys):
        d = stats["jitter", key]
        y = 418 + 91 * j
        if j in ((), (0, 1), (3,), (2,))[step]:
            rect(74, y - 40, 1770, 80, PALE, 7)
        line(76, y + 45, 1844, y + 45, c=LINE, w=2)
        txt(420, y, names[j], 34, INK, "b", "rm")
        for col, x, c in zip(
            ("correct", "wrong_drink", "unserved", "after_cancel"),
            (697, 963, 1230, 1530),
            (GREEN, RED, TEA, RED),
        ):
            number = int(d[col])
            txt(x, y, f"{number:,}", 42, c if number else FADE, "c", "rm")
        txt(1820, y, f"{float(d['mean_wait_capped']):.2f}", 37, INK, "c", "rm")
    txt(
        78,
        790,
        "* Mean ticks from opening to decision, capped at 12. A timeout counts as the full wait.",
        29,
        FADE,
        "r",
    )
    txt(
        78,
        844,
        "Each schedule is counted once, not nine times for its nine writing variants.",
        27,
        GREEN,
    )


def outage(step, t):
    title(
        "Missing confirmations",
        "What if the register goes quiet?",
        "3,072 ACTIVE REQUESTS",
    )
    txt(
        76,
        251,
        "Same orders and delays. Only the availability of the final version notice changes.",
        31,
        FADE,
        "r",
    )
    for j, (s, c) in enumerate(
        [("Correct", GREEN), ("Wrong drink", RED), ("Unserved", TEA)]
    ):
        dot(482 + 353 * j, 316, 11, c)
        txt(507 + 353 * j, 316, s, 28, INK)
    for r, (label, ch, policy) in enumerate(
        [
            ("Last arrival", "outage", "arrival"),
            ("Confirmed", "jitter", "confirmed"),
            ("Confirmed", "outage", "confirmed"),
        ]
    ):
        y = 421 + r * 141
        d = stats[ch, policy]
        txt(79, y - 18, label, 32, INK)
        txt(
            79,
            y + 24,
            ["Either condition", "Normal register", "25% loss chance"][r],
            24,
            FADE,
            "r",
        )
        x = 449
        for k, c in zip(("correct", "wrong_drink", "unserved"), (GREEN, RED, TEA)):
            val = int(d[k])
            if not val:
                continue
            w = 1374 * val / 3072
            hidden = r == 2 and not step
            rect(x, y - 40, w, 80, LINE if hidden else c)
            if not hidden:
                txt(x + w / 2, y, f"{val:,}", 34, WHITE, "c", "mm", max(65, w - 9))
            x += w
        if r == 2 and not step:
            txt(1136, y, "How many go unserved?", 33, INK, "b", "mm")
    if step:
        txt(
            80,
            835,
            "718 additional live requests went unserved when confirmation messages could be lost.",
            31,
            TEA,
        )


def corruption(step):
    title(
        "Negative control",
        "The version is right. The text is wrong.",
        "SEPARATE TEST    /    VIETNAMESE",
    )
    for i, kind in enumerate(("negation", "request")):
        x = 77 + 899 * i
        rect(x, 253, 867, 400, WHITE, 8)
        txt(
            x + 433,
            309,
            ["Customer meant", "Dispenser received"][i],
            34,
            FADE,
            "b",
            "mm",
        )
        txt(x + 433, 378, "VERSION 2", 27, GREEN, "c", "mm")
        show(0, kind, x + 433, 476, 696, 78)
        txt(
            x + 433,
            590,
            ["Do not give me water.", "Give me water."][i],
            34,
            [RED, BLUE][i],
            "b",
            "mm",
        )
    rect(77, 709, 1766, 126, INK, 8)
    txt(
        959,
        770,
        [
            "Does the version check catch the lost negation?",
            "No. All four policies serve water.",
        ][step],
        44,
        WHITE,
        "b",
        "mm",
    )


@lru_cache(maxsize=3)
def draw(i, phase):
    global page, p
    page = Image.new("RGB", (W, H), BG)
    p = ImageDraw.Draw(page)
    scene, step, words = CUES[i]
    if scene in ("open", "end"):
        hero(phase / 36, scene == "end")
    elif scene == "forms":
        languages(step, phase)
    elif scene == "trace":
        timeline(phase / 12)
    elif scene == "score":
        results(step)
    elif scene == "outage":
        outage(step, phase)
    elif scene == "counter":
        corruption(step)
    rect(0, 900, 1920, 180, "#0b2525")
    for n, s in enumerate(words.split(" | ")):
        txt(960, 950 + n * 59, s, 40, WHITE, "b", "mm", 1770)
    return page


def frame(i, t, progress):
    scene, step, _ = CUES[i]
    phase = 0
    if scene in ("open", "end"):
        phase = round(36 * min(1, t * 1.25))
    if scene == "forms":
        phase = int(t > 0.49)
    if scene == "trace":
        start = CUES[i - 1][1] if CUES[i - 1][0] == "trace" else 0
        phase = int(12 * (start + (step - start) * min(1, t / 0.59)))
    img = draw(i, phase).copy()
    ImageDraw.Draw(img).rectangle((0, 1072, 1920 * progress, 1079), MINT)
    return img


def produce(preview):
    assert run["device"] == "cuda"
    assert [
        wit[k]
        for k in (
            "id",
            "arrival1",
            "arrival2",
            "seal",
            "arrival",
            "version",
            "confirmed",
            "deadline",
        )
    ] == [1177, 7, 5, 11, 1, 2, 2, 2]
    assert [
        [
            int(stats["jitter", k][m])
            for m in ("correct", "wrong_drink", "unserved", "after_cancel")
        ]
        for k in keys
    ] == [
        [2478, 594, 0, 600],
        [2509, 563, 0, 577],
        [2895, 0, 177, 0],
        [2972, 100, 0, 68],
    ]
    assert int(stats["outage", "confirmed"]["unserved"]) == 895
    encode(preview, "Tea or water?")


def encode(preview, title_text):
    spans = track()
    total = spans[-1][1]
    print("Duration", total / FPS, "s", total, "frames", flush=True)
    subs = []
    sheet = Image.new("RGB", (1680, round(236.25 * math.ceil(len(CUES) / 4))), BG)
    for i, (a, b) in enumerate(spans):
        caption = CUES[i][2].replace(" | ", "\n")
        subs.append(f"{i + 1}\n{stamp(a)} --> {stamp(b)}\n{caption}")
        print(i, stamp(a), flush=True)
        for t in (0.01, 0.47, 0.94):
            im = frame(i, t, (a + (b - a) * t) / total)
        if preview:
            im.save(CACHE / f"frame{i}.png")
            sheet.paste(
                im.resize((420, 236), Image.Resampling.LANCZOS),
                (i % 4 * 420, i // 4 * 236),
            )
    if preview:
        sheet.save(CACHE / "preview.png")
        return
    frame(0, 0.70, 0).crop((0, 0, W, 900)).resize(
        (1280, 600), Image.Resampling.LANCZOS
    ).save(ROOT / "cover.png")
    (ROOT / f"{NAME}.srt").write_bytes(("\n\n".join(subs) + "\n").encode())
    start = time.perf_counter()
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(CACHE / "voice.wav"),
        "-c:v",
        "libx264",
        "-threads",
        "6",
        "-crf",
        "17",
        "-preset",
        "veryfast",
        "-g",
        "48",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "144k",
        "-ar",
        "48000",
        "-af",
        f"loudnorm=I=-16:LRA=8:TP=-1.5,aresample=48000,atrim=end_sample={total * 2000}",
        "-t",
        f"{total / FPS:.8f}",
        "-movflags",
        "+faststart",
        "-metadata",
        f"title={title_text} | Neural Hanzi | Ravi Bajaj",
        str(ROOT / f"{NAME}.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i, (a, b) in enumerate(spans):
            for j in range(a, b):
                proc.stdin.write(frame(i, (j - a) / (b - a), j / total).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("encoding failed")
    print("Render and mux seconds:", round(time.perf_counter() - start, 2))


if __name__ == "__main__":
    produce(args.preview)
