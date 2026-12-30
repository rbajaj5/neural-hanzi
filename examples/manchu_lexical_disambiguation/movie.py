"""Build the Manchu film from the retained study, using the series narrator and muxer."""

import argparse
import csv
import importlib.util
import json
import sys
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "renderer", ROOT.parent / "script_queue" / "movie.py"
)
film = importlib.util.module_from_spec(spec)
spec.loader.exec_module(film)
film.ROOT, film.CACHE = ROOT, ROOT / "build"
film.NAME = "manchu-in-context"
film.CACHE.mkdir(exist_ok=True)
# Each cue gets one speech clip. The shared renderer derives timing from the audio.
film.CUES = [
    (
        "cover",
        0,
        "What does redemption mean? | That depends on what you're trying to put right.",
    ),
    (
        "cover",
        1,
        "In one Manchu text, it's about past wrongdoing. | In another, it's a way to settle a legal penalty.",
    ),
    (
        "method",
        0,
        "Could a language model tell the difference? | We gave it three historical examples in Roman letters.",
    ),
    (
        "method",
        1,
        "First, no hints. No titles, no translations, | and no list of answers to choose from.",
    ),
    (
        "method",
        2,
        "Then we tried the same texts with a short glossary. | We scored each answer against the same rules.",
    ),
    (
        "sutra",
        0,
        "Look at the repeated word in the Diamond Sutra. | The model also saw the explanation that follows.",
    ),
    (
        "sutra",
        1,
        "Without help, it guessed “to be.” | With the glossary, it described a payment to secure release.",
    ),
    (
        "sutra",
        2,
        "But nobody pays money here. The passage describes how | suffering in this life can clear wrongdoing from a past life.",
    ),
    (
        "code",
        0,
        "Now look at this heading in the Great Ching Code. | The second word means punishment.",
    ),
    (
        "code",
        1,
        "The blind answer was about existence. | With the glossary, the model said, “it is redeemed.”",
    ),
    (
        "code",
        2,
        "It even mistook the word for punishment for a grammar marker. | It missed that payment can take the place of a penalty.",
    ),
    (
        "silver",
        0,
        "The third example comes from a historical dictionary. | This time, the clue is silver.",
    ),
    (
        "silver",
        1,
        "The first answer described confusion or disorder. | The second correctly mentioned a payment.",
    ),
    (
        "silver",
        2,
        "But what was the payment for? The passage is about | checking silver paid in place of a punishment.",
    ),
    (
        "swap",
        0,
        "Could one extra letter give the answer away? | We tried each spelling in both noun contexts.",
    ),
    (
        "swap",
        1,
        "In the silver example, the guess changed from good | to disorder. Neither reading explained the payment.",
    ),
    (
        "script",
        0,
        "We also compared Roman letters with vertical Manchu script. | Each line here pairs the same piece of text.",
    ),
    (
        "script",
        1,
        "The model needed more tokens in Manchu script. | All four guesses changed. That doesn't tell us why.",
    ),
    (
        "scores",
        0,
        "So how much did the glossary help? For the broad word family, | the score went from zero out of three to three out of three.",
    ),
    (
        "scores",
        1,
        "It also helped the model identify two nouns. | That's useful, but a noun can have more than one meaning.",
    ),
    (
        "scores",
        2,
        "On the question we started with, neither version | explained the specific meaning in any of the three cases.",
    ),
    (
        "end",
        0,
        "These were three selected contexts, not thirty five | independent passages. The ratings still need expert review.",
    ),
    (
        "end",
        1,
        "Here's a test you can try on a translation. | Ask what was settled, by whom, and how.",
    ),
    (
        "end",
        2,
        "A dictionary can give you the right word. | The rest of the sentence tells you what it means.",
    ),
]
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--voice", type=Path)
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--render", action="store_true")
    parser.add_argument("--voice-packages", type=Path)
    args = parser.parse_args()
    if args.voice:
        if args.voice_packages:
            sys.path.insert(0, str(args.voice_packages.resolve()))
        film.voice(args.voice)
        raise SystemExit

# Caption spellings are separate from speech synthesis pronunciation hints.
film.CUES[8] = (*film.CUES[8][:2], film.CUES[8][2].replace("Ching", "Qing"))

film.CUES[21] = (
    *film.CUES[21][:2],
    film.CUES[21][2].replace("thirty five", "thirty-five"),
)
corpus = json.loads((ROOT / "historical.json").read_text("utf8"))
summary = json.loads((ROOT / "results/summary.json").read_text("utf8"))
with (ROOT / "results/items.csv").open(encoding="utf8") as fp:
    results = {row["label"]: row for row in csv.DictReader(fp)}
answers = {
    json.loads(r)["id"]: json.loads(r)["answer"]
    for arm in ["primary", "assisted"]
    for r in (ROOT / f"runs/{arm}/answers.jsonl").read_text("utf8").splitlines()
}

# The strings inside quotation marks are verified contiguous excerpts, not rewrites.
EXAMPLES = {
    "sutra": (
        "The Diamond Sutra",
        "Section 16   /   Kung, p. 483",
        "Opening sentence shown",
        "to be",
        "a payment made to secure release",
        "Present suffering can clear past wrongdoing.",
        "The model turned a moral debt into a cash payment.",
    ),
    "code": (
        "The Great Qing Code",
        "1741 edition   /   4:6v",
        "Complete heading",
        "to be in a state of existence",
        "it is redeemed",
        "Payment can substitute for a punishment.",
        "The model treated erun, “punishment,” as a subject marker.",
    ),
    "silver": (
        "The silver payment",
        "Shen Qiliang   /   p. 109",
        "First three words in script",
        "confusion or disorder",
        "a payment made to redeem or release something",
        "The text describes checking silver paid in lieu of a penalty.",
        "The model mentioned money without explaining its purpose.",
    ),
}
for label, example in EXAMPLES.items():
    for quote, suffix in zip(example[3:5], ["", "_aid"]):
        assert quote in answers[results[label + suffix]["id"]], quote
assert (
    summary["groups"]["blind"]["match"] == summary["groups"]["_aid"]["match"] == [0, 3]
)
assert summary["groups"]["_aid"]["family"] == [3, 3]
assert summary["groups"]["_aid"]["pos_ok"] == [2, 3]
assert summary["paired"]["E4"]["reading_same"] == 0
assert (
    results["silver"]["reading"] == "disorder"
    and results["silver_swap"]["reading"] == "good"
)

PAPER, INK, DEEP = "#f8f6ef", "#152e2c", "#103b38"
JADE, RUST, GOLD = "#006957", "#af3d28", "#f1bf72"
MID, LINE, LIGHT, FAINT = "#486461", "#c3d1c9", "#dceee6", "#f3e5dc"
NIGHT = "#0c2827"
WHITE = "#ffffff"
GEORGIA = "georgia"
FONT = {
    "b": "segoeuib",
    "r": "segoeui",
    "s": GEORGIA,
    "i": "georgiai",
    "m": "consolab",
    "h": "georgiab",
}


@lru_cache(None)
def face(n, style):
    return ImageFont.truetype("C:/Windows/Fonts/" + FONT[style] + ".ttf", n)


def text(x, y, s, n=36, style="r", color=INK, limit=1740, anchor="lm"):
    while face(n, style).getlength(s) > limit:
        n -= 1
    assert n >= 24, (s, n)
    f = face(n, style)
    x0, y0, x1, y1 = pen.textbbox((x, y), s, font=f, anchor=anchor)
    assert x0 >= 0 and y0 >= 0 and x1 < 1920 and y1 < 1080, (s, x0, y0, x1, y1)
    pen.text((x, y), s, fill=color, font=f, anchor=anchor)


def rule(start, end, color=LINE, w=2):
    pen.line([start, end], color, width=w)


def box(x, y, w, h, c):
    pen.rectangle((x, y, x + w, y + h), fill=c)


@lru_cache(None)
def shaped(name, height):
    im = Image.open(film.CACHE / (name + ".png")).convert("RGBA")
    im = im.crop(im.getchannel("A").getbbox())
    return im.resize(
        (round(height * im.width / im.height), height), Image.Resampling.LANCZOS
    )


def glyph(name, cx, top, height):
    im = shaped(name, height)
    page.paste(im, (cx - im.width // 2, top), im)


def top(i, section, dark=False):
    fg = WHITE if dark else INK
    box(88, 48, 52, 52, RUST if not dark else GOLD)
    text(114, 74, "N", 35, "h", WHITE if not dark else DEEP, anchor="mm")
    text(160, 74, "NEURAL HANZI", 31, "b", fg)
    rule((432, 57), (432, 90), MID)
    text(466, 74, "HISTORICAL MANCHU", 27, "m", GOLD if dark else JADE)
    if not dark:
        text(1822, 74, section, 28, "m", MID, anchor="rm")
        rule((90, 126), (1830, 126), INK)
    if i:
        text(1822, 851, f"{i:02d}   /   08", 27, "m", MID, anchor="rm")


def opener(step):
    box(0, 0, 1164, 900, DEEP)
    top(0, "", True)
    text(92, 248, "What does", 102, "s", PAPER)
    text(88, 388, "redemption", 139, "i", GOLD)
    text(92, 536, "mean?", 108, "s", PAPER)
    rule((95, 659), (1055, 659), "#6b9990")
    text(95, 728, "Qwen reads historical Manchu", 49, "b", WHITE)
    text(96, 809, "Ravi Bajaj     /     Computational philology", 33, "r", "#b9d7ce")
    for j, (key, roman) in enumerate([("short", "joligan"), ("long", "jooligan")]):
        x = 1357 + j * 370
        for dx in (-144, 144):
            rule((x + dx, 91), (x + dx, 682), LINE)
        glyph(key, x, 150, 382 if not j else 438)
        text(x, 637, roman, 46, "i", INK, 260, "mm")
        text(
            x,
            764,
            ("Sutra" if not j else "Lexicon")
            if step
            else ("One o" if not j else "Two o’s"),
            32,
            "b",
            RUST,
            270,
            "mm",
        )


def method(step):
    top(1, "STUDY DESIGN")
    text(88, 220, "One model, two readings of each text", 76, "s")
    text(
        92,
        320,
        "Qwen3-4B-Instruct-2507    /    Fresh chat for each prompt    /    Open answers",
        35,
        "r",
        MID,
    )
    rule((90, 396), (1826, 396))
    text(92, 464, "THREE CONTEXTS", 29, "m", RUST)
    for j, s in enumerate(["Sutra excerpt", "Code heading", "Dictionary example"]):
        y = 559 + j * 102
        text(92, y, f"0{j + 1}", 31, "m", RUST)
        text(166, y, s, 41, "s")
        rule((656, y), (793, y), JADE, 3)
        pen.polygon([(804, y), (788, y - 8), (788, y + 8)], JADE)
    if step == 0:
        text(866, 463, "REQUEST", 29, "m", JADE)
        text(866, 560, "Translate the text.", 50, "s")
        text(866, 659, "Explain the highlighted word.", 48, "s")
        text(866, 760, "State any uncertainty.", 48, "s")
    else:
        for j, (lab, lines) in enumerate(
            [
                (
                    "BLIND",
                    ["Manchu in Roman letters", "No source title", "No answer choices"],
                ),
                (
                    "DICTIONARY-ASSISTED",
                    ["Same passages", "Plus possible glosses", "Same scoring rules"],
                ),
            ]
        ):
            if j >= step:
                break
            x = 852 + 490 * j
            text(x, 464, lab, 29, "m", RUST if j == 0 else JADE)
            for k, s in enumerate(lines):
                text(x, 558 + k * 102, s, 37, "b", INK, 445)
    text(92, 851, "The model did not see the reference readings.", 29, "r", MID)


def witness(scene, step):
    idx = list(EXAMPLES).index(scene)
    name, detail, span, blind, aid, reference, note = EXAMPLES[scene]
    top(2 + idx, f"EXAMPLE   0{idx + 1} / 03")
    text(90, 207, name, 71, "s")
    text(1826, 212, detail, 32, "r", MID, 680, "rm")
    rule((90, 275), (1830, 275))
    box(90, 307, 310, 496, "#efece1")
    glyph(scene, 245, 338, 430 if idx == 0 else 380)
    text(
        245, 850, "Transcription" if idx == 1 else "Re-encoded", 28, "m", MID, 315, "mm"
    )
    w = corpus[[0, 1, 3][idx]]
    roman = w["roman"].split(".")[0] + "." if idx == 0 else w["roman"]
    text(465, 349, roman, 57, "i", RUST, 1355)
    text(
        465,
        424,
        span
        + (
            "   /   Qwen also saw the explanation through bahaci ombi."
            if not idx
            else ""
        ),
        30,
        "r",
        MID,
    )
    rule((467, 475), (1828, 475))
    if step == 0:
        text(467, 542, "LOOK FOR", 29, "m", JADE)
        text(
            467,
            625,
            [
                "What does the repeated noun refer to?",
                "What kind of punishment is this?",
                "Why is someone checking silver?",
            ][idx],
            54,
            "s",
            INK,
            1355,
        )
        text(
            467,
            742,
            [
                "joligan    /    noun, repeated twice",
                "joolibure    /    participle modifying erun",
                "jooligan    /    noun before i menggun",
            ][idx],
            38,
            "b",
            MID,
        )
    else:
        for j, quote in enumerate([blind, aid]):
            y = 540 + 98 * j
            text(466, y, ["BLIND", "WITH GLOSSARY"][j], 30, "m", [RUST, JADE][j])
            text(776, y, "“" + quote + "”", 43, "s", INK, 1020)
        if step == 1:
            rule((466, 712), (1825, 712))
            text(
                468,
                786,
                "Qwen’s answers   /   short extracts, not translations to rely on",
                32,
                "r",
                MID,
            )
        else:
            box(464, 709, 1365, 162, LIGHT)
            text(491, 757, reference, 41, "b", DEEP, 1300)
            text(491, 825, note, 34, "r", DEEP, 1300)


def swap(step):
    top(5, "SPELLING CONTROL")
    text(90, 215, "Does a second o change the answer?", 73, "s")
    text(
        92,
        303,
        "We changed only the spelling. These are the model’s guesses.",
        36,
        "r",
        MID,
    )
    for j, (col, key) in enumerate([("joligan", "short"), ("jooligan", "long")]):
        cx = 900 + 607 * j
        glyph(key, cx - 143, 377, 107 if not j else 123)
        text(cx - 75, 449, col, 56, "i", RUST, 330)
    rule((92, 535), (1826, 535))
    for j, (s, l, r) in enumerate(
        [
            ("Sutra excerpt", "sutra", "sutra_swap"),
            ("Silver example", "silver_swap", "silver"),
        ]
    ):
        y = 605 + j * 128
        if j == 1 and step:
            box(86, y - 54, 1745, 108, FAINT)
        text(113, y, s, 41, "b")
        for k, id_ in enumerate([l, r]):
            text(
                900 + 607 * k,
                y,
                results[id_]["reading"],
                48,
                "s",
                RUST if j and step else INK,
                440,
                "mm",
            )
    text(92, 852, "Neither spelling recovered the contrast.", 33, "b", JADE)


def script(step):
    top(6, "SCRIPT CONTROL")
    text(90, 214, "Same words, different token counts", 74, "s")
    text(
        90,
        309,
        "Tokens covering the highlighted word in each matched input",
        37,
        "r",
        MID,
    )
    for x, c, lab in [(690, JADE, "Roman letters"), (1155, RUST, "Manchu script")]:
        pen.ellipse([x - 10, 387, x + 10, 407], fill=c)
        text(x + 28, 397, lab, 33, "b", c)
    titles = {
        "sutra_sentence": "Sutra sentence",
        "jooligan": "Code noun alone",
        "code": "Code heading",
        "silver_phrase": "Silver phrase",
    }
    for j, (a, b) in enumerate(summary["paired"]["E4"]["pairs"]):
        y = 501 + j * 89
        text(93, y, titles[a], 37, "b")
        x = 622
        rule((x, y), (x + 1060, y), LINE, 3)
        for k, item in enumerate((a, b)):
            token = int(results[item]["tokens"])
            cx = x + token * 105
            color = [JADE, RUST][k]
            pen.ellipse((cx - 29, y - 29, cx + 29, y + 29), fill=color)
            text(cx, y, str(token), 32, "b", WHITE, 55, "mm")
    text(
        93,
        851,
        "All four guesses changed. None recovered the intended word family."
        if step
        else "Separate script probes, not additional historical passages.",
        31,
        "r",
        MID,
    )


def scores(step):
    top(7, "PRIMARY COMPARISON")
    text(90, 213, "Three texts, four different questions", 72, "s")
    text(91, 300, "Number of answers that met each criterion", 35, "r", MID)
    for col, x in enumerate((945, 1525)):
        text(
            x,
            408,
            ["BLIND", "DICTIONARY-ASSISTED"][col],
            33,
            "m",
            [RUST, JADE][col],
            565,
            "mm",
        )
    rule((92, 454), (1826, 454))
    for k, (field, title) in enumerate(
        [
            ("family", "Word family"),
            ("pos_ok", "Grammatical category"),
            ("morph_ok", "Word structure"),
            ("match", "Contextual meaning"),
        ]
    ):
        y = 506 + k * 92
        active = step == [0, 1, 1, 2][k]
        if active:
            box(89, y - 43, 1740, 86, LIGHT if k != 3 else FAINT)
        text(116, y, title, 40, "b" if active else "r", INK)
        for j, col in enumerate(("blind", "_aid")):
            count, n = summary["groups"][col][field]
            x = 824 + j * 580
            c = [RUST, JADE][j]
            for t in range(n):
                xx = x + t * 64
                pen.ellipse(
                    (xx - 19, y - 19, xx + 19, y + 19),
                    outline=c,
                    width=4,
                    fill=c if t < count else PAPER,
                )
            text(x + 207, y, f"{count} / {n}", 39, "b", c)
    text(
        92,
        851,
        "The glossary supplied possible meanings, not the intended reading.",
        31,
        "r",
        MID,
    )


def closing(step):
    box(0, 0, 1920, 900, DEEP)
    top(0, "", True)
    text(1815, 74, "08   /   08", 29, "m", GOLD, anchor="rm")
    text(
        90,
        227,
        [
            "Three contexts. One pilot.",
            "What was settled?",
            "The word is only a start.",
        ][step],
        88,
        "s",
        PAPER,
    )
    rule((93, 336), (1822, 336), "#547873")
    for j, (tag, s) in enumerate(
        [
            ("SUTRA", "Past wrongdoing, through present suffering."),
            ("CODE", "A penalty, through a substitute payment."),
            ("LEXICON", "A check on the silver paid for that penalty."),
        ]
    ):
        y = 429 + j * 116
        text(94, y, tag, 34, "m", GOLD)
        text(425, y, s, 49, "s", PAPER, 1350)
    rule((93, 737), (1822, 737), "#547873")
    text(
        94,
        816,
        "Provisional scoring   /   Manchu specialist review needed",
        35,
        "b",
        WHITE,
    )
    text(1823, 816, "github.com/rbajaj5/neural-hanzi", 28, "m", GOLD, 640, "rm")


@lru_cache(maxsize=5)
def still(i):
    global pen, page
    page = Image.new("RGB", (1920, 1080), PAPER)
    pen = ImageDraw.Draw(page)
    scene, step, words = film.CUES[i]
    if scene in EXAMPLES:
        witness(scene, step)
    else:
        {
            "cover": opener,
            "method": method,
            "script": script,
            "swap": swap,
            "scores": scores,
            "end": closing,
        }[scene](step)
    box(0, 900, 1920, 180, NIGHT)
    for j, caption in enumerate(words.split(" | ")):
        text(960, 951 + j * 60, caption, 43, "r", WHITE, 1780, "mm")
    return page


def frame(i, t, progress):
    im = still(i).copy()
    scene, step, _ = film.CUES[i]
    draw = ImageDraw.Draw(im)

    def reveal(x, y, w, delay, color=GOLD):
        phase = max(0, min(1, (t - delay) * 4))
        if phase:
            draw.line((x, y, x + int(w * phase * (2 - phase)), y), fill=color, width=5)

    if scene in EXAMPLES:
        if step == 0:
            idx = list(EXAMPLES).index(scene)
            w = corpus[[0, 1, 3][idx]]
            before = w["roman"].split(w["form"])[0]
            reveal(
                465 + face(57, "i").getlength(before),
                392,
                face(57, "i").getlength(w["form"]),
                0.14,
            )
            if idx == 0:
                reveal(
                    465 + face(57, "i").getlength("Tere joligan yala "),
                    392,
                    face(57, "i").getlength(w["form"]),
                    0.5,
                )
        if step == 1:
            reveal(466, 578, 100, 0.04, RUST)
            reveal(466, 676, 250, 0.43, JADE)
    if scene == "cover":
        reveal(95, 659, 960, 0.08)
    if scene == "scores":
        reveal(
            115,
            542 + [0, 92, 276][step],
            [211, 419, 374][step],
            0.09,
            JADE if step != 2 else RUST,
        )
    if scene == "end" and step == 1:
        for j in range(3):
            reveal(95, 477 + 116 * j, [99, 77, 140][j], 0.08 + j * 0.24)
    if i and t < 0.062:
        im = Image.blend(still(i - 1), im, min(1.0, t / 0.062))
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 1071, 1920 * progress, 1079), fill=GOLD)
    return im


if __name__ == "__main__":
    original_path = film.path_for
    film.path_for = lambda s: original_path(
        s.replace("Qing", "Ching").replace("thirty-five", "thirty five")
    )
    film.frame = frame
    film.encode(args.preview, "What does redemption mean? Qwen reads historical Manchu")
