"""Same order? A second, narrated chapter using the original film's renderer."""

import argparse
import csv
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "first_film", ROOT.parent / "script_queue" / "movie.py"
)
film = importlib.util.module_from_spec(spec)
spec.loader.exec_module(film)
film.ROOT = ROOT
film.CACHE = ROOT / "build"
film.NAME = "same-order"
film.CUES = [
    (
        "open",
        0,
        "The customer said, don't give me water. | The dispenser reads, please give me water. Both messages say version two.",
    ),
    (
        "open",
        1,
        "The queue can confirm that this is the latest message. | Can it tell whether the meaning survived?",
    ),
    (
        "examples",
        6,
        "Look at these three Mandarin sentences. The first two both refuse water. | The last one asks for it. Which change should stop the dispenser?",
    ),
    (
        "elements",
        0,
        "We give the verifier a trusted copy of the order. | It checks each drink separately. Is it requested, forbidden, or not mentioned?",
    ),
    (
        "elements",
        1,
        "Swap the two clauses, and both instructions still match. | Remove the prohibition, and the customer appears to want both drinks.",
    ),
    (
        "examples",
        0,
        "In Vietnamese, these two different words both mean don't. | We want to accept that change without accepting the positive request.",
    ),
    (
        "scripts",
        0,
        "We used constructed examples in seven languages and nine written forms. | These two rows show Vietnamese in the Latin alphabet and in historical script.",
    ),
    (
        "scripts",
        1,
        "In Uyghur, look at the verb on the left. In Mongolian, written here in Cyrillic, | the prohibition is a separate word.",
    ),
    (
        "scripts",
        2,
        "Traditional Mongolian and Manchu run down the page. | Watch what happens when the negative expression disappears.",
    ),
    (
        "scripts",
        3,
        "The last three rows show Mandarin, Japanese and Korean. | We ran the comparison on a laptop GPU, using three hundred and six pairs.",
    ),
    (
        "grammar",
        0,
        "A grammar can check whether two pieces fit together. | Both give me water and don't give me water pass that test.",
    ),
    (
        "grammar",
        1,
        "In fact, all thirty six examples with a lost negation still parsed. | A well formed sentence can give exactly the wrong instruction.",
    ),
    (
        "scores",
        0,
        "Exact matching caught every missing negation. | But it also turned down every valid change in wording.",
    ),
    (
        "scores",
        1,
        "We asked a four billion parameter model to compare each pair in both orders. | It accepted seventy two valid variations, but missed eight dropped negations.",
    ),
    (
        "misses",
        0,
        "All eight misses came from these two sets of vertical script examples. | That's a reason to investigate these particular prompts, not a verdict on a language.",
    ),
    (
        "scores",
        2,
        "Our small grammar caught all thirty six deletions. | It accepted seventy two paraphrases and set another thirty six aside for review.",
    ),
    (
        "session",
        0,
        "Here is the sticking point. Who is the drink for? | In a shared session, our rule won't guess when the word me is missing.",
    ),
    (
        "session",
        1,
        "With one confirmed customer, the recipient is clear. | That recovered the remaining examples. We built this rule after seeing the misses.",
    ),
    (
        "cache",
        0,
        "Now suppose the system remembers an earlier approval. | If it only checks the order number and version, all thirty six changed messages slip through.",
    ),
    (
        "cache",
        1,
        "Tie that approval to both texts and the rule instead. | A change now forces another check. None of those stale approvals gets through.",
    ),
    (
        "replay",
        0,
        "So what would the dispenser actually do? | We replayed the same four thousand ninety six delayed orders in each writing system.",
    ),
    (
        "replay",
        1,
        "In this stress test, every cancellation lost its negative wording. | Confirming the final version alone still let nine hundred fifty six drinks through after cancellation.",
    ),
    (
        "replay",
        2,
        "Checking meaning alone also failed. An older order can be perfectly worded. | The dispenser still served eight hundred fifty five cancelled orders.",
    ),
    (
        "replay",
        3,
        "Together, the checks stopped every cancelled pour here, | while serving the same number of correct drinks as confirmation alone.",
    ),
    (
        "cost",
        0,
        "There was a cost. All cancellations stayed unresolved, | alongside a hundred seventy seven active orders the dispenser couldn't serve.",
    ),
    (
        "cost",
        1,
        "And if the trusted copy loses the same word, the comparison fails. | Nine hundred fifty six mistaken pours come right back.",
    ),
    (
        "end",
        0,
        "Check that the order is current, and that its meaning survived. | If the two copies disagree, ask again before pouring.",
    ),
]
if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--voice", type=Path)
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--render", action="store_true")
    args = cli.parse_args()
    film.CACHE.mkdir(exist_ok=True)
    if args.voice:
        film.voice(args.voice)
        raise SystemExit

txt, rect, line, show, title, glass = (
    film.txt,
    film.rect,
    film.line,
    film.show,
    film.title,
    film.glass,
)
INK, WHITE, MINT, SKY, GOLD, RED, GREEN, FADE, PALE, BLUE = (
    film.INK,
    film.WHITE,
    film.MINT,
    film.SKY,
    film.GOLD,
    film.RED,
    film.GREEN,
    film.FADE,
    film.PALE,
    film.BLUE,
)
BLUSH = "#fbe6df"
with (ROOT / "scores.csv").open() as f:
    scores = {(d["group"], d["gate"]): d for d in csv.DictReader(f)}
with (ROOT / "replay.csv").open() as f:
    replay = {
        (d["stress"], d["policy"], d["gate"], d["tag"]): d
        for d in csv.DictReader(f)
        if d["channel"] == "jitter"
    }
cache = json.loads((ROOT / "run.json").read_text())["cache"]
syntax = json.loads((ROOT / "syntax.json").read_text())
forms = film.forms
names = [
    "Vietnamese   /   Latin",
    "Vietnamese   /   Chữ Nôm",
    "Uyghur",
    "Mongolian   /   Cyrillic",
    "Mongolian   /   Traditional",
    "Manchu",
    "Mandarin",
    "Japanese",
    "Korean",
]
methods = ["exact", "qwen", "roles", "session"]


def metrics(g):
    alt = sum(
        int(scores[k, g]["valid_pass"])
        for k in ["rephrase", "reverse_clauses", "implicit_me"]
    )
    drop = int(scores["drop_negation", g]["changed_pass"])
    return alt, drop, int(scores["all", g]["valid_review"])


def counts(policy, gate, stress="mixed", tag="zh-Hans"):
    r = replay[stress, policy, gate, tag]
    return tuple(
        int(r[k]) for k in ["correct", "wrong_drink", "after_cancel", "unresolved"]
    )


def check():
    assert [metrics(g) for g in methods] == [
        (0, 0, 0),
        (72, 8, 0),
        (72, 0, 36),
        (108, 0, 0),
    ]
    assert cache == {
        "changed": 36,
        "stale_passes": {"version_key": 36, "payload_key": 0},
    }
    assert syntax["drop_negation"] == {"total": 36, "syntax_pass": 36}
    with (ROOT / "decisions.csv").open(encoding="utf8") as f:
        errors = [
            r["tag"]
            for r in csv.DictReader(f)
            if r["kind"] == "drop_negation" and r["qwen"] == "1"
        ]
    assert sorted(errors) == sorted(["mn-Mong", "mnc-Mong"] * 4)
    for form in forms:
        tag = form["id"]
        assert counts("confirmed", "none", tag=tag) == (2895, 0, 956, 245)
        assert counts("arrival", "session", tag=tag) == (2478, 594, 855, 169)
        assert counts("confirmed", "session", tag=tag) == (2895, 0, 0, 1201)
        assert counts("confirmed", "session", "common_fault", tag)[2] == 956


def middle(x, y, s, n=36, c=INK, k="b", w=700):
    txt(x, y, str(s), n, c, k, "mm", w)


def footer(s):
    rect(76, 785, 1768, 85, INK, 9)
    middle(960, 826, s, 37, WHITE, "b", 1695)


def hero(end, t):
    rect(0, 0, 1920, 900, INK)
    txt(85, 75, "NEURAL HANZI    /    QUEUE LAB     03", 31, MINT, "c")
    txt(1835, 75, "SYNTHETIC    /    07 LANGUAGES", 27, SKY, "c", "rm")
    txt(
        77, 251, "Before you pour." if end else "Same order?", 99, WHITE, "s", width=950
    )
    txt(85, 412, "01   Is this version final?" if end else "Right version.", 57, SKY)
    txt(85, 495, "02   Same meaning?" if end else "Wrong instruction.", 57, WHITE)
    txt(
        85,
        676,
        "Ask again if the copies disagree."
        if end
        else "Can a verifier catch a missing “don’t”?",
        40,
        MINT,
        width=890,
    )
    txt(85, 790, "RAVI BAJAJ     /     SEMANTIC VERIFICATION", 26, SKY, "c")
    for i, (kind, caption, top) in enumerate(
        [
            ("negation", "Do not give me water.", "ORIGINAL"),
            (
                "same" if end else "request",
                "No water, please." if end else "Please give me water.",
                "RECEIVED",
            ),
        ]
    ):
        y = 165 + 348 * i
        rect(1030, y, 805, 298, PALE if not i or end else BLUSH, 13)
        txt(
            1070, y + 49, top + "     /     V2", 29, GREEN if not i or end else RED, "c"
        )
        show(6, kind, 1355, y + 147, 555, 90)
        txt(1070, y + 244, caption, 39, INK)
        glass(1724, y + 150, 1.56, 1, 0 if not i or end else t, False)
        if not i or end:
            line(1654, y + 225, 1794, y + 75, c=RED, w=12)


def example(i, t):
    title(
        "01  /  Compare the text",
        "Which message keeps the instruction?",
        names[i].upper(),
    )
    for j, (key, label, hint, detail) in enumerate(
        [
            ("negation", "TRUSTED COPY", "Do not give me water.", "Original order"),
            ("same", "REPHRASED", "No water, please.", "Same meaning"),
            ("request", "PROHIBITION LOST", "Give me water.", "Meaning reversed"),
        ]
    ):
        y = 245 + 172 * j
        color = [BLUE, GREEN, RED][j]
        rect(76, y, 1768, 149, [WHITE, PALE, BLUSH][j], 8)
        rect(76, y, 11, 149, color)
        txt(113, y + 54, label, 27, color, "c")
        txt(113, y + 101, detail, 29, INK)
        show(i, key, 880, y + 74, 770, 68)
        txt(1310, y + 74, hint, 40, color, width=504)
        rect(76, y + 144, int(1768 * max(0, min(1, t * 3 - j))), 5, color)
    footer("One customer   /   Water or tea   /   No change to the version number")


def elements(step, t):
    title(
        "01  /  Meaning",
        "Track the action attached to each drink.",
        "TWO CLAUSES   /   ONE ORDER",
    )
    for x, s in [(108, "Message"), (1135, "Water"), (1485, "Tea")]:
        txt(x, 272, s, 30, FADE, "c")
    for j, (text, a, b) in enumerate(
        [
            ("No water. Give me tea.", "FORBID", "REQUEST"),
            ("Give me tea. No water.", "FORBID", "REQUEST"),
            ("Give me water. Give me tea.", "REQUEST", "REQUEST"),
        ]
    ):
        y = 317 + j * 145
        rect(76, y, 1768, 124, [WHITE, PALE, BLUSH][j], 9)
        txt(114, y + 62, text, 45, INK, "s", width=955)
        if j != 2 or step or t > 0.8:
            txt(1135, y + 62, a, 42, RED if j == 2 else GREEN, "c")
            txt(1485, y + 62, b, 42, GREEN, "c")
    footer(
        "A changed water request is enough to block the order."
        if step
        else "The clause order can change without changing the two actions."
    )


def languages(step, t, miss=False):
    ids = [[0, 1], [2, 3], [4, 5], [6, 7, 8]][step]
    title(
        "04  /  Model errors" if miss else "02  /  Script check",
        "Where did the model miss a deletion?"
        if miss
        else "Same object, opposite instruction.",
        "CONSTRUCTED TEXT    /    NOT SPEECH",
    )
    for x, s in [
        (95, "WRITING FORM"),
        (662, "DO NOT GIVE ME WATER"),
        (1355, "GIVE ME WATER"),
    ]:
        txt(x, 257, s, 27, FADE, "c")
    if step == 2:
        for j, i in enumerate(ids):
            x = 76 + 895 * j
            rect(x, 302, 868, 442, WHITE, 8)
            txt(x + 25, 360, forms[i]["name"], 39, INK, "s")
            txt(x + 25, 430, forms[i]["script"] + " script", 28, FADE)
            txt(
                x + 25,
                563,
                "4 / 4 missed" if miss else "Top to bottom",
                31,
                RED if miss else GREEN,
            )
            for col, (kind, caption) in enumerate(
                [("negation", "NO"), ("request", "YES")]
            ):
                cx = x + 499 + col * 225
                rect(cx - 95, 323, 190, 398, BLUSH if col == 0 else PALE, 8)
                middle(cx, 353, caption, 25, RED if not col else GREEN, "c")
                show(i, kind, cx, 545, 132, 305)
        rect(76, 228, 1768, 60, film.BG)
        txt(
            76,
            255,
            "READ DOWN EACH COLUMN     /     NEGATIVE AND POSITIVE FORMS",
            29,
            FADE,
            "c",
        )
    else:
        h = 461 // len(ids)
        for j, i in enumerate(ids):
            y = 302 + j * h
            rect(76, y, 1768, h - 17, WHITE, 8)
            txt(104, y + h // 2 - 8, names[i], 34, INK, width=407)
            for k, key in enumerate(["negation", "request"]):
                cx = 865 + 670 * k
                show(i, key, cx, y + h // 2 - 8, 572, 68)
                rect(cx - 280, y + h - 28, int(560 * t), 5, RED if not k else GREEN)
    footer(
        "Eight errors in eight deletion tests here. These are tiny sets, not language rankings."
        if miss
        else "Compare the negative on the left with the request on the right."
    )


def grammar(step, t):
    title(
        "03  /  Categorial grammar",
        "A sentence can parse and still be wrong.",
        "PHRASE CATEGORIES   /   MANDARIN",
    )
    for i, (verb, s) in enumerate(
        [("Do not give me", "FORBID"), ("Give me", "REQUEST")]
    ):
        y = 280 + 225 * i
        rect(76, y, 1768, 193, WHITE, 8)
        show(6, ["negation", "request"][i], 334, y + 94, 442, 67)
        middle(834, y + 65, verb, 38)
        middle(834, y + 137, "S / N", 36, BLUE, "c")
        middle(1065, y + 101, "+", 48, FADE)
        middle(1211, y + 65, "water", 38)
        middle(1211, y + 137, "N", 36, BLUE, "c")
        line(1320, y + 98, 1320 + 101 * t, y + 98, c=GREEN, w=6)
        middle(1580, y + 67, "S   /   parsed", 33, GREEN, "c")
        middle(1580, y + 133, s, 37, RED if i else INK, "b")
    footer(
        "36 / 36 missing negations still parse. Syntax does not test equivalence."
        if step
        else "S = sentence      N = noun phrase      S / N expects a noun phrase on the right."
    )


def board(step, t):
    title(
        "04  /  Verification",
        "What passed the check?",
        "SYNTHETIC PAIRS   /   RTX 5070 Ti LAPTOP",
    )
    for x, s in [
        (103, "METHOD"),
        (615, "VALID VARIATIONS ACCEPTED"),
        (1322, "LOST NEGATIONS MISSED"),
    ]:
        txt(x, 272, s, 29, FADE, "c")
    for j, g in enumerate(methods[:3]):
        y = 329 + 147 * j
        rect(76, y, 1768, 125, PALE if j == step else WHITE, 9)
        txt(
            100,
            y + 62,
            ["Exact text", "Qwen3-4B, two ways", "Drink + polarity"][j],
            37,
            INK,
            width=480,
        )
        for k, (value, total, x, w) in enumerate(
            zip(metrics(g)[:2], [108, 36], [615, 1322], [407, 288])
        ):
            rect(x, y + 51, w, 24, film.LINE)
            if value:
                rect(
                    x,
                    y + 51,
                    int(w * value / total * (t if step == j else 1)),
                    24,
                    RED if k else GREEN,
                )
            txt(
                x + w + 24,
                y + 63,
                f"{value} / {total}",
                36,
                RED if k and value else INK,
                "c",
            )
    footer(
        [
            "Exact text blocks all edits, including valid ones.",
            "The model must answer “same” in both prompt orders.",
            "The rule defers 36 valid variations with an unstated recipient.",
        ][step]
    )


def session(step, t):
    title(
        "04  /  Session state",
        "Who is the water for?",
        "MANDARIN    /    IMPLICIT RECIPIENT",
    )
    for i, (key, cap) in enumerate(
        [("negation", "Do not give me water."), ("short", "Do not give water.")]
    ):
        x = 76 + 895 * i
        rect(x, 259, 868, 244, WHITE, 8)
        show(6, key, x + 434, 349, 715, 83)
        middle(x + 434, 452, cap, 37)
    rect(76, 541, 1768, 190, PALE if step else "#ffe9bc", 8)
    txt(
        120,
        603,
        "ONE CONFIRMED CUSTOMER" if step else "RECIPIENT NOT CONFIRMED",
        33,
        GREEN if step else film.TEA,
        "c",
    )
    txt(
        120,
        671,
        "Accept all 36 short forms." if step else "Send 36 short forms to review.",
        42,
    )
    val = 72 + round(36 * t) * step
    middle(1542, 631, f"{val} / 108", 61, GREEN, "c")
    footer(
        "Post hoc rule for this constructed set. It is not a test on unseen language."
        if step
        else "A missing recipient needs context. A missing prohibition changes the order."
    )


def cache_frame(step, t):
    title(
        "05  /  Cache invalidation",
        "Can yesterday’s approval survive an edit?",
        "SAME ORDER ID     /     SAME VERSION",
    )
    for i, (key, s, hint) in enumerate(
        [
            ("negation", "First check", "Matches trusted text"),
            ("request", "Changed text", "Prohibition missing"),
        ]
    ):
        x = 76 + i * 920
        rect(x, 246, 848, 306, WHITE, 9)
        txt(x + 34, 297, "ORDER 17   /   V2", 29, FADE, "c")
        txt(x + 810, 297, s, 29, BLUE, "b", "rm")
        show(6, key, x + 424, 385, 620, 75)
        middle(x + 424, 488, hint, 37, GREEN if not i else RED)
    line(924, 398, 924 + 72 * t, 398, c=GREEN, w=6)
    rect(76, 595, 1768, 148, PALE if step else BLUSH, 9)
    txt(
        118,
        669,
        "Order + version + script + texts + rule" if step else "Order + version only",
        41,
    )
    txt(
        1802,
        669,
        "RECHECK" if step else "REUSE APPROVAL",
        44,
        GREEN if step else RED,
        "c",
        "rm",
    )
    footer(
        "0 / 36 stale approvals reused. A changed input invalidates the decision."
        if step
        else "36 / 36 stale approvals reused. The version did not change."
    )


def replay_frame(step, t):
    title(
        "06  /  Matched queues",
        "Which checks prevent a mistaken pour?",
        "JITTER    /    COUNTS PER WRITING FORM",
    )
    txt(
        79,
        248,
        "4,096 orders     /     3,072 active     /     1,024 cancelled     /     All cancellations lose their negation",
        34,
        FADE,
    )
    for x, s in [
        (775, "Correct drinks"),
        (1160, "Wrong drinks"),
        (1618, "After cancellation"),
    ]:
        middle(x, 355, s, 34, FADE, w=440)
    for i, (label, policy, gate) in enumerate(
        [
            ("Final version only", "confirmed", "none"),
            ("Meaning + last arrival", "arrival", "session"),
            ("Final version + meaning", "confirmed", "session"),
        ]
    ):
        y = 405 + i * 116
        focus = i == step - 1
        rect(76, y, 1768, 101, INK if focus else WHITE, 8)
        txt(109, y + 51, label, 38, WHITE if focus else INK, width=505)
        for k, (x, n) in enumerate(zip([775, 1160, 1618], counts(policy, gate)[:3])):
            color = (
                (film.CORAL if focus else RED)
                if k and n
                else (MINT if focus else GREEN)
            )
            middle(x, y + 51, f"{n:,}", 53, color, "c")
            if focus:
                rect(x - 130, y + 90, int(260 * t), 5, color)
    footer(
        [
            "Identical delays and losses across checks. Live messages are paraphrased.",
            "The version is current. The payload has changed.",
            "Even a faithful copy can belong to an obsolete version.",
            "Blocked orders remain unresolved. No automatic retry or repair.",
        ][step]
    )


def cost(step, t):
    title(
        "06  /  Limits",
        "What if both copies are wrong?"
        if step
        else "Blocking a pour does not resolve an order.",
        "FINAL VERSION   +   MEANING",
    )
    if not step:
        for i, (n, cap, desc) in enumerate(
            [
                (2895, "Correct drinks", "Active requests served"),
                (177, "Unserved", "Active requests waiting"),
                (1024, "Cancellations", "No verified decision"),
            ]
        ):
            x = 76 + i * 600
            rect(x, 270, 568, 325, WHITE, 9)
            middle(x + 284, 359, f"{n:,}", 95, GREEN if not i else film.TEA, "c")
            middle(x + 284, 474, cap, 42)
            middle(x + 284, 543, desc, 31, FADE)
        start = 76
        for n, c in [(2895, GREEN), (177, GOLD), (1024, film.TEA)]:
            w = round(1768 * n / 4096)
            rect(start, 644, int(w * t), 59, c)
            start += w
        footer("177 + 1,024 = 1,201 unresolved orders out of 4,096")
    else:
        for i, label in enumerate(["TRUSTED COPY ALSO CHANGED", "RECEIVED TEXT"]):
            x = 76 + i * 897
            rect(x, 250, 869, 430, BLUSH, 8)
            middle(x + 435, 316, label, 30, RED, "c")
            show(6, "request", x + 435, 435, 701, 95)
            middle(x + 435, 584, "Please give me water.", 49)
        footer("Both copies agree. Both are wrong. 956 pours after cancellation.")


@lru_cache(maxsize=3)
def draw(i, phase):
    film.page = Image.new("RGB", (1920, 1080), film.BG)
    film.p = ImageDraw.Draw(film.page)
    scene, step, words = film.CUES[i]
    t = phase / 24
    if scene in ("open", "end"):
        hero(scene == "end", t)
    elif scene == "misses":
        languages(2, t, True)
    else:
        {
            "examples": example,
            "elements": elements,
            "scripts": languages,
            "scores": board,
            "grammar": grammar,
            "session": session,
            "cache": cache_frame,
            "replay": replay_frame,
            "cost": cost,
        }[scene](step, t)
    rect(0, 900, 1920, 180, "#0b2525")
    for j, s in enumerate(words.split(" | ")):
        middle(960, 950 + 59 * j, s, 40, WHITE, w=1770)
    return film.page


def frame(i, t, progress):
    page = draw(i, round(24 * min(1, t * 2.6))).copy()
    ImageDraw.Draw(page).rectangle((0, 1072, round(1920 * progress), 1079), film.MINT)
    return page


if __name__ == "__main__":
    check()
    film.frame = frame
    film.encode(args.preview, "Same order?")
