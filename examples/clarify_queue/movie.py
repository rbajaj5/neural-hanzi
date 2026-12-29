"""Ask before pouring: render from the checked replay and a single order trace."""

import argparse
import csv
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "counter", ROOT.parent / "script_queue" / "movie.py"
)
film = importlib.util.module_from_spec(spec)
spec.loader.exec_module(film)
film.ROOT = ROOT
film.CACHE = ROOT / "build"
film.NAME = "ask-before-pouring"
film.CUES = [
    (
        "hero",
        0,
        "The customer says, don't give me water. The dispenser reads, give me water. | It stops. Good. But now what?",
    ),
    (
        "problem",
        0,
        "Our last experiment left twelve hundred and one orders unresolved. | Most were cancellations. A smaller group still wanted a drink.",
    ),
    (
        "problem",
        1,
        "Let's give the agent one new move. Ask the customer to restate the whole order, | including anything they don't want. Don't suggest an answer.",
    ),
    (
        "trace",
        9,
        "Follow order four sixty six in the simulation. | At tick nine, the first message asks for water. The agent waits.",
    ),
    (
        "trace",
        11,
        "At tick eleven, the register confirms that version two is final. | The dispenser hasn't received that message yet.",
    ),
    (
        "trace",
        13,
        "Here it comes. It says to give me water. But the original says not to. | The agent asks for clarification.",
    ),
    (
        "trace",
        18,
        "The reply arrives at tick eighteen. It says water again. | Look at the version. It's the old order. The agent rejects it and asks once more.",
    ),
    (
        "trace",
        19,
        "One tick later the answer is clear. No water. | This time the order number, final version and meaning all match. Cancel, without pouring.",
    ),
    (
        "languages",
        0,
        "We replayed the same orders in seven languages, written nine ways. | Here are two ways to write the Vietnamese refusal.",
    ),
    (
        "languages",
        1,
        "In each row, the original and the fresh answer mean the same thing. | A customer can change the wording without changing the order.",
    ),
    (
        "languages",
        2,
        "These are constructed examples, including traditional Mongolian and Manchu. | We simulated the replies. We didn't interview speakers.",
    ),
    (
        "languages",
        3,
        "The GPU checked the same reply schedules in every writing system. | The numbers that follow are per writing form, not nine independent studies.",
    ),
    (
        "compare",
        0,
        "Each run starts with four thousand ninety six orders. | We deliberately damaged every cancellation, and kept the original deadline.",
    ),
    (
        "compare",
        1,
        "Ask once and check the reply. Unresolved orders fall to four hundred twenty nine. | No wrong drinks or pours after cancellation in this run.",
    ),
    (
        "compare",
        2,
        "Allow one retry and that falls to three hundred and one. | That's nine hundred more decisions than holding without a question.",
    ),
    (
        "split",
        0,
        "But that doesn't mean nine hundred more drinks. | We confirmed seven hundred eighty six cancellations and served a hundred fourteen extra drinks.",
    ),
    (
        "split",
        1,
        "Sixty three live requests still went unserved. | And two hundred thirty eight cancellations still lacked a verified reply.",
    ),
    (
        "unsafe",
        0,
        "Why not just trust whatever comes back? That looks better on the backlog. | But the dispenser pours after cancellation a hundred ninety nine times.",
    ),
    (
        "unsafe",
        1,
        "Checking the order number and version helps. It still misses changes in meaning. | And just resending the corrupted text confirms no cancellations at all.",
    ),
    (
        "grace",
        0,
        "Questions cost attention. We asked about missing messages after four ticks, | and immediately when we detected a contradiction.",
    ),
    (
        "grace",
        1,
        "Double the grace period and we ask six hundred eighty two fewer questions. | But another hundred forty five orders miss the deadline.",
    ),
    (
        "vary",
        0,
        "Across sixteen simulated reply schedules, the retry policy left between | two hundred seventy and three hundred nineteen orders open. We saw no mistaken pours.",
    ),
    (
        "vary",
        1,
        "Take away some final version confirmations, and the backlog grows again. | Clarification can't replace a missing record of which order is final.",
    ),
    (
        "end",
        0,
        "So ask for a fresh answer. Check which order it belongs to, | and compare its meaning with the trusted copy. If the evidence runs out, don't pour.",
    ),
]
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--voice", type=Path)
    modes.add_argument("--preview", action="store_true")
    modes.add_argument("--render", action="store_true")
    args = parser.parse_args()
    film.CACHE.mkdir(exist_ok=True)
    if args.voice:
        film.voice(args.voice)
        raise SystemExit


txt, rect, line, dot, show, title, glass = (
    film.txt,
    film.rect,
    film.line,
    film.dot,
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
run = json.loads((ROOT / "run.json").read_text())


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


allruns = read("sensitivity")
seed = str(run["reply_seed"])
stats = {
    r["policy"]: r for r in allruns if r["seed"] == seed and r["channel"] == "jitter"
}
sweep = [r for r in read("grace") if r["seed"] == seed]
ex = next(r for r in read("ledger") if r["order"] == "466")
variability = [
    r for r in allruns if r["channel"] == "jitter" and r["policy"] == "ask_twice"
]
outage = next(
    r
    for r in allruns
    if r["policy"] == "ask_twice" and r["channel"] == "outage" and r["seed"] == seed
)
names = [
    "Vietnamese  /  Latin",
    "Vietnamese  /  Chữ Nôm",
    "Uyghur",
    "Mongolian  /  Cyrillic",
    "Mongolian",
    "Manchu",
    "Mandarin",
    "Japanese",
    "Korean",
]


def numbers(r, keys):
    return [int(r[k]) for k in keys.split()]


def check():
    assert (
        run["prior_match"]
        and run["cpu_match"]
        and run["languages"] == 7
        and len(run["forms"]) == 9
    )
    assert numbers(ex, "first second at1 at2 seal last truth") == [
        0,
        2,
        9,
        13,
        11,
        2,
        0,
    ]
    assert numbers(
        ex,
        "ask_twice_ask1 ask_twice_reply1 ask_twice_kind1 ask_twice_ask2 ask_twice_reply2 ask_twice_kind2",
    ) == [13, 18, 2, 18, 19, 0]
    assert numbers(
        ex, "trust_any_action trust_any_when ask_twice_action ask_twice_when"
    ) == [1, 18, 0, 19]
    for key, expected in {
        "hold": [1201, 2895, 0, 0, 0, 0],
        "ask_once": [429, 2999, 668, 1764, 0, 0],
        "ask_twice": [301, 3009, 786, 2136, 0, 0],
        "trust_any": [205, 2998, 668, 1764, 199, 22],
        "identity_only": [328, 2997, 668, 1764, 88, 15],
        "echo_once": [1097, 2999, 0, 1764, 0, 0],
    }.items():
        assert (
            numbers(
                stats[key],
                "unresolved correct canceled_ok questions after_cancel wrong_drink",
            )
            == expected
        )
    assert numbers(sweep[-1], "grace questions unresolved") == [8, 1454, 446]
    assert len(variability) == 16 and all(
        not any(numbers(r, "wrong_drink after_cancel false_cancel"))
        for r in variability
    )
    counts = [int(r["unresolved"]) for r in variability]
    assert (min(counts), max(counts), int(outage["unresolved"])) == (270, 319, 1256)


def mid(x, y, s, n=36, c=INK, k="b", w=690):
    txt(x, y, str(s), n, c, k, "mm", w)


def foot(s):
    rect(76, 787, 1768, 84, INK, 8)
    mid(960, 827, s, 38, WHITE, w=1695)


def hero(t, end=False):
    rect(0, 0, 1920, 900, INK)
    txt(88, 78, "NEURAL HANZI     /     QUEUE LAB     04", 31, MINT, "c")
    txt(1828, 78, "SYNTHETIC REPLAY    /    07 LANGUAGES", 28, SKY, "c", "rm")
    txt(84, 260, "Ask before" if not end else "Ask again.", 108, WHITE, "s")
    txt(84, 392, "pouring." if not end else "Then verify.", 108, MINT, "s")
    txt(
        88,
        562,
        "1,201 orders on hold." if not end else "900 more orders resolved.",
        51,
        WHITE,
    )
    txt(
        88,
        640,
        "Can a question help?" if not end else "301 still need an answer.",
        45,
        SKY,
    )
    txt(88, 794, "RAVI BAJAJ     /     CLARIFICATION UNDER DELAY", 28, MINT, "c")
    for j, (label, key) in enumerate(
        [
            ("V2   /   TRUSTED COPY", "negation"),
            (
                "V2   /   FRESH ANSWER" if end else "V2   /   RECEIVED",
                "same" if end else "request",
            ),
        ]
    ):
        y = 165 + j * 231
        rect(1002, y, 835, 205, BLUSH if j and not end else PALE, 9)
        txt(1044, y + 44, label, 27, RED if j and not end else GREEN, "c")
        show(6, key, 1340, y + 126, 580, 74)
        glass(1712, y + 102, 1.25, 1, t if j and not end else 0, False)
        if end or not j:
            line(1653, y + 160, 1771, y + 45, c=RED, w=10)
    rect(1002, 639, 835, 150, GOLD if not end else MINT, 9)
    mid(
        1419,
        712,
        "Please restate your order." if not end else "Cancellation confirmed.",
        45,
    )


def problem(step, t):
    title(
        "01  /  The backlog",
        "What was left on hold?",
        "4,096 ORDERS    /    PER WRITING FORM",
    )
    for j, (n, desc, col) in enumerate(
        [
            (1024, "Unconfirmed cancellations", GREEN),
            (177, "Unserved live orders", BLUE),
        ]
    ):
        x = 80 + j * 900
        mid(x + 421, 343, f"{n:,}", 104, col, "s")
        mid(x + 421, 458, desc, 44)
    rect(80, 540, 1760, 49, film.LINE)
    rect(80, 540, round(1500 * t), 49, GREEN)
    rect(1580, 540, round(260 * t), 49, BLUE)
    if step:
        rect(80, 645, 1760, 192, INK, 12)
        mid(960, 696, "THE AGENT ASKS", 29, GOLD, "c")
        mid(960, 766, run["prompt"], 47, WHITE, "s", 1670)
    else:
        foot("The last experiment stopped every mistaken pour in this condition.")


def trace(step, t):
    title(
        "02  /  Order 466",
        "The first answer is already out of date."
        if step >= 18
        else "A cancellation loses its negation.",
        f"TICK {step:02}    /    DEADLINE 20",
    )
    times = [9, 11, 13, 18, 19]
    starts = [8, 9, 11, 13, 18]
    cursor = starts[times.index(step)] * (1 - t) + step * t

    def xpos(x):
        return round(153 + (x - 8) * 135)

    line(153, 269, 1773, 269, c=film.LINE, w=5)
    line(153, 269, xpos(cursor), 269, c=BLUE, w=6)
    for k in range(8, 21):
        dot(xpos(k), 269, 12 if k in times else 6, BLUE if k <= cursor else FADE)
        mid(xpos(k), 309, k, 31, BLUE if k == step else FADE, "c")
    dot(xpos(cursor), 269, 19, BLUE)
    dot(xpos(cursor), 269, 9, WHITE)
    rows = [
        ("V1   /   Original request", "Please give me water."),
        ("Register seals V2", "Wait for final text."),
        ("V2   /   Text disagrees", "Ask for a fresh order."),
        ("Reply 1   /   V1", "Reject. Ask again."),
        ("Reply 2   /   V2", "Cancel. No pour."),
    ]
    for i, (a, b) in enumerate(rows):
        y = 371 + 81 * i
        past = times[i] <= step
        active = times[i] == step
        rect(76, y, 1030, 72, INK if active else WHITE if past else film.BG, 7)
        txt(101, y + 35, f"{times[i]:02}", 32, MINT if active else FADE, "c")
        if past:
            txt(193, y + 35, a, 32, WHITE if active else INK, width=461)
            txt(682, y + 35, b, 33, GOLD if active else GREEN, width=393)
        else:
            line(195, y + 35, 1062, y + 35, c=film.LINE, w=2)
    rect(1140, 371, 704, 396, WHITE, 8)
    if step == 11:
        mid(1492, 466, "FINAL VERSION", 33, FADE, "c")
        mid(1492, 581, "V2", 96, BLUE, "s")
        mid(1492, 698, "No permission to pour yet.", 37)
    elif step == 13:
        for i, (label, key) in enumerate(
            [("TRUSTED V2", "negation"), ("RECEIVED V2", "request")]
        ):
            mid(1492, 420 + i * 183, label, 29, GREEN if not i else RED, "c")
            show(6, key, 1492, 509 + i * 183, 520, 68)
    elif step >= 18:
        for i, label in enumerate(["Trust reply", "Verify reply"]):
            x = 1310 + 342 * i
            mid(x, 429, label, 35, RED if not i else GREEN)
            glass(x, 563, 1.48, 1, (t if step == 18 else 1) if not i else 0, False)
            mid(
                x,
                704,
                "Poured" if not i else ("Waiting" if step == 18 else "Cancelled"),
                33,
                RED if not i else GREEN,
            )
    else:
        show(6, "request", 1492, 521, 541, 92)
        mid(1492, 668, "Please give me water.", 42)
    foot(
        {
            9: "The agent has a request, but no final version confirmation.",
            11: "A version number says which message to check, not what to serve.",
            13: "Please restate your final order, including what you do not want.",
            18: "Stale reply: the register says V2, but the reply says V1.",
            19: "Order 466   /   V2   /   Matching refusal   /   No pour",
        }[step]
    )


def language(step, t):
    ids = [[0, 1], [2, 3], [4, 5], [6, 7, 8]][step]
    title(
        "03  /  Reply examples",
        "Different wording, same refusal.",
        "SYNTHETIC TEXT    /    NO LIVE SPEAKERS",
    )
    if step == 2:
        for k, i in enumerate(ids):
            x = 76 + 897 * k
            rect(x, 254, 870, 485, WHITE, 10)
            txt(x + 32, 370, names[i], 44, INK, "s")
            txt(x + 32, 452, ["Traditional script", "Manchu script"][k], 32, FADE)
            txt(x + 32, 576, "Read down", 31, BLUE, "c")
            for j, kind in enumerate(("negation", "same")):
                cx = x + 476 + 241 * j
                mid(cx, 310, "Original" if not j else "Reply", 31, GREEN)
                show(i, kind, cx, 524, 173, 350)
                rect(cx + 89, 352, 5, round(345 * t), GREEN)
    else:
        for x, s in [
            (94, "WRITING FORM"),
            (615, "ORIGINAL REFUSAL"),
            (1332, "FRESH ANSWER"),
        ]:
            txt(x, 266, s, 30, FADE, "c")
        h = 461 // len(ids)
        for j, i in enumerate(ids):
            y = 306 + h * j
            rect(76, y, 1768, h - 15, WHITE, 8)
            txt(99, y + h // 2 - 7, names[i], 35, INK, width=417)
            for c, kind in enumerate(("negation", "same")):
                cx = 863 + 662 * c
                show(i, kind, cx, y + h // 2 - 7, 583, 69)
                rect(cx - 276, y + h - 23, round(552 * t), 5, BLUE if c == 0 else GREEN)
    foot(
        "Meaning checked here: do not give me water. The system checks text, not speech."
    )


def results(step, t):
    title(
        "04  /  Results",
        "A second chance before the deadline.",
        "JITTER    /    4,096 ORDERS",
    )
    for x, s in [
        (101, "POLICY"),
        (569, "UNRESOLVED"),
        (1226, "QUESTIONS"),
        (1540, "BAD POURS"),
    ]:
        txt(x, 282, s, 30, FADE, "c")
    for i, (label, key) in enumerate(
        [
            ("Hold only", "hold"),
            ("Ask once", "ask_once"),
            ("Allow one retry", "ask_twice"),
        ]
    ):
        y = 340 + i * 141
        active = i == step
        rect(76, y, 1768, 123, PALE if active else WHITE, 9)
        txt(103, y + 61, label, 41, INK, width=401)
        pending, q, w, a = numbers(
            stats[key], "unresolved questions wrong_drink after_cancel"
        )
        if i > step:
            mid(903, y + 62, "Pending comparison", 31, FADE, "c")
            continue
        rect(570, y + 45, 391, 32, film.LINE)
        rect(570, y + 45, int(391 * pending / 1201 * (t if active else 1)), 32, BLUE)
        mid(1075, y + 61, f"{pending:,}", 48, BLUE, "c")
        mid(1318, y + 61, f"{q:,}", 46, INK, "c")
        mid(1619, y + 61, a + w, 48, GREEN, "c")
    foot(
        [
            "Every cancellation was corrupted. The decision deadline is still tick 20.",
            "A bad pour means the wrong drink or a pour after cancellation.",
            "The retry used 372 more questions and resolved 128 more orders.",
        ][step]
    )


def breakdown(step, t):
    title(
        "04  /  Results",
        "Of the 900 additional decisions…"
        if not step
        else "Which 301 orders still need a reply?",
        "VERIFIED REPLIES    /    ONE RETRY",
    )
    r = stats["ask_twice"]
    n, m = numbers(r, "correct canceled_ok")
    values = [1024 - m, 3072 - n] if step else [m, n - int(stats["hold"]["correct"])]
    labels = (
        ["Cancellations still open", "Live orders unserved"]
        if step
        else ["Confirmed cancellations", "Extra drinks served"]
    )
    x = 78
    for j, (value, label, col) in enumerate(zip(values, labels, [GREEN, BLUE])):
        w = round(1764 * value / sum(values))
        rect(x, 259, w - 5, 81, col)
        x += w
        cx = 505 + j * 900
        mid(cx, 510, f"{value:,}", 118, col, "s")
        mid(cx, 657, label, 49, INK, w=855)
    foot(
        "No automatic pour at the deadline."
        if step
        else "The biggest gain was confirming when not to pour."
    )


def unsafe(step, t):
    title(
        "05  /  Controls",
        "A smaller backlog can hide more mistakes.",
        "SAME DELAYS    /    ONE QUESTION",
    )
    for x, s in [
        (90, "Reply policy"),
        (835, "Open"),
        (1180, "Wrong drink"),
        (1605, "After cancel"),
    ]:
        txt(x, 271, s, 35, FADE, "b", "lm" if x == 90 else "mm")
    for i, (name, key) in enumerate(
        [
            ("Trust any readable answer", "trust_any"),
            ("Check order and version", "identity_only"),
            ("Check meaning too", "ask_once"),
            ("Resend damaged text + verify", "echo_once"),
        ]
    ):
        y = 320 + i * 110
        rect(76, y, 1768, 95, BLUSH if i == step else (PALE if i == 2 else WHITE), 9)
        txt(99, y + 47, name, 36, INK, width=623)
        for j, (x, v) in enumerate(
            zip(
                [835, 1180, 1605],
                numbers(stats[key], "unresolved wrong_drink after_cancel"),
            )
        ):
            mid(x, y + 47, f"{v:,}", 45, BLUE if j == 0 else (RED if v else GREEN), "c")
    foot(
        "The fourth row repeats the original channel error instead of asking afresh."
        if step
        else "An order marked complete can still be wrong."
    )


def grace(step, t):
    title(
        "06  /  Cost",
        "How long should the agent wait to ask?",
        "MISSING MESSAGES    /    ONE RETRY",
    )
    for x, s in [
        (83, "Grace period"),
        (555, "Questions sent"),
        (1230, "Unresolved orders"),
    ]:
        txt(x, 258, s, 33, FADE)
    for i, r in enumerate(sweep):
        g, q, u = numbers(r, "grace questions unresolved")
        y = 310 + i * 91
        focus = g == (8 if step else 4)
        rect(76, y, 1768, 78, PALE if focus else WHITE, 7)
        txt(109, y + 39, f"{g} ticks" if g else "Ask immediately", 35)
        for x, n, d, col in [(557, q, 3200, BLUE), (1228, u, 450, film.TEA)]:
            rect(x, y + 27, int(398 * n / d * (t if focus else 1)), 25, col)
            mid(x + 492, y + 40, f"{n:,}", 39, col, "c")
    foot(
        "4 to 8 ticks: 682 fewer questions, 145 more unresolved orders."
        if step
        else "A visible contradiction still triggers a question immediately."
    )


def vary(step, t):
    title(
        "07  /  Sensitivity",
        "What if the register goes quiet?"
        if step
        else "How much does reply timing matter?",
        "FIXED ORDERS    /    ONE RETRY",
    )
    if step:
        for i, (r, label) in enumerate(
            [
                (stats["ask_twice"], "Normal confirmation channel"),
                (outage, "25% chance of missing confirmation"),
            ]
        ):
            y = 261 + i * 240
            rect(76, y, 1768, 221, WHITE, 9)
            txt(109, y + 57, label, 38)
            u = int(r["unresolved"])
            rect(109, y + 132, int(1260 * u / 1300 * t), 39, BLUE if not i else RED)
            mid(1600, y + 146, f"{u:,} open", 45, INK, "c")
        foot("A missing final version leaves no trusted version to ask about.")
    else:
        txt(86, 257, "Unresolved orders per reply schedule", 37, FADE)
        for i, row in enumerate(variability):
            u = int(row["unresolved"])
            h = int(310 * u / 320 * t)
            x = 112 + i * 108
            rect(x, 684 - h, 70, h, GREEN if i == 0 else BLUE, 4)
            mid(x + 35, 652 - h, u, 30, INK, "c")
            mid(x + 35, 721, i + 1, 29, FADE, "c")
        foot(
            "16 reply schedules    /    270 to 319 open    /    No erroneous pours observed"
        )


@lru_cache(maxsize=2)
def draw(i, phase):
    film.page = Image.new("RGB", (1920, 1080), film.BG)
    film.p = ImageDraw.Draw(film.page)
    scene, step, words = film.CUES[i]
    t = phase / 24
    if scene in ("hero", "end"):
        hero(t, scene == "end")
    else:
        {
            "problem": problem,
            "trace": trace,
            "languages": language,
            "compare": results,
            "split": breakdown,
            "unsafe": unsafe,
            "grace": grace,
            "vary": vary,
        }[scene](step, t)
    rect(0, 900, 1920, 180, "#0b2525")
    for j, s in enumerate(words.split(" | ")):
        mid(960, 950 + 59 * j, s, 40, WHITE, w=1770)
    return film.page


def frame(i, t, progress):
    page = draw(i, round(24 * min(1, t * 2.8))).copy()
    ImageDraw.Draw(page).rectangle((0, 1072, round(1920 * progress), 1079), film.MINT)
    return page


if __name__ == "__main__":
    check()
    film.frame = frame
    film.encode(args.preview, "Ask before pouring")
