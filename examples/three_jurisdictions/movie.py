"""Narrated retrieval and queue study. Uses the shared Neural Hanzi renderer."""

import argparse
import csv
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "renderer", ROOT.parent / "script_queue" / "movie.py"
)
film = importlib.util.module_from_spec(spec)
spec.loader.exec_module(film)
film.ROOT = ROOT
film.CACHE = ROOT / "build"
film.NAME = "three-jurisdictions"
film.CUES = [
    (
        "hero",
        0,
        "Three agents agree on which country to search. | Is that three pieces of evidence, or one mistake delivered three times?",
    ),
    (
        "data",
        0,
        "We searched real constitutional texts from Switzerland, Germany, and the Netherlands. | We wrote the questions and selected the reference articles ourselves.",
    ),
    (
        "data",
        1,
        "Each question has three possible destinations. | The text stays identical. Only the user's intended country changes.",
    ),
    (
        "eq",
        0,
        "Take equal treatment. Search everything at once, and the Dutch article wins. | That same answer misses the Swiss and German targets.",
    ),
    (
        "eq",
        1,
        "Now ask the user which country they meant. Read across each row. | Choosing the matching column finds all three targets for this question.",
    ),
    (
        "det",
        0,
        "Try the same thing with a question about judicial review of detention. | Even after the country is clear, none of the first results match.",
    ),
    (
        "det",
        1,
        "All three reference articles came second. That's a retrieval error in our test. | Asking the country again won't fix it. Reviewing another candidate might.",
    ),
    (
        "oracle",
        0,
        "Across ninety cases, searching all countries together found twenty one targets first. | With no country signal, even a perfect pooled ranking could get at most thirty.",
    ),
    (
        "oracle",
        1,
        "Supplying the right country raised the count to fifty four. | That's a reference point, not the performance of a real clarification system.",
    ),
    (
        "queue",
        0,
        "So we simulated replies. Some were late, some unclear, | and some belonged to a different question or an older version.",
    ),
    (
        "queue",
        1,
        "In this example, two replies say Germany. | But one is stale. After the check, two current replies disagree, so we wait.",
    ),
    (
        "cube",
        0,
        "Picture a cube. Each axis is one reply, and every cell counts an ordered triple. | One slice holds the first reply fixed and shows what the other two said.",
    ),
    (
        "cube",
        1,
        "Turn the cube to look from another side. | Swapping the order of the three votes cannot change a two out of three decision.",
    ),
    (
        "cube",
        2,
        "But exchanging the first response with the last can change a single reply policy. | What stays the same depends on the rule, not just the shape of the data.",
    ),
    (
        "math",
        0,
        "Here's a separate math example. Label eight corners with zeros, ones, or twos. | A whole cube rotation keeps a number called the hyperdeterminant unchanged.",
    ),
    (
        "math",
        1,
        "Twist just one face. More than half the cubes change value, yet the histogram stays identical. | That's why we compare individual decisions, not just totals.",
    ),
    (
        "trade",
        0,
        "With independent replies, one checked response gave the wrong country about eight percent of the time. | Requiring two matching votes out of three cut that to under one percent.",
    ),
    (
        "trade",
        1,
        "That vote left about twenty three percent unresolved. | A single retry found more first choice targets, but sent more questions to the wrong country.",
    ),
    (
        "trade",
        2,
        "The vote also cost three requests every time. | Retrying only after a missing or unusable reply averaged just over one request.",
    ),
    (
        "shared",
        0,
        "Now make the replies copies of the same source. The delivery times can still differ. | Only the diagonal survives in the cube, including the cells for repeated mistakes.",
    ),
    (
        "shared",
        1,
        "The vote now gives exactly the same answers as one checked reply. | It still costs three requests. Repetition is not corroboration.",
    ),
    (
        "end",
        0,
        "The lesson for a queue aware agent is to check both identity and independence. | After routing, check the citation separately. Even the right country can yield the wrong article.",
    ),
    (
        "end",
        1,
        "These are controlled simulations, not legal advice or a field trial. | Next, test actual clarification dialogues and have local reviewers judge the citations.",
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

txt, rect, line, dot, title = film.txt, film.rect, film.line, film.dot, film.title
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


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def rows(name):
    with (ROOT / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


data = load("results")["metrics"]
blocks = load("blocks")
ranks = rows("rankings")
hist = rows("reply_tensor")
names = ["Switzerland", "Germany", "Netherlands"]
codes = ["CH", "DE", "NL"]


def check():
    assert round(data["pooled"]["top1"] * 90) == 21
    assert round(data["oracle"]["top1"] * 90) == 54
    assert [int(r["rank"]) for r in ranks[3:9]] == [2, 2, 2, 1, 1, 1]
    assert blocks["binary_axes"]["one_face_changes"] == 3504
    assert round(data["independent_triple"]["wrong_country"] * 100, 2) == 0.89
    assert data["shared_triple"]["top1"] == data["shared_bound_one"]["top1"]
    assert all(s.count(" | ") == 1 for _, _, s in film.CUES)


def mid(x, y, s, n=34, c=INK, k="b", w=1800):
    txt(x, y, s, n, c, k, "mm", w)


def note(s):
    rect(76, 781, 1768, 90, INK, 8)
    mid(960, 825, s, 36, WHITE, w=1690)


def lattice(x, y, size, t):
    # Three visible faces, drawn as tiles of an isometric diagram.
    d = size / 4
    for side, (u, v) in enumerate(
        [((1, 0.5), (-1, 0.5)), ((-1, -0.5), (0, 1)), ((1, -0.5), (0, 1))]
    ):
        for i in range(4):
            for j in range(4):

                def pt(a, b, i=i, j=j, u=u, v=v, side=side):
                    return (
                        x + d * ((i + a) * u[0] + (j + b) * v[0]),
                        y
                        + (size if side else 0)
                        + d * ((i + a) * u[1] + (j + b) * v[1]),
                    )

                color = [MINT, SKY, "#3d9e91"][side]
                if (i == j and side == 0 or (i == 0 and side > 0)) and j <= t * 3:
                    color = GOLD
                film.p.polygon(
                    [
                        pt(0.025, 0.025),
                        pt(0.975, 0.025),
                        pt(0.975, 0.975),
                        pt(0.025, 0.975),
                    ],
                    fill=color,
                )


def dark(end, step, t):
    rect(0, 0, 1920, 900, INK)
    txt(
        80,
        72,
        "NEURAL HANZI    /    RETRIEVAL LAB                                     03   COUNTRIES",
        30,
        MINT,
        "c",
    )
    lattice(1490, 118, 306, t)
    if not end:
        txt(78, 253, "Three replies.", 99, WHITE, "s")
        txt(78, 395, "One mistake?", 99, MINT, "s")
        txt(84, 562, "When should an agent ask again?", 52, WHITE)
        txt(84, 662, "Real constitutions   /   Simulated replies", 37, SKY)
        txt(84, 812, "RAVI BAJAJ     +     QUEUE-AWARE RETRIEVAL", 29, GOLD, "c")
    else:
        txt(78, 230, "What can we trust?", 86, WHITE, "s")
        items = (
            [
                "Bind the reply to the request.",
                "Check for a shared source.",
                "Review the article separately.",
            ]
            if not step
            else [
                "Collect independent dialogues.",
                "Ask local reviewers to score hits.",
                "Measure the cost of abstaining.",
            ]
        )
        for j, s in enumerate(items):
            txt(84, 404 + 109 * j, f"0{j + 1}", 42, GOLD, "c")
            txt(174, 404 + 109 * j, s, 51, MINT if j == step else WHITE, width=996)
        txt(
            83,
            808,
            "Exploratory simulation   /   Not legal advice or a field trial",
            35,
            SKY,
        )
    mid(1490, 809, "REPLY   1   /   2   /   3", 29, GOLD, "c")


def sources(step, t):
    title(
        "01   /   Collections",
        "One question, three possible jurisdictions",
        "MULTILINGUAL E5   /   CUDA",
    )
    txt(
        80,
        288,
        "Which article covers equal treatment and discrimination?",
        49,
        GREEN,
        "s",
    )
    for j, (name, num, origin) in enumerate(
        zip(
            names,
            [32, 26, 23],
            [
                "Kaggle  /  Federal Constitution",
                "Federal Ministry  /  Basic Law",
                "Overheid.nl  /  Constitution",
            ],
        )
    ):
        x = 77 + 598 * j
        rect(x, 381, 568, 323, WHITE, 7)
        txt(x + 32, 441, codes[j] + "    " + name, 43, INK)
        txt(x + 32, 502, origin, 29, FADE)
        rect(x + 32, 565, 500, 25, PALE)
        rect(x + 32, 565, round(500 * t * num / 32), 25, [GREEN, BLUE, GOLD][j])
        txt(
            x + 32,
            646,
            f"{num} articles" if not step else f"30 targets   /   {codes[j]}",
            39,
            GREEN,
        )
    note(
        "15 topics   x   2 English phrasings   x   3 intended countries   =   90 cases"
        if step
        else "81 articles   /   92 passages   /   Study prompts and labels by the project, not a legal benchmark"
    )


def slice_table(scene, step, t):
    iseq = scene == "eq"
    batch = ranks[6:9] if iseq else ranks[3:6]
    title(
        "02   /   Retrieval tensor",
        "Equal treatment" if iseq else "Judicial review of detention",
        "QUESTION   x   INTENDED   x   SEARCHED",
    )
    txt(
        80,
        263,
        rows("tasks")[1 if iseq else 0]["plain" if iseq else "scenario"],
        36,
        GREEN,
        "r",
        width=1740,
    )
    txt(82, 364, "Intended country", 32, FADE)
    txt(460, 364, "Target", 32, FADE)
    for j, r in enumerate(batch):
        mid(839 + 398 * j, 364, "Search " + r["country"], 32, BLUE)
    for i, r in enumerate(batch):
        y = 413 + i * 110
        txt(82, y + 48, names[i], 40)
        txt(459, y + 48, r["target"], 38, INK, "c")
        for j, p in enumerate(batch):
            active = (
                i == j if step or not iseq else p["predicted"] == r["pooled"]
            ) and i <= 3 * t
            hit = r["target"] == p["predicted"]
            rect(
                651 + 398 * j,
                y,
                377,
                94,
                (GREEN if hit else RED) if active else WHITE,
                6,
            )
            word = "Rank 2" if not iseq and step and i == j else p["predicted"]
            mid(839 + 398 * j, y + 46, word, 40, WHITE if active else FADE, "c")
    note(
        (
            "Matched country: three first-place hits."
            if step
            else "Pooled winner: NL:1 for every user. Only the Dutch target matches."
        )
        if iseq
        else (
            "Reviewing two results would surface each target. It would not validate either answer."
            if step
            else "Red marks a missed reference article, even in the intended collection."
        )
    )


def overall(step, t):
    title(
        "03   /   Reference points",
        "What does knowing the country buy us?",
        "90 DESIGNATED TARGETS",
    )
    for i, (key, s) in enumerate(
        [("pooled", "One pooled search"), ("oracle", "Correct country supplied")]
    ):
        y = 334 + i * 214
        txt(82, y, s, 44)
        txt(
            84,
            y + 59,
            ["No country information", "Oracle routing, not a user study"][i],
            30,
            FADE,
        )
        n = round(90 * data[key]["top1"])
        for a in range(90):
            rect(
                727 + (a % 30) * 31,
                y - 36 + (a // 30) * 42,
                25,
                34,
                (
                    [BLUE, GREEN][i]
                    if a < n * (1 if i < step else t) and i <= step
                    else film.LINE
                ),
                3,
            )
        mid(1754, y + 21, f"{n}/90" if i <= step else "?", 45, INK, "c")
    note(
        "36 targets still missed after routing.   /   Each colored tile is a top-one match."
        if step
        else "Identical question, three different targets: pooled top-one cannot exceed 30 of 90."
    )


def queue(step, t):
    title(
        "04   /   Runtime check",
        "Does this reply belong to this question?",
        "ILLUSTRATIVE TRACE",
    )
    txt(
        79,
        284,
        "Request 42    /    Current version 2    /    Which country?",
        46,
        GREEN,
        "s",
    )
    for i, (s, v) in enumerate([("Germany", 1), ("Germany", 2), ("Switzerland", 2)]):
        x = 76 + i * 599
        stale = step and v == 1
        rect(x, 376, 571, 320, WHITE, 8)
        txt(x + 36, 433, f"REPLY {i + 1}  /  ID 42  /  V{v}", 30, FADE, "c", width=500)
        txt(x + 36, 530, s, 52, INK)
        if t * 3 >= i:
            rect(x + 30, 598, 511, 67, RED if stale else GREEN if step else BLUE, 5)
            mid(
                x + 286,
                631,
                ("Reject old version" if stale else "Current vote")
                if step
                else "Country readable",
                32,
                WHITE,
            )
    note(
        "Two current replies disagree. No majority: leave this question unresolved."
        if step
        else "Simulated messages can be missing, stale, misdirected or wrong."
    )


def matrix(shared, step, t):
    model = "shared" if shared else "independent"
    info = blocks["reply_order"][model]
    title(
        "05   /   Reply cube",
        "Three copies of the same source"
        if shared
        else "What if we change the order of replies?",
        "SWISS TARGETS   /   COUNTS",
    )
    keys = ["none", *codes]
    fields = ["first", "second", "third"]
    if step and not shared:
        fields.reverse()
    fixed = "DE" if shared else "CH"
    values = {
        (r[fields[1]], r[fields[2]]): int(r["count"])
        for r in hist
        if r["model"] == model and r["intended"] == "CH" and r[fields[0]] == fixed
    }
    txt(87, 267, f"Fix the {fields[0]} reply at {fixed}.", 41, INK)
    mid(586, 344, fields[2].upper() + " REPLY", 28, FADE, "c")
    for i, a in enumerate(keys):
        mid(316 + i * 179, 400, a, 30, FADE, "c")
        txt(85, 467 + i * 81, a, 34, INK, "c")
        for j, b in enumerate(keys):
            n = values[a, b]
            rect(
                231 + j * 179,
                431 + i * 81,
                170,
                71,
                (RED if shared else GREEN if n > 200 else BLUE)
                if n and i <= 4 * t
                else WHITE,
                4,
            )
            mid(
                316 + j * 179,
                466 + i * 81,
                str(n),
                35,
                WHITE if n and i <= 4 * t else FADE,
                "c",
            )
    rect(1030, 248, 809, 497, INK, 8)
    if shared:
        msg = [
            ("Cells with data", f"{info['occupied_out_of_192']} / 192"),
            ("Three copies, wrong country", f"{values['DE', 'DE']} Swiss cases"),
        ]
    elif step == 0:
        msg = [
            ("Each reply has four states", "none, CH, DE, NL"),
            ("Cells per country", "4 x 4 x 4 = 64"),
        ]
    else:
        msg = [
            ("Changed majority votes", "0 / 23,040"),
            ("Changed single replies", f"{info['first_vs_last_changed']:,} / 23,040"),
        ]
    for i, (k, v) in enumerate(msg):
        txt(1082, 332 + 226 * i, k, 36, SKY)
        txt(1081, 432 + i * 226, v, 63, MINT if not i else GOLD, "s", width=715)
    note(
        "Only identical triples occur. A wrong answer can be unanimous."
        if shared
        else (
            "Swap replies one and three. Keep the same cases and compare decisions."
            if step
            else "Rows: second reply.    Columns: third reply.    None: no usable vote."
        )
    )


def algebra(step, t):
    a = blocks["binary_axes"]
    title(
        "INTERLUDE   /   Exact arithmetic",
        "Turn the cube or twist one face?",
        "2 x 2 x 2    /    MODULO 3",
    )
    txt(
        80,
        265,
        "Eight corners, three possible labels each. Test every assignment.",
        40,
        FADE,
    )
    for j, s in enumerate(["Whole cube", "One face"]):
        x = 80 + j * 864
        rect(x, 337, 820, 386, INK, 7)
        txt(x + 41, 403, s, 51, WHITE, "s")
        txt(x + 41, 486, ["All 48 axis symmetries", "Quarter turn"][j], 36, SKY)
        txt(
            x + 41,
            605,
            [
                "0 changed",
                f"{a['one_face_changes']:,} changed" if step else "What changes?",
            ][j],
            57,
            GOLD if j else MINT,
            width=455,
        )
        txt(
            x + 42,
            670,
            "out of 6,561 hyperdeterminants"
            if not j or step
            else "Turn only the left grid.",
            29,
            WHITE,
        )
        for k in range(2):
            cx = x + 555 + k * 123
            for i in range(4):
                p = i if not (step and j and not k and t > 0.5) else [1, 3, 0, 2][i]
                v = a["example"]["cube"][k][p // 2][p % 2]
                px = cx + (i % 2) * 54
                py = 488 + (i // 2) * 54
                rect(px, py, 50, 50, GOLD if v else PALE, 3)
                mid(px + 25, py + 25, str(v), 30, INK)
    note(
        "Same histogram in both tests:   0: 2,241     /     1: 3,456     /     2: 864"
        if step
        else "Separate mathematics example: the two grids show opposite slices of one tensor."
    )


def report(shared, step, t):
    title(
        "06   /   Matched replay",
        "When all three replies share a source"
        if shared
        else "Fewer wrong countries, at what cost?",
        "23,040 CASES PER POLICY",
    )
    arms = ["bound_one", "bound_retry", "triple"]
    labels = ["Check one", "Check + retry", "Vote on three"]
    keys = ["top1", "wrong_country", "unresolved", "questions", "ticks"]
    headings = ["Top 1", "Wrong country", "Unresolved", "Asks", "Ticks"]
    xx = [692, 1003, 1339, 1587, 1760]
    for x, k in zip(xx, headings):
        mid(x, 304, k, 33, FADE)
    for i, k in enumerate(arms):
        item = data[("shared_" if shared else "independent_") + k]
        y = 361 + 129 * i
        rect(79, y, 1762, 109, PALE if i == 2 else WHITE, 7)
        txt(111, y + 53, labels[i], 42)
        for j, key in enumerate(keys):
            show = 1 if not step else 0 if step == 1 else 3
            active = (j == show or (step == 1 and j == 2)) and t * 3 >= i
            x = xx[j]
            if active:
                w = [231, 285, 257, 141, 141][j]
                rect(x - w // 2, y + 12, w, 85, BLUE if i < 2 else GREEN, 5)
            mid(
                x,
                y + 54,
                format(item[key], ".2%" if j < 3 else ".2f"),
                41,
                WHITE if active else INK,
                "c",
            )
    note(
        "Voting and checking one give identical outcomes. The votes are copies."
        if shared
        else [
            "Independent replies   /   Wrong-country rates include every case, even abstentions.",
            "Top 1: designated article ranked first. Correct country with another article is a separate miss.",
            "Mean requests and simulated waiting ticks per case. Ticks are not GPU time.",
        ][step]
    )


@lru_cache(maxsize=2)
def draw(i, phase):
    film.page = Image.new("RGB", (1920, 1080), film.BG)
    film.p = ImageDraw.Draw(film.page)
    scene, step, words = film.CUES[i]
    t = phase / 20
    if scene in ("hero", "end"):
        dark(scene == "end", step, t)
    elif scene in ("det", "eq"):
        slice_table(scene, step, t)
    elif scene == "cube" or (scene == "shared" and not step):
        matrix(scene == "shared", step, t)
    elif scene in ("trade", "shared"):
        report(scene == "shared", step, t)
    else:
        {"data": sources, "oracle": overall, "queue": queue, "math": algebra}[scene](
            step, t
        )
    rect(0, 900, 1920, 180, "#0b2525")
    for j, s in enumerate(words.split(" | ")):
        mid(960, 950 + 59 * j, s, 40, WHITE, w=1770)
    return film.page


def frame(i, t, progress):
    page = draw(i, round(20 * min(1, t * 2))).copy()
    ImageDraw.Draw(page).rectangle((0, 1072, round(1920 * progress), 1079), film.MINT)
    return page


if __name__ == "__main__":
    check()
    film.frame = frame
    film.encode(args.preview, "Three replies, one mistake?")
