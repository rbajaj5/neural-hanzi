"""Narrated scorecard using the shared Neural Hanzi renderer."""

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
film.NAME = "which-jurisdiction"
film.CUES = [
    (
        "hero",
        0,
        "Should a legal search agent ask which country's law applies? | In this experiment, one extra correct citation almost fooled us.",
    ),
    (
        "setup",
        0,
        "We used the actual Kaggle data for Swiss legal retrieval. | The questions and reference citations are real benchmark data. The replies are simulated.",
    ),
    (
        "setup",
        1,
        "Here's the catch. The task already tells us to search Swiss law. | A document written in German doesn't make it German law.",
    ),
    (
        "pipeline",
        0,
        "Our Swiss retrieval agents break each question into searches. | They retrieve similar training questions and vote for the citations those questions used.",
    ),
    (
        "pipeline",
        1,
        "We tested word matching and a hybrid that also compares neural embeddings. | Both run the ranking on the GPU. Neither searches beyond the training citations.",
    ),
    (
        "ceiling",
        0,
        "That matters. Of the two hundred fifty one reference entries in validation, | only fifty one even appear in the training answers.",
    ),
    (
        "ceiling",
        1,
        "We measure exact citation overlap with F one, balancing precision and recall. | Each question gets one vote in the average. An unanswered question scores zero.",
    ),
    (
        "val",
        0,
        "Start with ten validation questions. | The hybrid retrieved three correct citation entries without adding a country label.",
    ),
    (
        "val",
        1,
        "Add Switzerland and it finds four. | That looks like an improvement. But the entire gain comes from question six.",
    ),
    (
        "val",
        2,
        "Now try the wrong country names. Germany and the Netherlands get the same score. | We changed the wording, but we never switched out the Swiss collection.",
    ),
    (
        "fold",
        0,
        "So we ran a larger check. Every training question took a turn outside the index, | scored against citations retrieved from the other four folds.",
    ),
    (
        "fold",
        1,
        "The hybrid score slipped slightly with Switzerland in the query. | The word matching score barely moved in the opposite direction.",
    ),
    (
        "pairs",
        0,
        "Look at the hybrid results one question at a time. | Twenty seven scores improved. Forty seven fell. Over a thousand stayed the same.",
    ),
    (
        "queue",
        0,
        "What if an agent actually waits for an answer? | We simulated delayed replies, silence, old messages, and answers meant for a different question.",
    ),
    (
        "queue",
        1,
        "First check that the answer belongs to this request and version. | Then check the country against the collection. A mismatch means we can't proceed.",
    ),
    (
        "coverage",
        0,
        "With one verified question, the agent produced a citation list for about sixty eight percent of requests. | The rest got no answer.",
    ),
    (
        "coverage",
        1,
        "One retry raised that to almost eighty seven percent. | That's a recovery in coverage. It doesn't mean the citations are more accurate.",
    ),
    (
        "cost",
        0,
        "Now count every question, including the ones left open. | The retry still scores below using the Swiss label immediately.",
    ),
    (
        "cost",
        1,
        "We can fall back to the known country when a reply fails. | That ties the automatic label, but adds more than five ticks of waiting on average.",
    ),
    (
        "end",
        0,
        "So on this benchmark, use the scope you already know. | We found no advantage to asking the user for that same information.",
    ),
    (
        "end",
        1,
        "The next test needs genuinely ambiguous questions, more than one legal collection, | and verified citations for each. Then a clarification could change where the agent searches.",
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


txt, rect, line, dot, midtitle = film.txt, film.rect, film.line, film.dot, film.title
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
PINK = "#fbe4db"
data = json.loads((ROOT / "results.json").read_text())
audit = json.loads((ROOT / "data_audit.json").read_text())
hyb = data["cv_hybrid"]
lex = data["cv_tfidf"]
val = data["val_hybrid"]
a = hyb["arms"]


def check():
    assert audit["train"]["rows"] == 1139 and audit["val"]["rows"] == 10
    assert val["hits"] == {"raw": 3, "CH": 4, "DE": 4, "NL": 4}
    assert val["reachable"] == 51 and val["gold"] == 251
    assert len({val["mean_f1"][k] for k in ("CH", "DE", "NL")}) == 1
    assert [hyb[k] for k in ["improved", "worse", "tied"]] == [27, 47, 1065]
    assert hyb["delta"] < 0 < lex["delta"]
    assert round(100 * a["verified_once"]["coverage"]) == 68
    assert round(100 * a["verified_retry"]["coverage"]) == 87
    assert a["verified_retry"]["f1"] < a["context_CH"]["f1"]
    assert (
        a["context_CH"]["f1"] == a["fallback_CH"]["f1"]
        and a["fallback_CH"]["ticks"] > 5
    )
    with (ROOT / "counts.csv").open() as f:
        rows = {
            (r["scope"], int(r["row"])): r
            for r in csv.DictReader(f)
            if r["backend"] == "hybrid" and r["split"] == "val"
        }
    assert [
        i for i in range(10) if rows["raw", i]["hits"] != rows["CH", i]["hits"]
    ] == [5]


def mid(x, y, s, n=36, c=INK, k="b", w=730):
    txt(x, y, str(s), n, c, k, "mm", w)


def foot(s):
    rect(76, 783, 1768, 84, INK, 9)
    mid(960, 824, s, 37, WHITE, "b", 1690)


def sheet(x, y, w, h, t, accent):
    rect(x + 28, y + 22, w, h, accent, 10)
    rect(x, y, w, h, WHITE, 10)
    rect(x + 44, y + 50, 148, 32, accent)
    for i in range(7):
        rect(
            x + 45,
            y + 134 + 52 * i,
            int((w - 91) * (0.73 if i in (2, 6) else 1)),
            14,
            film.LINE,
        )
    rect(x + 45, y + 238, int((w - 91) * t * 0.73), 14, BLUE)


def hero(t):
    rect(0, 0, 1920, 900, INK)
    txt(88, 77, "NEURAL HANZI     /     QUEUE LAB     05", 31, MINT, "c")
    txt(1830, 77, "SWISS LEGAL RETRIEVAL     /     KAGGLE", 27, SKY, "c", "rm")
    txt(80, 279, "Which", 105, WHITE, "s")
    txt(80, 410, "jurisdiction?", 105, MINT, "s")
    txt(88, 572, "Does asking help an agent", 50, WHITE)
    txt(88, 640, "find better citations?", 50, WHITE)
    txt(88, 793, "RAVI BAJAJ     /     GPU EXPERIMENT", 29, SKY, "c")
    sheet(1190, 182, 510, 542, t, MINT)
    rect(1050, 603, 732, 139, GOLD, 10)
    mid(1416, 672, "Switzerland?", 61, INK, "s")


def setup(step, t):
    midtitle(
        "01  /  Data",
        "Which legal system is in the index?"
        if step
        else "Real questions, simulated replies.",
        "NO LEADERBOARD SUBMISSION",
    )
    for i, (n, what, detail) in enumerate(
        [
            (1139, "Training questions", "Five-fold cross-validation"),
            (10, "Validation questions", "Separate labeled split"),
            (40, "Test questions", "Not scored"),
        ]
    ):
        x = 77 + i * 594
        rect(x, 263, 573, 431, PALE if i == step else WHITE, 8)
        mid(x + 286, 378, f"{n:,}", 94, GREEN if i < 2 else FADE, "s")
        mid(x + 286, 534, what, 40, INK, w=534)
        mid(x + 286, 618, detail, 33, FADE, w=523)
        rect(x, 691, int(573 * t), 6, GREEN)
    foot(
        "A language is not a jurisdiction. This collection covers Swiss law."
        if step
        else "Kaggle    /    LLM Agentic Legal Information Retrieval"
    )


def stages(scene, step, t):
    legal = scene == "pipeline"
    midtitle(
        "02  /  Retrieval" if legal else "05  /  Clarification",
        "How the agent retrieves citations"
        if legal
        else "Can we trust a reply in the queue?",
        "CUDA    /    RTX 5070 Ti LAPTOP" if legal else "256 SIMULATED REPLY SCHEDULES",
    )
    rows = (
        [
            ("01", "Rewrite", "Swiss RAG agents", "Split and rephrase"),
            ("02", "Retrieve", "20 nearest questions", "Training fold only"),
            ("03", "Vote", "Weight by similarity", "Up to 30 citations"),
        ]
        if legal
        else [
            ("01", "Request", "Ask which jurisdiction", "Wait for a reply"),
            ("02", "Verify", "Request ID + version", "Swiss scope required"),
            ("03", "Decide", "Search or retry once", "Stop at 12 ticks"),
        ]
    )
    for i, (n, heading, sub, small) in enumerate(rows):
        x = 78 + 607 * i
        rect(x, 263, 550, 425, INK if i == step else WHITE, 9)
        ink = WHITE if i == step else INK
        txt(x + 35, 337, n, 39, MINT if i == step else BLUE, "c")
        txt(x + 35, 431, heading, 61, ink, "s", width=477)
        txt(x + 35, 537, sub, 36, ink, width=483)
        txt(x + 35, 607, small, 33, SKY if i == step else FADE, width=480)
        if i != 2:
            line(x + 551, 478, x + 551 + round(t * 55), 478, c=GREEN, w=7)
    foot(
        (
            [
                "Citation candidates come from training answers, not a full-text index.",
                "Word matching: TF-IDF     /     Hybrid: 50% TF-IDF + 50% MiniLM",
            ]
            if legal
            else [
                "Replies may be late, absent, stale, misdirected or contradictory.",
                "A valid reply must match the current request and the known Swiss collection.",
            ]
        )[step]
    )


def ceiling(step, t):
    midtitle(
        "02  /  Retrieval",
        "How much can this index find?" if not step else "What earns a point?",
        "VALIDATION    /    10 QUESTIONS",
    )
    if not step:
        for i in range(251):
            x = 106 + i % 32 * 53
            y = 277 + i // 32 * 46
            rect(x, y, 40, 32, GREEN if i < round(51 * t) else film.LINE, 4)
        txt(105, 703, "51 in training answers", 42, GREEN)
        txt(772, 703, "200 unavailable to this retriever", 42, FADE)
        foot("One mark per reference entry. Only 51 of 251 are reachable.")
    else:
        rect(76, 265, 1768, 430, WHITE, 8)
        mid(960, 354, "Citation F1 for one question", 44, GREEN)
        mid(960, 463, "2 × exact matches", 52, INK, "s")
        line(359, 515, 1561, 515, c=GREEN, w=5)
        mid(960, 587, "predicted citations + reference citations", 47, INK, "s", 1509)
        foot("Macro F1 averages over all questions, including those left unanswered.")


def validation(step, t):
    midtitle(
        "03  /  Validation",
        "The extra hit survives the wrong label."
        if step == 2
        else "Does a country label help?",
        "HYBRID    /    10 QUESTIONS",
    )
    for x, s in [
        (104, "QUERY LABEL"),
        (688, "CORRECT CITATION ENTRIES"),
        (1506, "MACRO F1"),
    ]:
        txt(x, 266, s, 29, FADE, "c")
    for j, (k, name) in enumerate(
        zip(
            ["raw", "CH", "DE", "NL"],
            ["No added label", "Switzerland", "Germany", "Netherlands"],
        )
    ):
        y = 316 + 109 * j
        if j > step and step < 2:
            line(76, y + 85, 1844, y + 85, c=film.LINE, w=2)
            continue
        rect(76, y, 1768, 93, PALE if j == 1 else (WHITE if j == 0 else PINK), 8)
        txt(106, y + 45, name, 40)
        for n in range(val["hits"][k]):
            rect(690 + n * 126, y + 27, 110, 38, GREEN if j < 2 else film.TEA, 4)
        mid(1251, y + 45, val["hits"][k], 41)
        mid(1590, y + 45, f"{val['mean_f1'][k]:.5f}", 43, BLUE, "c")
    foot(
        [
            "Three matches across all ten questions. Scores are low.",
            "Only question 6 improved: one extra matching citation.",
            "Same Swiss index for every label. No German or Dutch cases were added.",
        ][step]
    )


def folds(step, t):
    midtitle(
        "04  /  Cross-validation",
        "One fold out, four folds in."
        if not step
        else "The two retrievers move in opposite directions.",
        "1,139 TRAINING QUESTIONS",
    )
    if not step:
        for row in range(5):
            txt(93, 302 + 91 * row, f"Run {row + 1}", 34, FADE, "c")
            for col in range(5):
                x = 292 + 307 * col
                rect(x, 267 + 91 * row, 292, 73, INK if row == col else PALE, 7)
                mid(
                    x + 146,
                    302 + 91 * row,
                    "Score" if row == col else "Index",
                    32,
                    MINT if row == col else GREEN,
                )
        foot("Each training question is scored once, outside its retrieval index.")
    else:
        for x, s in [
            (97, "METHOD"),
            (680, "AS IS"),
            (1100, "SWISS LABEL"),
            (1520, "CHANGE"),
        ]:
            txt(x, 287, s, 33, FADE, "c")
        for i, (title, r) in enumerate([("Hybrid", hyb), ("TF-IDF", lex)]):
            y = 350 + i * 175
            rect(76, y, 1768, 159, WHITE, 8)
            txt(98, y + 79, title, 47)
            for x, k in [(735, "raw"), (1207, "CH")]:
                mid(x, y + 79, f"{r['mean_f1'][k]:.5f}", 50, INK, "c")
            mid(1597, y + 79, f"{r['delta']:+.5f}", 49, GREEN if i else RED, "c")
        foot(
            "Mean exact citation F1, on a scale from zero to one. Both changes are small."
        )


def pairs(t):
    midtitle(
        "04  /  Cross-validation",
        "Most questions did not change score.",
        "HYBRID    /    SWISS LABEL VS. AS IS",
    )
    for i in range(1139):
        x = 99 + (i % 57) * 30
        y = 248 + (i // 57) * 20
        rect(x, y, 25, 15, GREEN if i < 27 else (RED if i < 74 else film.LINE), 2)
    for i, (s, c) in enumerate(
        [("27 improved", GREEN), ("47 declined", RED), ("1,065 tied", FADE)]
    ):
        mid(341 + i * 606, 713, s, 43, c)
    foot("Each mark is one held-out question, grouped by the change in F1.")


def coverage(step, t):
    midtitle(
        "05  /  Clarification",
        "Retrying recovers answers.",
        "HYBRID    /    CROSS-VALIDATION",
    )
    for j, (k, label) in enumerate(
        [("verified_once", "Ask once"), ("verified_retry", "Allow one retry")]
    ):
        r = a[k]
        y = 277 + j * 226
        rect(76, y, 1768, 208, PALE if step == j else WHITE, 8)
        txt(112, y + 57, label, 44)
        rect(112, y + 123, 1310, 34, film.LINE)
        rect(
            112, y + 123, int(1310 * r["coverage"] * (t if j == step else 1)), 34, GREEN
        )
        mid(1626, y + 101, f"{100 * r['coverage']:.1f}%", 63, GREEN, "c")
    foot("Coverage = share of requests that received a citation list, correct or not.")


def cost(step, t):
    midtitle(
        "05  /  Clarification",
        "Waiting for a known answer costs time.",
        "HYBRID    /    256 REPLY SCHEDULES",
    )
    for x, s in [
        (106, "POLICY"),
        (870, "MACRO F1"),
        (1272, "QUESTIONS"),
        (1580, "TICKS"),
    ]:
        txt(x, 267, s, 30, FADE, "c")
    for i, (name, k) in enumerate(
        [
            ("Supply Swiss scope", "context_CH"),
            ("Verified reply", "verified_once"),
            ("One retry", "verified_retry"),
            ("Retry + Swiss fallback", "fallback_CH"),
        ]
    ):
        y = 315 + i * 109
        rect(76, y, 1768, 96, PALE if i in (0, step + 2) else WHITE, 9)
        txt(101, y + 49, name, 40)
        for col, metric in enumerate(["f1", "questions", "ticks"]):
            mid(
                [946, 1359, 1637][col],
                y + 49,
                f"{a[k][metric]:.5f}" if col == 0 else f"{a[k][metric]:.2f}",
                43,
                BLUE if not col else INK,
                "c",
            )
    foot(
        "Questions and ticks are averages per request. Ticks are simulated, not wall time."
    )


def conclusion(step, t):
    rect(0, 0, 1920, 900, INK)
    txt(85, 81, "NEURAL HANZI    /    TAKEAWAY", 30, MINT, "c")
    txt(
        80,
        249,
        "Ask when the answer" if step else "Use the scope",
        80,
        WHITE,
        "s",
        width=1120,
    )
    txt(
        80,
        364,
        "can change the search." if step else "you already have.",
        80,
        MINT,
        "s",
        width=1130,
    )
    for i, s in enumerate(
        [
            "Ambiguous questions",
            "Multiple legal collections",
            "Verified citations for each",
        ]
        if step
        else [
            "Adding a label changed rankings.",
            "Asking added no new information.",
            "Retries improved coverage.",
        ]
    ):
        txt(84, 528 + i * 92, f"0{i + 1}", 37, GOLD, "c")
        txt(169, 528 + i * 92, s, 44, WHITE, width=967)
    sheet(1257, 188, 470, 540, t, SKY)
    rect(1183, 642, 649, 114, GOLD, 8)
    mid(1507, 696, "Next study" if step else "Swiss collection only", 42)


@lru_cache(maxsize=2)
def draw(i, phase):
    film.page = Image.new("RGB", (1920, 1080), film.BG)
    film.p = ImageDraw.Draw(film.page)
    scene, step, words = film.CUES[i]
    t = phase / 20
    if scene == "hero":
        hero(t)
    elif scene in ("queue", "pipeline"):
        stages(scene, step, t)
    elif scene == "pairs":
        pairs(t)
    else:
        {
            "setup": setup,
            "ceiling": ceiling,
            "val": validation,
            "fold": folds,
            "coverage": coverage,
            "cost": cost,
            "end": conclusion,
        }[scene](step, t)
    rect(0, 900, 1920, 180, "#0b2525")
    for j, s in enumerate(words.split(" | ")):
        mid(960, 950 + 59 * j, s, 40, WHITE, w=1770)
    return film.page


def frame(i, t, progress):
    page = draw(i, round(20 * min(1, t * 3))).copy()
    ImageDraw.Draw(page).rectangle((0, 1072, round(1920 * progress), 1079), film.MINT)
    return page


if __name__ == "__main__":
    check()
    film.frame = frame
    film.encode(args.preview, "Which jurisdiction?")
