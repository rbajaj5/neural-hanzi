"""Paired messages, labels used for evaluation only. Inputs are synthetic."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "script_queue"))
import experiment as base

ALT = json.loads((ROOT / "variants.json").read_text(encoding="utf8"))
FORMS = base.FORMS


def join(f, a, b):
    return a + ("" if f["id"] in {"zh-Hans", "vi-Hani", "ja-Jpan"} else " ") + b


def pairs():
    for f in FORMS:
        variant = ALT[f["id"]]
        for j in range(6):
            i = j % 2
            src = base.sentence(f, j)
            other = 1 - i
            simple = j < 4
            alt = variant["give" if j < 2 else "stop"][i]
            if not simple:
                alt = join(f, alt, variant["give"][other])
            cases = [
                ("intact", src, True),
                ("rephrase", alt, True),
                ("swap_drink", base.sentence(f, j ^ 1), False),
            ]
            if simple:
                cases.append(("implicit_me", variant["short"][j], True))
            if j < 2:
                cases.append(("add_negation", f["stop"][i], False))
            elif j < 4:
                cases.extend(
                    [
                        ("drop_negation", f["give"][i], False),
                        ("flip_rephrased", variant["give"][i], False),
                    ]
                )
            else:
                cases.extend(
                    [
                        (
                            "drop_negation",
                            join(f, f["give"][i], f["give"][other]),
                            False,
                        ),
                        (
                            "reverse_clauses",
                            join(f, f["give"][other], f["stop"][i]),
                            True,
                        ),
                        ("lose_clause", f["give"][other], False),
                    ]
                )
            for kind, received, valid in cases:
                yield {
                    "tag": f["id"],
                    "language": f["name"],
                    "source_id": j,
                    "kind": kind,
                    "source": src,
                    "received": received,
                    "equivalent": int(valid),
                }
