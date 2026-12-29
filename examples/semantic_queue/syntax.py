"""Independent phrase-category diagnostic, not a semantic check or a learner."""

import json
import re
from functools import lru_cache
from itertools import product

from cases import ALT, FORMS, ROOT, pairs


@lru_cache(None)
def reductions(seq):
    # A functor is (direction, result, argument). Enumerate all binary splits.
    if len(seq) == 1:
        return frozenset(seq)
    out = set()
    for i in range(1, len(seq)):
        for a, b in product(reductions(seq[:i]), reductions(seq[i:])):
            if isinstance(a, tuple) and a[0] == "/" and a[2] == b:
                out.add(a[1])
            if isinstance(b, tuple) and b[0] == "\\" and b[2] == a:
                out.add(b[1])
    return frozenset(out)


def lexicon(f):
    # Split simple examples where the drink changes. In suffix languages
    # keep the recipient with the noun, in prefix languages with the verb.
    tag = f["id"]
    prefix = tag in {"vi-Latn", "vi-Hani", "zh-Hans"}
    alt = ALT[tag]
    lex = {}
    for water, tea in [
        f["give"],
        f["stop"],
        alt["give"],
        alt["stop"],
        alt["short"][:2],
        alt["short"][2:],
    ]:
        x, y = water[:-1].lower(), tea[:-1].lower()
        if not prefix:
            x, y = x[::-1], y[::-1]
        # Split at the first unequal character. Use the word boundary
        # before that character for whitespace-delimited suffix languages.
        n = next(i for i, (a, b) in enumerate(zip(x, y)) if a != b)
        if tag not in {"ja-Jpan", "vi-Hani", "zh-Hans"}:
            n = x.rindex(" ", 0, n) + 1
        for item in (x, y):
            op, noun = item[:n], item[n:]
            if not prefix:
                op, noun = op[::-1], noun[::-1]
            assign = [
                (op.strip(), ("/" if prefix else "\\", "S", "N")),
                (noun.strip(), "N"),
            ]
            for phrase, cat in assign:
                assert phrase and lex.setdefault(phrase, cat) == cat
    return lex


def grammatical(text, lex):
    parts = re.split("[.。᠃᠉]", text.lower())
    if parts[-1] or len(parts) not in (2, 3):
        return False
    for part in parts[:-1]:
        clause = part.strip()
        if not any(
            "S" in reductions((lex[a], lex[b]))
            for i in range(1, len(clause))
            if (a := clause[:i].strip()) in lex and (b := clause[i:].strip()) in lex
        ):
            return False
    return True


def audit():
    # Vishnikin & Okhotin, arXiv:2505.14559, Sec. 3, Example 3
    p = "p"
    left = ("/", "p", "p")
    right = ("\\", "p", "p")
    assert reductions((("/", left, p), p, p, ("\\", right, p))) == {left, right}
    lex = {f["id"]: lexicon(f) for f in FORMS}
    rows = list(pairs())
    out = {"example_3": ["p/p", "p\\p"]}
    for kind in sorted({r["kind"] for r in rows}):
        tests = [r for r in rows if r["kind"] == kind]
        accepted = sum(grammatical(r["received"], lex[r["tag"]]) for r in tests)
        out[kind] = {"total": len(tests), "syntax_pass": accepted}
    return out


if __name__ == "__main__":
    result = audit()
    (ROOT / "syntax.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
