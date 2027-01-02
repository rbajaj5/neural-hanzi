"""Compare same-case errors with a column-shuffle control and replay archived GPU totals."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def pc1(x):
    y = x - x.mean(axis=-2, keepdims=True)
    values = np.linalg.eigvalsh(y.swapaxes(-2, -1) @ y)
    return values[..., -1] / values.sum(axis=-1)


def calculate(root):
    output = {"arms": {}, "curbs": {}}
    flags = list(csv.DictReader((root / "hits.csv").read_text().splitlines()))
    for name, p in [("independent", "ind"), ("copy", "copy"), ("transfer", "transfer")]:
        matrix = 1 - np.array(
            [[int(row[k]) for k in ["A", p + "_B", p + "_C"]] for row in flags]
        )
        rng = np.random.default_rng(6002)
        control = np.tile(matrix, (4096, 1, 1))
        for j in (1, 2):
            control[:, :, j] = rng.permuted(control[:, :, j], axis=1)
        s = pc1(control)
        output["arms"][name] = {
            "n": len(matrix),
            "errors": matrix.sum(axis=0).tolist(),
            "all_three_wrong": int(matrix.prod(axis=1).sum()),
            "expected_all_wrong_if_marginally_independent": round(
                float(matrix.mean(axis=0).prod() * len(matrix)), 3
            ),
            "covariance_PC1_pct": round(float(pc1(matrix)) * 100, 3),
            "shuffle_PC1_median_pct": round(float(np.median(s)) * 100, 3),
            "shuffle_PC1_95pct_range_pct": np.round(
                np.quantile(s, [0.025, 0.975]) * 100, 3
            ).tolist(),
            "pairwise_correlation": np.corrcoef(matrix.T).round(5).tolist(),
        }
    # The two 4-tick examples have identical counts for every pair and every marginal.
    for history in (["AB", "AC", "BC", ""], ["ABC", "A", "B", "C"]):
        x = np.array([[int(i in s) for i in "ABC"] for s in history])
        check = x.T @ x
        np.testing.assert_array_equal(check, np.eye(3) + np.ones((3, 3)))
        np.testing.assert_array_equal(np.cov(x.T, bias=True), 0.25 * np.eye(3))
        output.setdefault("same_covariance", []).append(
            dict(ticks=history, triple_ticks=int(np.prod(x, axis=1).sum()))
        )
    old = json.loads((root / "curbs.json").read_text("utf8"))
    for scenario, data in old["results"].items():
        metrics = {}
        for policy in ("zero", "queue"):
            metrics[policy] = {}
            for key in ("completed", "conflict_ticks"):
                v = data[policy][key]
                if len(v) != 128:
                    raise ValueError("archive shape")
                metrics[policy][key] = float(np.mean(v))
        output["curbs"][scenario] = metrics
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    results = calculate(a.root)
    target = a.root / "dependence.json"
    if a.write:
        target.write_bytes((json.dumps(results, indent=2) + "\n").encode())
    if results != json.loads(target.read_text("utf8")):
        raise ValueError("replay differs")
    for k, v in results["arms"].items():
        print(k, v)
    print(results["curbs"])
