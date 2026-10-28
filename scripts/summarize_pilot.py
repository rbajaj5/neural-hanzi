"""Promote only validated pilot outputs; preserve all paired observations."""
import argparse
import hashlib
import json
import shutil
import statistics
from pathlib import Path

from run_freshness_pilot import ROOT, FILES, write_json


def waiting_metrics(row, n, duration):
    grants = {e["drone"]: e["t"] for e in row["events"] if e["event"] == "GRANT"}
    finishes = [e["t"] for e in row["events"] if e["event"] == "FINISH"]
    return {
        "granted": len(grants), "never_granted": n - len(grants),
        "mean_first_grant_s": statistics.mean(grants.values()) if grants else None,
        "restricted_mean_initial_wait_s": sum(grants.get(i, duration) for i in range(n)) / n,
        "last_finish_s": max(finishes) if finishes else None,
        "all_tasks_finish_s": max(finishes) if row["completed"] == n else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "freshness_pilot_20261028")
    args = parser.parse_args()
    run = args.run.resolve()
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["status"] != "validated":
        raise ValueError("Only validated runs may be promoted")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(run / "manifest.json", out / "manifest.json")
    episodes, groups, assets = [], [], []
    paired_hashes = {}
    for case in manifest["cases"]:
        name = case["name"]
        local = run / name
        target = out / name
        evidence = local / "evidence"
        report = json.loads((evidence / "summary.json").read_text())
        validation = json.loads((evidence / "validation.json").read_text())
        if not validation["complete"]:
            raise ValueError(f"Unvalidated {name}")
        raw = evidence / "trajectories.npz"
        with raw.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != report["trajectory_sha256"]:
            raise ValueError(f"Trajectory hash mismatch: {name}")
        target.mkdir()
        for filename in (*FILES, "config.json"):
            shutil.copy2(local / filename, target / filename)
        shutil.copytree(evidence, target / "evidence", ignore=shutil.ignore_patterns("*.npz"))
        config = report["config"]
        for row in report["episodes"]:
            expected = paired_hashes.setdefault(row["seed"], row["input_sha256"])
            if expected != row["input_sha256"]:
                raise ValueError("Inputs not matched across thresholds and policies")
            episodes.append({k: v for k, v in row.items() if k != "events"} | {
                "case": name, "freshness_s": config["freshness_s"],
                **waiting_metrics(row, config["drone_count"], config["duration_s"]),
            })
        asset_name = f"{name}_trajectories.npz"
        assets.append({"case": name, "name": asset_name, "bytes": raw.stat().st_size,
                       "sha256": digest,
                       "url": f"https://github.com/rbajaj5/neural-hanzi/releases/download/freshness-pilot-2026-10-28/{asset_name}"})
        for profile in config["profiles"]:
            for policy in config["policies"]:
                rows = [r for r in episodes if r["case"] == name and r["profile"] == profile and r["policy"] == policy]
                groups.append({"case": name, "freshness_s": config["freshness_s"],
                    "profile": profile, "policy": policy, "n": len(rows),
                    "completed": [r["completed"] for r in rows],
                    "mean_completed": statistics.mean(r["completed"] for r in rows),
                    "conflict_episodes": sum(r["conflict_episode"] for r in rows),
                    "mean_restricted_initial_wait_s": statistics.mean(r["restricted_mean_initial_wait_s"] for r in rows),
                    "never_granted": [r["never_granted"] for r in rows],
                    "all_tasks_finish_s": [r["all_tasks_finish_s"] for r in rows]})
    paired = []
    for row in episodes:
        if row["policy"] == "queue_aware":
            other = next(r for r in episodes if r["case"] == row["case"] and r["seed"] == row["seed"] and r["profile"] == row["profile"] and r["policy"] == "timeout_only")
            paired.append({"case": row["case"], "profile": row["profile"], "seed": row["seed"],
                "completed_aware_minus_timeout": row["completed"] - other["completed"],
                "conflict_aware_minus_timeout": int(row["conflict_episode"]) - int(other["conflict_episode"]),
                "initial_wait_aware_minus_timeout_s": row["restricted_mean_initial_wait_s"] - other["restricted_mean_initial_wait_s"]})
    write_json(out / "comparison.json", {"label": f"Exploratory synthetic pilot; {manifest['seeds_per_cell']} seeds per cell",
        "episodes": episodes, "groups": groups, "paired_effects": paired, "assets": assets})
    lines = ["# Freshness Pilot: Calculated Results", "",
             f"Generated by `scripts/summarize_pilot.py`. {manifest['seeds_per_cell']} matched seeds per cell;",
             "not population estimates or hardware validation. Raw trajectories are release assets.", "",
             "| Max age (s) | Message condition | Coordinator | Completed per seed /16 | Conflict episodes | Mean initial wait (s) |",
             "|---:|---|---|---|---:|---:|"]
    for group in groups:
        lines.append(f"| {group['freshness_s']:.2f} | {group['profile']} | {group['policy']} | {group['completed']} | {group['conflict_episodes']}/{group['n']} | {group['mean_restricted_initial_wait_s']:.2f} |")
    lines += ["", "Initial wait starts at time zero for all agents and ends at first grant.",
              f"Never-granted tasks contribute the {config['duration_s']:g} s horizon. This is restricted initial",
              "waiting time, not total delay or an energy estimate. See `comparison.json`",
              "for per-seed outcomes and paired effects. Missing all-task finish times mean",
              "not every task completed, not zero duration.", "", "## Raw Assets", ""]
    for asset in assets:
        lines += [f"- [{asset['name']}]({asset['url']}), {asset['bytes']} bytes; SHA-256 `{asset['sha256']}`."]
    lines += ["", "Place each raw file at `<case>/evidence/trajectories.npz`, then run",
              "`python validate.py --out evidence` from that case directory in the CUDA",
              "physics environment. Downloaded files must match the hashes above.", "",
              f"All {len(episodes)} worlds have raw states; detailed message/frame logs cover only seed",
              f"{manifest['seed_start']} (six worlds per threshold). They are not all-seed message traces.", ""]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
