"""Bounded paired CUDA experiment; never change the inherited evidence."""
import argparse
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "examples" / "drone_fleet"
FILES = ("model.py", "simulate.py", "validate.py", "test_protocol.py")
THRESHOLDS = (0.12, 0.6)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def make_configs(seed_start, seeds):
    original = json.loads((SOURCE / "config.json").read_text())
    return [{**original, "seed_start": seed_start, "seed_count": seeds,
             "freshness_s": threshold} for threshold in THRESHOLDS]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "run_outputs" / "freshness_20261028")
    parser.add_argument("--seed-start", type=int, default=48300)
    parser.add_argument("--seeds", type=int, default=2, choices=range(1, 5))
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running", "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "label": "Exploratory synthetic freshness sensitivity pilot, not preregistered",
        "seed_start": args.seed_start, "seeds_per_cell": args.seeds,
        "thresholds_s": list(THRESHOLDS), "planned_worlds": 12 * args.seeds,
        "primary_endpoints": ["conflict_episode", "completed", "unfinished"],
        "secondary_endpoints": ["separation_episode", "mean_first_grant_s", "last_finish_s"],
        "prediction": "Stricter freshness may increase waiting; improved safety is not assumed.",
        "source_hashes": {f: hashlib.sha256((SOURCE / f).read_bytes()).hexdigest() for f in FILES},
        "cases": [],
    }
    write_json(out / "manifest.json", manifest)
    started = time.perf_counter()
    try:
        for config in make_configs(args.seed_start, args.seeds):
            name = f"freshness_{round(config['freshness_s'] * 1000):04d}ms"
            case = out / name
            case.mkdir()
            for filename in FILES:
                shutil.copy2(SOURCE / filename, case / filename)
            write_json(case / "config.json", config)
            commands = [[sys.executable, "-u", "simulate.py", "--out", "evidence"],
                        [sys.executable, "-u", "validate.py", "--out", "evidence"]]
            record = {"name": name, "config": config, "status": "running",
                      "commands": [["python", *command[1:]] for command in commands]}
            manifest["cases"].append(record)
            write_json(out / "manifest.json", manifest)
            for number, command in enumerate(commands):
                print(f"Running {name}: {' '.join(command[1:])}", flush=True)
                with (case / f"step_{number}.log").open("w", encoding="utf-8") as log:
                    subprocess.run(command, cwd=case, stdout=log, stderr=subprocess.STDOUT, check=True)
            validation = json.loads((case / "evidence" / "validation.json").read_text())
            if not validation["complete"]:
                raise RuntimeError(f"Incomplete validation for {name}")
            record["status"] = "validated"
            write_json(out / "manifest.json", manifest)
            print(f"Validated {name}", flush=True)
        # Every threshold and controller must see the same exogenous tape per seed.
        by_seed = {}
        for record in manifest["cases"]:
            report = json.loads((out / record["name"] / "evidence" / "summary.json").read_text())
            for row in report["episodes"]:
                expected = by_seed.setdefault(row["seed"], row["input_sha256"])
                if expected != row["input_sha256"]:
                    raise RuntimeError("Mismatched exogenous inputs across cases")
        manifest["paired_input_hashes"] = by_seed
        manifest["status"] = "validated"
    except Exception as exc:
        manifest["status"] = "failed_or_incomplete"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        manifest["wall_s"] = time.perf_counter() - started
        write_json(out / "manifest.json", manifest)
    print(f"Completed {manifest['planned_worlds']} CUDA worlds in {manifest['wall_s']:.2f} s", flush=True)


if __name__ == "__main__":
    main()
