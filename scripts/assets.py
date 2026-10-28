"""Fetch pinned public teaching assets, or verify them without network access."""
import argparse
import hashlib
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
ASSETS = {
    "trajectories": (
        "examples/drone_fleet/evidence_v2/trajectories.npz",
        "https://github.com/rbajaj5/delay-aware-runtime-assurance-lab/releases/download/gpu-fleet-trajectories-2026-10-27/trajectories.npz",
        214042673,
        "0846d0b38669ddea5f19fde6acc8757f252e6e58ba3cd60c19c35ad310579d7c",
    ),
    "video": (
        "examples/drone_fleet/neural_hanzi/delivery/neural_hanzi_drone_landings.mp4",
        "https://github.com/rbajaj5/neural-hanzi/releases/download/lesson-01-2026-10-28/neural_hanzi_drone_landings.mp4",
        12355568,
        "23c1289a1c298741b59ed83498af8d76778e4d247440e25041516445cd6d128a",
    ),
}


def verify(path, size, expected):
    if path.stat().st_size != size:
        raise ValueError(f"Wrong byte length: {path.name}")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fetch", "verify"])
    parser.add_argument("--asset", choices=list(ASSETS))
    args = parser.parse_args()
    for name, (relative, url, size, digest) in ASSETS.items():
        if args.asset and args.asset != name:
            continue
        path = ROOT / relative
        if not path.exists():
            if args.action == "verify":
                raise FileNotFoundError(f"Missing {relative}; run assets.py fetch")
            path.parent.mkdir(parents=True, exist_ok=True)
            pending = path.with_suffix(path.suffix + ".download")
            if pending.exists():
                raise FileExistsError(f"Inspect interrupted download first: {pending}")
            request = urllib.request.Request(url, headers={"User-Agent": "Neural-Hanzi-assets/1"})
            with urllib.request.urlopen(request, timeout=120) as response, pending.open("xb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            verify(pending, size, digest)
            pending.rename(path)
        verify(path, size, digest)
        print(f"Verified {name}: {size} bytes, SHA-256 {digest}")


if __name__ == "__main__":
    main()
