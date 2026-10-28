"""Collect local finished project videos for offline viewing; no downloads.

Sources remain untouched. Content-addressed filenames prevent accidental
overwrites and repeated runs do not duplicate identical videos.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
SOURCES = (
    ROOT / "examples",
    WORK / "delay-aware-runtime-assurance-lab" / "experiments",
    WORK / "delay-aware-runtime-assurance-lab" / "artifacts",
    WORK / "humanoid-gardening-queues",
    WORK / "humanoid-laundry-queues",
)
SKIP_DIRS = {"build", ".git", "__pycache__", ".warp-cache", "node_modules"}


def candidates(folder):
    for directory, subdirs, filenames in os.walk(folder):
        subdirs[:] = [name for name in subdirs if name.lower() not in SKIP_DIRS and not name.startswith(".venv")]
        for filename in filenames:
            if filename.lower().endswith(".mp4"):
                yield Path(directory) / filename


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def is_finished(path):
    parts = {part.lower() for part in path.parts}
    return not (parts & {"build", ".git", "__pycache__"}) and "silent" not in path.stem.lower()


def copy_verified(source, destination, digest):
    if destination.exists():
        if sha256(destination) != digest:
            raise FileExistsError(f"Different existing file; not overwritten: {destination.name}")
        return
    pending = destination.with_suffix(destination.suffix + ".partial")
    if pending.exists():
        raise FileExistsError(f"Inspect interrupted copy first: {pending.name}")
    # Copy exclusively so a rerun never overwrites another process's work.
    with source.open("rb") as incoming, pending.open("xb") as output:
        shutil.copyfileobj(incoming, output, 1024 * 1024)
    if sha256(pending) != digest:
        raise ValueError(f"Copy failed checksum: {source.name}")
    pending.rename(destination)


def collect(dry_run=False):
    out = ROOT / "videos"
    by_hash = {}
    excluded = 0
    for folder in SOURCES:
        if not folder.exists():
            continue
        for source in sorted(candidates(folder)):
            if not is_finished(source):
                excluded += 1
                continue
            digest = sha256(source)
            relative = source.relative_to(WORK).as_posix()
            if digest in by_hash:
                by_hash[digest]["sources"].append(relative)
                continue
            data = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(source)
            ]))
            video = next(s for s in data["streams"] if s["codec_type"] == "video")
            duration = float(data["format"]["duration"])
            if duration <= 0:
                raise ValueError(f"Nonpositive duration: {source.name}")
            stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", source.stem)[:70]
            name = f"{stem}__{digest[:10]}.mp4"
            title = source.stem.replace("_", " ")
            if any("pilot" in part.lower() for part in source.parts):
                title += " [pilot]"
            caption = source.with_suffix(".srt")
            if not caption.exists():
                choices = sorted(source.parent.glob("*.srt"))
                caption = choices[0] if len(choices) == 1 else None
            if not dry_run:
                out.mkdir(exist_ok=True)
                copy_verified(source, out / name, digest)
                if caption is not None:
                    copy_verified(caption, (out / name).with_suffix(".srt"), sha256(caption))
            by_hash[digest] = {
                "file": name, "title": title, "sha256": digest,
                "bytes": source.stat().st_size, "duration_s": duration,
                "width": video["width"], "height": video["height"],
                "has_audio_stream": any(s["codec_type"] == "audio" for s in data["streams"]),
                "caption_file": Path(name).with_suffix(".srt").name if caption is not None else None,
                "sources": [relative],
            }
    videos = sorted(by_hash.values(), key=lambda row: row["title"].lower())
    duplicates = sum(len(row["sources"]) - 1 for row in videos)
    result = {
        "mode": "inventory_only" if dry_run else "copied_and_verified",
        "count": len(videos), "total_bytes": sum(row["bytes"] for row in videos),
        "total_duration_s": sum(row["duration_s"] for row in videos),
        "duplicate_copies_omitted": duplicates, "intermediate_files_omitted": excluded,
        "excluded_directory_names": sorted(SKIP_DIRS),
        "validation": ("Source hashes and ffprobe metadata checked; no copies made." if dry_run else
                       "Local copies verified by SHA-256; ffprobe video/duration checks. Not a scientific re-audit or full decode."),
        "videos": videos,
    }
    if not dry_run:
        (out / "catalog.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        playlist = ["#EXTM3U"]
        index = ["# Offline Video Library", "", f"{len(videos)} videos; {result['total_duration_s']/60:.1f} minutes; {result['total_bytes']/1024**3:.2f} GiB.", "",
                 "Open `playlist.m3u8` in a compatible local media player, or play any MP4 directly.",
                 "These are local copies: no internet connection or GitHub login is required.",
                 "Matching SRT files sit beside the videos where available. Some older clips have no audio.",
                 "This is a viewing archive, including historical/pilot versions, not a new validation of their claims.", "",
                 "| Video | Duration | Audio stream | Sidecar captions |", "|---|---:|---|---|"]
        for row in videos:
            playlist += [f"#EXTINF:{row['duration_s']:.3f},{row['title']}", row["file"]]
            seconds = round(row["duration_s"])
            index.append(f"| [{row['title']}]({row['file']}) | {seconds//60}:{seconds%60:02d} | {'Yes' if row['has_audio_stream'] else 'No'} | {'Yes' if row['caption_file'] else 'No'} |")
        (out / "playlist.m3u8").write_text("\n".join(playlist) + "\n", encoding="utf-8")
        (out / "INDEX.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "videos"}, indent=2))
    for row in videos:
        print(f"{row['duration_s']:7.1f}s  {row['bytes']/1024**2:7.1f} MiB  {row['title']}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    collect(args.dry_run)
