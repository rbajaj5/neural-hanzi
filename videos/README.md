# Videos

Local offline viewing library for the completed project movies.

From this repository, run `python scripts/collect_videos.py` to collect the
finished videos already present in the adjacent research, laundry and gardening
projects. This copies files, leaves their originals untouched, verifies SHA-256,
and omits byte-identical duplicates and temporary silent/build renders.

Open `playlist.m3u8` in a compatible local media player, or open any MP4 directly.
`INDEX.md` lists durations, audio streams and available captions. Matching SRT
files are placed next to their MP4s. Internet access is not needed for playback.

The collection includes historical and pilot movies. It is a viewing archive,
not a new scientific audit. Audio-stream presence does not establish narration
quality. The collector checks file integrity and metadata, not every decoded frame.

The large local copies, playlist and generated index are not committed to Git.
Publicly released videos remain linked from the repository front page. A fresh
clone alone does not include this offline library or the adjacent projects.
