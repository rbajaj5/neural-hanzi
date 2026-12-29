"""Fetch only the pinned multilingual E5 tokenizer, configuration and safe weights."""

import hashlib
from pathlib import Path

import requests

REV = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL = "intfloat/multilingual-e5-small"
FOLDER = Path(__file__).resolve().parent / "build" / "e5"


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    info = requests.get(
        f"https://huggingface.co/api/models/{MODEL}/revision/{REV}?blobs=true",
        timeout=30,
    )
    info.raise_for_status()
    files = {r["rfilename"]: r for r in info.json()["siblings"]}
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "model.safetensors",
    ):
        path = FOLDER / name
        if not path.exists() or path.stat().st_size != files[name]["size"]:
            with requests.get(
                f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}",
                stream=True,
                timeout=100,
            ) as response:
                response.raise_for_status()
                with path.open("wb") as f:
                    for chunk in response.iter_content(1024**2):
                        f.write(chunk)
        assert path.stat().st_size == files[name]["size"]
        if "lfs" in files[name]:
            with path.open("rb") as f:
                assert (
                    hashlib.file_digest(f, "sha256").hexdigest()
                    == files[name]["lfs"]["sha256"]
                )
        print(name, path.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
