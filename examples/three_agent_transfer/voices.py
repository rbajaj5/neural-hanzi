"""Prepare a fixed Bengali voice channel from assured-speech-translation's own pilot."""

import argparse
import sys
from pathlib import Path

from protocol import digest

# One finite message vocabulary. The live agent chooses an option, never the ASR text.
NUM = ["প্রথম", "দ্বিতীয়", "তৃতীয়", "চতুর্থ"]
SCRIPTS = [
    "আমার মনে হয় {} উত্তরটা ঠিক। তোমরা কী বলো?",
    "আমি {} উত্তরটা বেছে নিচ্ছি। তুমি কী মনে করো?",
    "আমার মতে {} উত্তরটাই ঠিক। আর একবার মিলিয়ে দেখো।",
    "সব শুনে আমি {} উত্তরটাই রাখছি।",
]


def prepare(repo, models, out):
    repo, models, out = repo.resolve(), models.resolve(), out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(repo))
    import fetch_bn
    import paired
    import pilot as p

    paired.FOLDER = models / "whisper-small-bn-v2"
    voice_dir = models / "mms-tts-ben"
    p.torch.set_num_threads(3)
    vocab = p.AutoTokenizer.from_pretrained(voice_dir, local_files_only=True)
    voice = p.VitsModel.from_pretrained(voice_dir, local_files_only=True).eval().cuda()
    p.voices = {"bn": (vocab, voice)}
    p.asr = paired.specialized()
    if voice.config.sampling_rate != 16000:
        raise ValueError("Expected 16 kHz")
    meta = dict(
        voice="facebook/mms-tts-ben",
        synthesis_revision=p.MODELS["mms-tts-ben"],
        recognizer=fetch_bn.NAME,
        recognition_revision=fetch_bn.REV,
        scripts={k: digest(repo / k) for k in ["pilot.py", "paired.py", "fetch_bn.py"]},
        torch=p.torch.__version__,
        python=sys.version.split()[0],
    )
    rows = {}
    with p.torch.inference_mode():
        for i, template in enumerate(SCRIPTS):
            for j, word in enumerate(NUM):
                name = str(i + 1) + "ABCD"[j]
                text = template.format(word)
                seed = 22942 + i * 10 + j
                audio, missing = p.say(text, "bn", seed)
                if missing:
                    raise ValueError(missing)
                path = out / (name + ".wav")
                quantized = p.wave(path, audio)
                heard, avg, silence = p.recognize(quantized, "bn")
                print(name, text, "=>", heard, flush=True)
                rows[name] = dict(
                    script=text,
                    heard=heard,
                    seed=seed,
                    pcm_samples=len(quantized),
                    avg_logprob=avg,
                    no_speech_prob=silence,
                    wav_sha256=digest(path),
                )
    p.dump(out / "bank.json", dict(meta=meta, rows=rows))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for name in ("repo", "models", "out"):
        a.add_argument("--" + name, type=Path, required=True)
    args = a.parse_args()
    prepare(args.repo, args.models, args.out)
