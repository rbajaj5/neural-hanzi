"""CPU-only replay of tokenizer operations. Does not generate or score text."""

import json
import sys
from importlib.metadata import version
from pathlib import Path

from transformers import AutoTokenizer

from protocol import inputs, sha, validate
from review import records
from verify_checkpoint import verify


def audit(snapshot, root):
    verify(snapshot)
    tok = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, padding_side="left"
    )
    for arm in ("primary", "assisted"):
        meta = json.loads((root / arm / "manifest.json").read_text("utf8"))
        assert meta["template_hash"] == sha(tok.chat_template)
        answers = {r["id"]: r for r in records(root, arm)}
        for row in inputs(arm):
            out = answers[row["id"]]
            assert out["answer"] == tok.decode(
                out["output_ids"], skip_special_tokens=False
            )
            turns = [{"role": "user", "content": row["prompt"]}]
            chat = tok.apply_chat_template(
                turns, tokenize=False, add_generation_prompt=True
            )
            assert chat.count("<|im_start|>") == 2 and "system" not in chat
            assert (
                len(tok.encode(chat, add_special_tokens=False)) == out["prompt_tokens"]
            )
            target = validate(row, arm == "assisted")
            assert tok.encode(target, add_special_tokens=False) == out["standalone_ids"]
            passage = row["passage"]
            enc = tok(passage, add_special_tokens=False, return_offsets_mapping=True)
            assert len(enc.input_ids) == out["passage_tokens"]
            start = passage.index("[[") + 2
            end = passage.index("]]")
            span = [
                i
                for i, (left, right) in enumerate(enc.offset_mapping)
                if left < end and right > start
            ]
            assert [enc.input_ids[i] for i in span] == out["target_ids"]
            assert target == tok.decode(out["target_ids"])
        print(arm, len(answers), "verified")
    print("huggingface-hub", version("huggingface-hub"))


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else Path("runs"))
