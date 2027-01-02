"""Export approved llama.cpp results to an ATIF v2.0 trajectories document.

Each inference is a separate root with a user turn and an agent turn.
The extension's parents identify supplied evidence, not ATIF session forks.
The caller must review the generic lesson before passing it for publication.
"""

import json
import re

NS = "io.github.rbajaj5.transfer"
_RUN_KEYS = ("model", "model_sha256", "temperature", "runtime")
_CALL_KEYS = ("stage", "case", "agent", "seed", "prompt_sha256", "parents")
_METRICS = ("input_tokens", "output_tokens", "duration_ms")


def _rows(records, meta, external=()):
    # Whitelist fields even when local records also have raw prompts or labels.
    run = {k: meta[k] for k in _RUN_KEYS}
    yield {
        "type": "meta",
        "meta": {
            "schema_version": "ATIF-v2.0",
            "document_type": "trajectories",
            "extensions": {NS: run},
        },
    }
    seen = set(external)
    for record in records:
        tid = record["id"]
        call = {k: record[k] for k in _CALL_KEYS}
        parents = call["parents"]
        if not isinstance(tid, str) or not tid or tid in seen:
            raise ValueError("Each inference needs a unique, nonempty ID")
        if (
            not isinstance(parents, list)
            or any(p not in seen for p in parents)
            or len(set(parents)) != len(parents)
        ):
            raise ValueError("Parents must be distinct earlier inference IDs")
        seen.add(tid)
        if call["stage"] not in (
            "dev",
            "teach",
            "independent",
            "copy",
            "transfer",
            "rank",
            "speech",
        ):
            raise ValueError("Unknown stage")
        if call["agent"] not in ("A", "B", "C") or type(call["seed"]) is not int:
            raise ValueError("Invalid agent or seed")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", call["prompt_sha256"]):
            raise ValueError("Invalid prompt digest")
        answer = record["response"]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Missing response")
        if call["stage"] == "rank":
            if (
                len(answer) != 3
                or len(set(answer)) != 3
                or not set(answer) <= set("ABCD")
            ):
                raise ValueError("Expected three distinct remaining choices")
        elif call["stage"] != "teach" and answer not in ("A", "B", "C", "D"):
            raise ValueError("Only the reviewed lesson may contain free text")
        metrics = {k: record[k] for k in _METRICS}
        if any(type(metrics[k]) is not int or metrics[k] < 0 for k in _METRICS[:2]):
            raise ValueError("Expected nonnegative integer token counts")
        if (
            type(metrics["duration_ms"]) not in (int, float)
            or metrics["duration_ms"] < 0
        ):
            raise ValueError("Invalid inference duration")
        model = {
            "name": run["model"],
            "provider": "llama.cpp",
            "parameters": {"temperature": run["temperature"], "seed": call["seed"]},
        }
        trajectory = {
            "agent": {
                "name": "citation-selector",
                "role": call["agent"],
                "model": model,
            },
            "ancestor_trajectory_ids": [],
            "trajectory_depth": 0,
            "child_trajectory_ids": [],
            "status": "completed",
            "first_step_id": 1,
            "step_count": 2,
            "final_metrics": {
                "total_steps": 2,
                "total_llm_calls": 1,
                "total_input_tokens": metrics["input_tokens"],
                "total_output_tokens": metrics["output_tokens"],
            },
            "extensions": {NS: call},
        }
        yield {"type": "trajectory", "trajectory_id": tid, "trajectory": trajectory}
        prompt = {
            "type": "text",
            "text": "[REDACTED]",
            "modified_fields": {
                "text": {"redactions": [{"strategy": "omitted", "reason": "policy"}]}
            },
        }
        user = {"step_id": 1, "source": "user", "content": [prompt]}
        agent = {
            "step_id": 2,
            "source": "agent",
            "content": [{"type": "text", "text": answer}],
            "stop_reason": "completed",
            "metrics": metrics,
        }
        for step in (user, agent):
            yield {"type": "step", "trajectory_id": tid, "step": step}
    if not seen:
        raise ValueError("No inference records")


def export(records, meta, path, external=()):
    """Write LF-delimited JSON, validating all records before opening path."""
    lines = (
        json.dumps(row, allow_nan=False, separators=(",", ":"), ensure_ascii=False)
        for row in _rows(records, meta, external)
    )
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
