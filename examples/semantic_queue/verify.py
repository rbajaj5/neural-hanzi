"""Small compositional verifier. No access to fixture labels or case identifiers."""

import re
import unicodedata
from dataclasses import dataclass

import torch

# Fully anchored clauses. 'n' marks prohibition, 't' marks tea.
PATTERNS = {
    "vi-Latn": r"(?:xin |(?P<n>đừng|chớ) )?cho tôi (?:nước|(?P<t>trà))",
    "vi-Hani": r"(?:吀|(?P<n>仃|啫))?咮倅(?:渃|(?P<t>茶))",
    "ug-Arab": r"(?:ئىلتىماس، )?ماڭا (?:سۇ|(?P<t>چاي)) (?:بېرىڭ|(?P<n>بەرمەڭ))",
    "mn-Cyrl": r"(?:чи )?надад (?:ус|(?P<t>цай)) (?:(?P<n>бүү|битгий) )?өг",
    "mn-Mong": r"(?:ᠴᠢ )?ᠨᠠᠳᠤᠷ (?:ᠤᠰᠤ|(?P<t>ᠴᠠᠢ)) (?P<n>ᠪᠦᠦ )?ᠥᠭ",
    "mnc-Mong": r"(?:ᠰᡳ )?ᠮᡳᠨᡩᡝ (?:ᠮᡠᡴᡝ|(?P<t>ᠴᠠᡳ)) (?:ᠪᡠ|(?P<n>ᡠᠮᡝ ᠪᡠᡵᡝ))",
    "zh-Hans": r"(?:请|麻烦|(?P<n>请不要|别))给我(?:水|(?P<t>茶))",
    "ja-Jpan": r"私に(?:水|(?P<t>お茶))を(?:ください|お願いします|(?P<n>渡さないで(?:ください)?))",
    "ko-Kore": r"(?:저에게|제게) (?:물을|(?P<t>차를)) (?:주세요|(?P<n>주지 마세요))",
}


def norm(s):
    return unicodedata.normalize("NFC", s)


# A missing recipient can be resolved only with a unique session binding.
RECIPIENT = {
    "vi-Latn": "tôi ",
    "vi-Hani": "倅",
    "ug-Arab": "ماڭا ",
    "mn-Cyrl": "надад ",
    "mn-Mong": "ᠨᠠᠳᠤᠷ ",
    "mnc-Mong": "ᠮᡳᠨᡩᡝ ",
    "zh-Hans": "我",
    "ja-Jpan": "私に",
    "ko-Kore": "(?:저에게|제게) ",
}


def meaning(tag, text, single=False):
    """Bit set: +water, +tea, -water, -tea. Zero means unsupported."""
    if tag not in PATTERNS:
        return 0
    parts = re.split("[.。᠃᠉]", norm(text).strip().lower())
    if parts[-1] or len(parts) not in (2, 3):
        return 0
    pattern = PATTERNS[tag]
    if single:
        token = RECIPIENT[tag]
        pattern = pattern.replace(token, "(?:" + token + ")?")
    mask = 0
    for part in parts[:-1]:
        match = re.fullmatch(pattern, part.strip())
        if not match:
            return 0
        bit = 1 << (2 * bool(match["n"]) + bool(match["t"]))
        if mask & bit:
            return 0
        mask |= bit
    return mask


def action(mask):
    # Single drink dispenser: decline contradictions and multiple drinks.
    if not mask or mask & (mask >> 2) or (mask & 3) == 3:
        return -1
    return mask & 3


def compare(original, candidate):
    """Vectorized comparison of four slots; -1 review, 0 block, 1 pass."""
    unknown = (original == 0) | (candidate == 0)
    invalid = (original & (original >> 2) != 0) | ((original & 3) == 3)
    return torch.where(unknown | invalid, -1, (original == candidate).long())


@dataclass(frozen=True)
class Message:
    order: int
    version: int
    tag: str
    source: str
    received: str


def cached(cache, msg, check, bind_payload=True, rule="roles-v1"):
    key = (msg, rule) if bind_payload else (msg.order, msg.version)
    if key not in cache:
        cache[key] = check(msg)
    return cache[key]
