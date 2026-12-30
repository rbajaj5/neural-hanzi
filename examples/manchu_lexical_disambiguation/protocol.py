"""Neutral inference interface. No access to sources, answers or the rating key."""
import hashlib
import json
from pathlib import Path
import re

QUESTION = ("Translate this Manchu text into English. Explain the meaning, grammatical "
            "category and morphology of the expression between [[ and ]] in context. "
            "State any uncertainty. Use at most 80 words.")
GAP = "The highlighted expression is missing. Infer what you can from the rest."
NOTE = ("Dictionary aid (possible glosses, not necessarily applicable): joligan / "
        "jooligan: ransom, redemption or commutation payment; joolimbi: redeem, "
        "ransom, or row; joolibure: related verbal form. Choose by context.")
FAMILY = re.compile('jo{1,2}li(?:gan|mbi|bure)', re.I)


def sha(x):
    return hashlib.sha256(x.encode('utf8')).hexdigest()


def digest(path):
    return sha(Path(path).read_text(encoding='utf8'))


def dump(file, obj):
    Path(file).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n',
                          encoding='utf8', newline='\n')


def line(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n'


def pack(passage, assisted):
    parts = [QUESTION]
    if '[[...]]' in passage:
        parts.append(GAP)
    if assisted:
        parts.append(NOTE)
    prompt = '\n'.join(parts + [passage])
    return dict(id=sha(prompt)[:16], passage=passage, prompt=prompt)


def validate(row, assisted):
    p = row['passage']
    # Exact template plus pinned passage hashes; no user-provided metadata.
    if not re.fullmatch(r'[A-Za-z.\[\] ]+|[ᠠ-ᡷ᠉\[\] ]+', p):
        raise ValueError('Illegal characters')
    m = re.fullmatch(r'[^\[\]]*\[\[([^\[\] ]+)\]\][^\[\]]*', p)
    if not m or row != pack(p, assisted):
        raise ValueError('Highlight or template drift')
    if m[1] == '...' and FAMILY.search(p):
        raise ValueError('Unmasked echo')
    if re.search(r'(?i)\b(?:buddh\w*|sutra|qing|legal|law|code|park|kung|juridical|'
                 r'dictionary|source|religio\w*|redemption|ransom|penalty|manchu)\b', p):
        raise ValueError('Source or answer in passage')
    return m[1]


def inputs(arm):
    path = f'inputs/{arm}.jsonl'
    frozen = json.loads(Path('freeze.json').read_text('utf8'))
    for name in (path, 'protocol.py', 'checkpoint.json', 'verify_checkpoint.py', 'infer.py'):
        if digest(name) != frozen[name]:
            raise ValueError('Changed after freeze: ' + name)
    rows = [json.loads(r) for r in Path(path).read_text('utf8').splitlines()]
    for row in rows:
        validate(row, arm == 'assisted')
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Repeat')
    return rows
