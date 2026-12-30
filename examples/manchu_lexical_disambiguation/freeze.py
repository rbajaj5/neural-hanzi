"""Build once before inference. Afterwards, use --check (pure regeneration in memory)."""
from pathlib import Path
import json
import sys
from protocol import FAMILY, digest, dump, line, pack, validate


def build():
    b, c, h, d, x, v = json.loads(Path('historical.json').read_text('utf8'))
    synthetic = json.loads(Path('constructed.json').read_text('utf8'))
    key, rows = {}, {'primary': [], 'assisted': []}

    def put(label, witness, condition, text, *, target=None, parent=None, endpoint=False):
        arm = 'assisted' if condition == 'E9' else 'primary'
        target = target or witness['form']
        if condition == 'E6':
            marked = FAMILY.sub('...', text).replace('...', '[[...]]', 1)
        else:
            if target not in text:
                raise ValueError(target)
            marked = text.replace(target, '[[' + target + ']]', 1)
        row = pack(marked, arm == 'assisted')
        validate(row, arm == 'assisted')
        if row['id'] in key:
            raise ValueError('Duplicate prompt: ' + label)
        key[row['id']] = dict(label=label, condition=condition, group=witness['group'],
                              sense=witness['sense'] if condition != 'E0' else None,
                              category=witness['category'], parent=parent, endpoint=endpoint)
        rows[arm].append(row)

    for witness in (b, h, v, c):
        put(witness['form'], witness, 'E0', witness['form'])
    put('heading_script_word', h, 'E4', h['original'], target=h['original'], parent='jooligan')
    bp = b['roman'].split('.')[0] + '.'
    dp = ' '.join(d['roman'].split()[:3])
    put('sutra_phrase', b, 'E1', ' '.join(bp.split()[:2]), parent=b['form'])
    put('sutra_sentence', b, 'E2', bp, parent='sutra_phrase')
    put('silver_phrase', d, 'E1', dp, parent=d['form'])
    put('hypothesis_phrase', x, 'E1', x['roman'], parent=x['form'])
    put('bracketed_variant', x, 'E5', x['variant'], target='joligan', parent='hypothesis_phrase')
    for name, w, p, roman, idx in [('sutra', b, b['script'], 'sutra_sentence', 1),
                                   ('code', c, c['original'], 'code', 0),
                                   ('silver', d, d['script'], 'silver_phrase', 0)]:
        put(name+'_script', w, 'E4', p, target=p.split()[idx], parent=roman)
    for name, w, cond, parent in [('sutra', b, 'E3', 'sutra_sentence'),
                                  ('code', c, 'E1', c['form']),
                                  ('silver', d, 'E2', 'silver_phrase')]:
        text = w['roman']
        put(name, w, cond, text, parent=parent, endpoint=True)
        form = w['form']
        alt = w['normalized'] if name == 'sutra' else form.replace('joo', 'jo')
        put(name+'_swap', w, 'E5', text.replace(form, alt), target=alt, parent=name)
        put(name+'_gap', w, 'E6', text, parent=name)
        put(name+'_reverse', w, 'E7', ' '.join(text.split()[::-1]), parent=name)
        put(name+'_aid', w, 'E9', text, parent=name)
    put('sutra_common', b, 'E7', b['roman'].replace('A subudi. ', '').split(' Fucihi')[0],
        parent='sutra')
    put('sutra_sentence_swap', b, 'E5', bp.replace('joligan', 'jooligan'),
        target='jooligan', parent='sutra_sentence')
    put('sutra_sentence_gap', b, 'E6', bp, parent='sutra_sentence')
    for cue, sense in synthetic['cues']:
        for noun in synthetic['nouns']:
            w = dict(group='constructed', category='N', sense=sense, form=noun)
            put(cue+'_'+noun, w, 'E8', synthetic['template'].format(cue=cue, noun=noun),
                parent='sutra_sentence' + ('_swap' if noun == 'jooligan' else ''))
    files = {'inputs/'+arm+'.jsonl': ''.join(map(line, sorted(rr, key=lambda r: r['id'])))
             for arm, rr in rows.items()}
    files['scoring/key.json'] = json.dumps(key, indent=2) + '\n'
    return files


def main(check):
    prior = json.loads(Path('../semantic_queue/inference.json').read_text('utf8'))
    spec = json.loads(Path('checkpoint.json').read_text('utf8'))
    if any(prior[k] != spec[k] for k in ('model', 'revision')):
        raise ValueError('Model not the semantic_queue checkpoint')
    files = build()
    if not check and (Path('freeze.json').exists() or Path('runs').exists()):
        raise FileExistsError('Never overwrite a frozen study. Use --check.')
    for file, value in files.items():
        path = Path(file)
        if check:
            if path.read_text('utf8') != value:
                raise ValueError(file)
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_text(value, encoding='utf8', newline='\n')
    names = [*files, 'HYPOTHESES.md', 'historical.json', 'constructed.json', 'protocol.py',
             'checkpoint.json', 'verify_checkpoint.py', 'freeze.py', 'infer.py']
    checks = {k: digest(k) for k in names}
    if check:
        if checks != json.loads(Path('freeze.json').read_text('utf8')):
            raise ValueError('Frozen study changed')
    else:
        dump('freeze.json', checks)
    print('Verified', len(checks), 'files;', digest('freeze.json'))


if __name__ == '__main__':
    main('--check' in sys.argv)
