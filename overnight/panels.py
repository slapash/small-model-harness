"""Deterministic splits and rendering, independent of model outputs."""
import hashlib
import re
from tokenizers import Tokenizer
from tables import (EXPS, FORMS, LABELS, CODES, BLANK, BOS, PRE, POST, worlds, validate)
from grade import digest


def wordbank(tok):
    words = [s[1:] for s in tok.get_vocab() if re.fullmatch('Ġ[a-z]{4,9}', s) and s != 'Ġitem']
    words.sort(key=lambda s: hashlib.sha256(('hidden-values-v1:'+s).encode()).digest())
    return [s for s in words if len(tok.encode(' '+s, add_special_tokens=False).ids) == 1]


def panel_map(words):
    panels = {}
    offset = 0
    for exp in EXPS:
        for split, n in [('dev', 16), ('test', 64)]:
            end = offset + n*(2 if exp == 'pair' else 4)
            panel = worlds(exp, words[offset:end])
            validate(exp, panel)
            assert len(panel) == n
            panels[exp+'_'+split] = panel
            offset = end
    assert len(set(words[:offset])) == offset
    return panels


def render(enc, panel, form):
    visible, neutral, prefixes, maps = [], [], [], []
    k = len(panel[0]['keys'])
    for row in panel:
        def listing(vs):
            return PRE+FORMS[form]+'\n'.join('- '+word+': '+v for word, v in zip(row['keys'], vs, strict=True))
        base = listing(['item']*k)
        for vs in row['values']:
            pv = listing(vs)
            prefix = enc(pv)
            prefixes.append(prefix)
            maps.append([LABELS.index(v) for v in vs])
            for word in row['keys']:
                suffix = POST+'- '+word+':'
                x, z = enc(pv+suffix), enc(base+suffix)
                assert x[:len(prefix)] == prefix and x[len(prefix):] == z[len(prefix):]
                assert z[0] == BOS and z.count(BOS) == 1 and not set(z).intersection(CODES)
                assert len(z) == len(x) and z.count(BLANK) == k
                ix = [i for i, val in enumerate(z) if val == BLANK]
                assert [j for j in range(len(x)) if x[j] != z[j]] == ix
                assert [x[j] for j in ix] == [CODES[v] for v in maps[-1]]
                assert max(ix) < len(prefix) and z[-2:-1] == enc(' '+word)
                for label, token in zip(LABELS, CODES):
                    assert enc(base+suffix+' '+label) == z+[token]
                visible.append(x)
                neutral.append(z)
    assert all(len(x) == len(visible[0]) for x in visible)
    assert all([j for j, v in enumerate(z) if v == BLANK] == ix for z in neutral)
    assert all(neutral[i:i+k] == neutral[i+k:i+2*k] for i in range(0, len(neutral), 2*k))
    return dict(visible=visible, neutral=neutral, prefixes=prefixes, cols=ix, maps=maps)


def build(path, exp):
    tok = Tokenizer.from_file(str(path))
    def enc(text):
        return tok.encode(text, add_special_tokens=False).ids
    assert enc(' item') == [BLANK] and enc(PRE)[0] == BOS
    assert [enc('The object is '+v) for v in LABELS] == [[597, 2431, 355, c] for c in CODES]
    words = wordbank(tok)
    panels = panel_map(words)
    ids = [enc(' '+s)[0] for s in words[:800]]
    assert len(set(ids)) == 800
    panels_here = {split: panels[exp+'_'+split] for split in ('dev', 'test')}
    batches = {split: [render(enc, p, f) for f in range(len(FORMS))] for split, p in panels_here.items()}
    checks = dict(panels={k: digest(v) for k, v in panels.items()}, distinct_key_ids=len(set(ids)),
                  rendered=digest(batches), bos=BOS, slots=batches['dev'][0]['cols'],
                  lengths=[len(b['neutral'][0]) for b in batches['dev']])
    return panels_here, batches, checks
