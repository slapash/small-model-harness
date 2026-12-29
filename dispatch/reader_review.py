"""Offline scoring only. Run from dispatch/; no model imports or tools."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from integration import adjudicate, evaluate, wiring
from reader import fresh_cases as F
from recheck import load

OUT = Path('reader/out')
MODEL = '43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452'
HEAD = 'a314fd68abd1831465e546d34064bdfcb38783a090f986fd4bd04a8f1cdd0b23'


def require(ok, why):
    if not ok:
        raise ValueError(why)


def slots(detail):
    return [detail[k] for k in ('op_idx', 'a1_idx', 'a2_idx')]


def review(rows):
    meta = json.loads((OUT/'run_meta.json').read_text())
    # The live runner is not distributed. Match its recorded provenance only.
    require(meta['run_reader_sha256'] == 'dac99011ca5d75455b71fcee41251eb1bdc3fa557bcf3fa4dda2c9530cd0feb7', 'runner metadata')
    require(sha256(Path('reader/fresh_cases.py').read_bytes()).hexdigest() == meta['fresh_code_sha256'], 'fresh_cases.py')
    weights = meta['weight_hashes']
    require(weights['model_gguf_sha256'] == MODEL and weights['r1_best_reader.pt_sha256'] == HEAD, 'weights')
    require(len(rows) == 100, 'count')
    for key in ['case_id', 'prompt']:
        require(len({r[key] for r in rows}) == 100, 'duplicate ' + key)
    fresh = F.make_fresh_dataset(n_groups=16, seed=17)
    scored = []
    for i, r in enumerate(rows):
        case = r['case_id']
        require(r['row_index'] == i and r['split'] == ('replay' if i < 20 else 'fresh'), case)
        require(r['hashes']['model_gguf'] == MODEL and r['hashes']['checkpoint'] == HEAD, case)
        if i >= 20:
            expected = fresh[i-20]
            for k in ('group_id', 'prompt', 'candidates', 'family', 'subkind'):
                require(r[k] == expected[k], case + ' ' + k)
            require(case == expected['id'] and r['gold'] == expected['gold_action'], case)
            require(r['gold_slots'] == [expected[k] for k in ('intent_id', 'arg1_idx', 'arg2_idx')], case)
        prompt, names = r['prompt'], r['candidates']
        spans = r['alignment']['h_last_name']
        require(len(spans) == len(set(names)) == len(names) == 4, case)
        for j, (name, span) in enumerate(zip(names, spans)):
            start = prompt.encode().rfind(name.encode())
            require(start >= 0 and span['prompt_byte_span'] == [start, start + len(name.encode())], case)
            require(span['slot'] == j and span['candidate'] == name and span['is_true_last_occurrence'], case)
            require(span['cut'] == span['last_tok_idx'] + 1 == span['tok_end'] and not span['unmatched'], case)
        pred = slots(r['pred_detail'])
        shuffle = r['controls']['shuffled_candidate_features']
        for indices, action in [(pred, r['pred']), (r['gold_slots'], r['gold']), (slots(shuffle), shuffle['pred'])]:
            require(F.canonical_prediction_from_indices(*indices, names) == action, case + ' decode')
        require((pred == r['gold_slots']) == r['slot_match'], case + ' slots')
        require((r['pred'] == r['gold']) == r['pred_matches_gold'], case + ' action')
        text = F.symbolic_prompt_rule(prompt, names)
        require(text == r['controls']['symbolic_prompt_rule']['pred'], case + ' text')
        # Descriptive controls only: no tuning or model rerun.
        a, b = sorted(names, key=prompt.rfind)[-2:]
        position = f'reach({a}, {b})' if r['family'] == 'reach' else f'lookup({b})'
        scored.append(dict(r, text=text, shuffled=shuffle['pred'], position=position,
                           strict=r['pred'] if r['slot_match'] else 'INVALID', constant='NONE'))
    transfer = scored[20:]
    result = adjudicate(scored[:20], transfer, 'shuffled')
    result['baselines'] = {k: evaluate(transfer, k, 16) for k in ('text', 'strict', 'position', 'constant')}
    info = wiring(transfer)
    traces = info.pop('traces')
    result['wiring'] = info
    return result, traces


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save', action='store_true')
    args = parser.parse_args()
    data = load(OUT/'predictions.jsonl')
    result, traces = review(data)
    output, trace = Path('integration.json'), Path('registry.jsonl')
    if args.save:
        output.write_text(json.dumps(result, indent=2) + '\n')
        trace.write_text(''.join(json.dumps(t) + '\n' for t in traces))
    else:
        require(result == json.loads(output.read_text()) and traces == load(trace), 'changed result')
    print('Reader gate:', result['pass'], result['fresh'])
