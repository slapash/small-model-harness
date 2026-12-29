"""Verify the actual index producer and consumer together, never on evaluation data."""
import json
from pathlib import Path
import unittest
from generate import _exemplar_from_state
from public import bind_exemplar


def load(name, key):
    rows = [json.loads(line) for line in (Path('data')/f'{name}.jsonl').read_text().splitlines()]
    mapped = {r[key]: r for r in rows}
    if len(rows) != len(mapped):
        raise ValueError(f'duplicate {key}')
    return mapped


class RoundTrip(unittest.TestCase):
    def test_serialized_action_survives_rebinding(self):
        covered = set()
        for source, labels, key, n in [('dev_smoke_inputs','dev_smoke_gold','case_token',6),
                                        ('donors_public','donor_gold','donor_token',36)]:
            states, gold = load(source,key), load(labels,key)
            self.assertEqual(len(states), n)
            self.assertEqual(states.keys(), gold.keys())
            for token, row in states.items():
                state, action = row['public_state'], gold[token]['gold']
                exercise = gold[token].get('exercise', 'ordinary')
                with self.subTest(source=source, token=token, kind=action['kind']):
                    entry = _exemplar_from_state('test', 'test', token, state, action, exercise)
                    encoded = json.dumps(entry,sort_keys=True)
                    self.assertEqual(bind_exemplar(json.loads(encoded),state),action)
                covered.add(action['kind'])
        self.assertEqual(covered,{'call','WAIT','NO_CALL','CLARIFY'})
