import unittest
from lexical import design, regenerate, score, decision


class TestLexical(unittest.TestCase):
    def test_new_values(self):
        for name, n, k in [('duo', 6, 2), ('independent', 12, 4), ('collision', 8, 4)]:
            ids = list(range(100, 100+64*n))
            panel = design(name, ids)
            self.assertEqual(regenerate(name, panel), ids)
            self.assertEqual(len(panel), 64)
            gold = [[v, 3, 2] for r in panel for m in r['values'] for v in m]
            swap = [gold[i ^ k] for i in range(len(gold))]
            s = score(panel, gold)
            self.assertEqual(s['full'], 64)
            self.assertEqual(s['stable'], 192 if name == 'collision' else 0)
            scores = {a: s for a in ('visible', 'native', 'writer')}
            scores.update(blank=score(panel, [[2, 3, 2]]*len(gold)), wrong=score(panel, swap))
            self.assertEqual(decision(scores), 'pass')
            self.assertEqual(scores['wrong']['reverse_full'], 64)
            if name == 'collision':
                scores['writer'] = dict(s, stable=182)
                self.assertEqual(decision(scores), 'interference_gate')
            with self.assertRaises(AssertionError):
                design(name, ids[:-1]+[ids[0]])
            panel[0]['values'][0][0] = 0
            with self.assertRaises(AssertionError):
                regenerate(name, panel)

    def test_errors(self):
        panel = design('duo', [10, 11, 12, 13, 14, 15])
        s = score(panel, [[12, 1, 1], [12, 3, 2], [99, 5, 4], [15, 4, 1]])
        self.assertEqual([s[k] for k in ('full','ties','other_slot','outside','correct')], [0,1,1,1,1])
        for bad in [[12,2,3], [12,float('inf'),1], [128000,3,2]]:
            with self.assertRaises(AssertionError):
                score(panel, [bad]*4)
        with self.assertRaises(AssertionError):
            score(panel, [[12,1,0]]*3)
