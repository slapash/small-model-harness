import unittest
from lexical import regenerate, score
from strata import allocate, BANDS, grades, validate


class StrataTests(unittest.TestCase):
    def setUp(self):
        self.ids = [a+i for i in range(600) for a in (1000, 20000, 60000)]
        self.ban = {1000, 20001, 60002}

    def test_design(self):
        p = allocate(self.ids, self.ban)
        seen = set(self.ban)
        for name in BANDS:
            for split, n in [('dev', 16), ('test', 64)]:
                panel = p[name+'_'+split]
                self.assertEqual(len(panel), n)
                group = validate(name, panel)
                self.assertEqual(group, regenerate('duo', panel))
                self.assertTrue(seen.isdisjoint(group))
                seen.update(group)
        self.assertEqual(len(seen), 1440+len(self.ban))
        self.assertEqual(p['middle_dev'][0]['values'][0][0], 20000)
        self.assertEqual(p['late_dev'][0]['values'][0][0], 60000)
        with self.assertRaises(AssertionError):
            validate('early', p['middle_dev'])

    def test_impossible_panel(self):
        for ids in (self.ids[:350], self.ids+[1007]):
            with self.assertRaises(AssertionError):
                allocate(ids, self.ban)

    def test_comparator_cannot_rescue_writer(self):
        p = allocate(self.ids, self.ban)['early_dev']
        raw = [[v, 2, 1] for item in p for m in item['values'] for v in m]
        good = score(p, raw)
        bad = score(p, [[42, 2, 1]] * len(raw))
        swapped = score(p, [raw[i ^ 2] for i in range(len(raw))])
        s = dict(visible=good, native=good, writer=bad, wrong=bad, raw=bad,
                 blank=bad, standalone=good, standalone_wrong=swapped)
        self.assertEqual(grades(s), ('writer_below_gate', 'pass'))
        s.update(writer=good, wrong=swapped, standalone_wrong=bad)
        self.assertEqual(grades(s), ('pass', 'reversal_gate'))
        s.update(visible=bad)
        self.assertEqual(grades(s), ('visible_gate', 'visible_gate'))
