import unittest
from control import grammar, options, clean, score

class TestControl(unittest.TestCase):
    def test_no_gold(self):
        p='Key -> module: a -> b; c -> d.\nSelected key: a.'
        self.assertEqual(set(options(p)),{f'{op}({n})' for op in ['dependents','dependencies'] for n in 'abcd'})
        self.assertEqual(grammar(options(p)),grammar(options(p.replace('key: a.', 'key: c.'))))
        with self.assertRaises(ValueError): options('bad text')
    def test_fail_closed(self):
        for raw,reason in [('ok', 'length'),('ok\nextra','stop'),('','stop'),('ok','error')]:
            self.assertIsNone(clean(raw,reason,['ok']))
        self.assertEqual(clean(' ok\n','stop',['ok']),'ok')
        with self.assertRaises(ValueError):grammar([])
        with self.assertRaises(ValueError):score([])
