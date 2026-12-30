import unittest
from dual_audit import unfold, metrics, classify


class DualAudit(unittest.TestCase):
    def test_independent_cross(self):
        row = dict(maps=['GDEFU','EFUGD'],queries='HABC')
        q, y = unfold([row],5)
        self.assertEqual(''.join(q),'HAHA'+'BCBC')
        self.assertEqual(y,[417,388,407,410,407,410,502,417])
        with self.assertRaises(AssertionError):
            unfold([dict(row,queries='HBAC')],5)

    def test_tie_correct_id_and_one_axis(self):
        y = [1,2,3,4,5,6,7,8]
        obs = [[i,3,2] for i in y]
        obs[0][-1] = 3
        obs[1][-1] = 3
        stats,ok = metrics(y,obs)
        self.assertEqual((stats['qboth'],stats['vboth'],stats['ties']),(3,2,2))
        self.assertEqual(ok,[False,False]+[True]*6)
        rev,_ = metrics(y,[obs2 for i in (2,3,0,1,6,7,4,5) for obs2 in [[y[i],3,2]]])
        self.assertEqual((rev['qreverse'],rev['vreverse']),(0,1))
        self.assertEqual(classify(1,y,[3,3,2],y),'both')
        self.assertEqual(classify(0,y,[1,3,3],y),'tie')
