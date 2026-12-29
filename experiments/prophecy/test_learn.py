import unittest
from learn import transitions, predict
from stage import scene, variants


def row(day,obs,hunger):
    return ['1','1',str(day),'1','0','4',str(obs)]+['-']*6+[f'A,{hunger},0,1,3,4,6,7']


class Tests(unittest.TestCase):
    def test_no_target_leak(self):
        a=row(1,0,3)
        left=list(transitions([a,row(8,2,5)]))
        right=list(transitions([a,row(8,-2,0)]))
        self.assertEqual(len(left),2)
        for x,y in zip(left,right):
            self.assertEqual(x[:2],y[:2])
            self.assertNotEqual(x[2],y[2])

    def test_memory(self):
        rows=[row(1,0,0),row(8,2,1),row(15,0,2),row(22,-2,0)]
        self.assertEqual([x[1] for t,x,*_ in transitions(rows) if t=='society'],[-1,0,1])

    def test_backoff(self):
        table={'':[5,20,50],'.1':[0,100,0]}
        p=predict(table,(1,3))
        self.assertAlmostEqual(sum(p),1)
        self.assertEqual(p.index(max(p)),1)
        self.assertEqual(len(table),2)

    def test_voice(self):
        self.assertEqual(len(list(variants('[a|b] [c|d]'))),4)
        with self.assertRaises(ValueError):
            scene([])


if __name__=='__main__':
    unittest.main()
