import json,unittest
from pathlib import Path
from train import Row,character,world,drama,ACT,update,probs
from poet import paths
from echo import pair_lines

ROOT=Path(__file__).parent

class Lives(unittest.TestCase):
    def test_no_future_inputs(self):
        a=Row(*([1]*len(Row._fields)))
        b=a._replace(action=4,newtrust=11,newmemory=2,newlove=90,newstress=44,
                     newvow=0,id=65,name='other',seed=45000)
        self.assertEqual(character(a),character(b))
        self.assertEqual(world(a,a),world(b,a))
        p=[1/6]*6
        self.assertEqual(drama(a,a,p,p),drama(a._replace(newmemory=0,memory=12),a,p,p))

    def test_unseen_context(self):
        t={}
        update(t,(1,2),3,len(ACT))
        self.assertAlmostEqual(sum(probs(t,(8,9))),1)
        self.assertGreater(probs(t,(1,7))[3],probs(t,(8,7))[3])

    def test_paired_trace(self):
        a,b=json.loads((ROOT/'play.json').read_text())['arms']
        for arm in [a,b]:
            self.assertEqual([r['day'] for r in arm['history']],list(range(1,352,14)))
        self.assertEqual(a['history'][-1]['partner_vow'],1)
        self.assertEqual(b['history'][5]['partner_action'],'burn')
        self.assertEqual(b['history'][5]['action'],'mend')

    def test_copy_veto(self):
        edges={('start','i','saw','the','ship'):1,('end','the','ship','at','sea'):1}
        self.assertEqual(len(list(paths(edges,set(),{'ship'}))),1)
        self.assertFalse(list(paths(edges,{('i','saw','the','ship','at')},{'ship'})))

    def test_echo_conditions(self):
        data=[('vow',0,'I once went there for love'),('war',0,'I once went there for war')]
        self.assertTrue(list(pair_lines([['vow'],['war']],data)))
        self.assertFalse(list(pair_lines([['vow'],['wait']],data)))


if __name__=='__main__':
    unittest.main()
