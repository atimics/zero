import unittest
from internal import *

class Tests(unittest.TestCase):
    def test_read(self):
        r=Reader.__new__(Reader)
        r.bias=np.zeros(len(LABELS))
        r.w={'child':np.ones(len(LABELS)),'red sky':np.ones(len(LABELS))}
        self.assertTrue(all(r.read(['Child.','Red sky.'])>r.read(['Child.'])))
        self.assertTrue(all(r.read(['Child.','Red.','Sky.'],True)==.5))
        self.assertTrue(all(r.read(['Red sky.'],True)>.5))

    def test_revision(self):
        r=Reader.__new__(Reader)
        r.bias=np.zeros(len(LABELS))
        r.w={'x':np.array([4]+[0]*(len(LABELS)-1))}
        pools=[[(0,('x',)),(.1,('z',))]]*2
        prior=[('z',)]*2
        def revise(role,motive):
            return r.revise(pools,prior,dict(events=[]),role,motive,'hidden')
        self.assertEqual(revise('future','warn').count(('x',)),1)
        self.assertEqual(revise('dead','pardon'),prior)
