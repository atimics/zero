import unittest
from learn95 import *

class Invention(unittest.TestCase):
    def test_split(self):
        x=np.arange(400).reshape(-1,1)
        y=(x>135).astype(float)
        tree=[]
        grow(x,y,tree)
        self.assertEqual(tree[0][2],135)
        self.assertTrue((route(x,tree)==1+(x[:,0]>135)).all())

    def test_unknown(self):
        d=Dialect()
        d.base=np.array([2,5,7,1,10])
        d.stats['a']=np.array([10,0,10,10,10])
        a,b=d.decode(['a','b'])
        self.assertGreater(a[0],b[0])
        np.testing.assert_allclose(b,(d.base[:4]+1)/12)

    def test_private(self):
        x=np.zeros((2,17),int)
        x[1,[3,4,5,6,10,11,12,13,14,15,16]]=1
        np.testing.assert_array_equal(*evidence95(x,0))
        x[1]=0
        x[1,[0,1,2,7,8,9,13,14,15,16]]=1
        np.testing.assert_array_equal(*evidence95(x,1))

    def test_ancestry(self):
        here=Path(__file__).parent
        text=(here/'first95.txt').read_text().splitlines()
        entries=json.loads((here/'gloss.json').read_text())
        self.assertEqual(len(entries),8)
        self.assertEqual([x for x in text if x in old.BRANCHES],list(old.BRANCHES))
        for e in entries:
            self.assertIn(f"{e['day']} {e['speaker']} {e['text']}",text)
            self.assertTrue(1<e['depth']<=e['generation']<=8)
            self.assertTrue(e['parents'])
            self.assertNotIn(e['text'],e['parents'])
            self.assertTrue(all(0<=p<=1 for p in e['estimate']))
