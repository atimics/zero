from life import *
import unittest

class Tomorrow(unittest.TestCase):
    def test_oath(self):
        b=Book(1,1)
        def say(t,s,o=False):
            return b.testify(0,np.array([0]),np.array([t]),np.array([s]),np.array([o]))[0]
        self.assertEqual(say(3,1,True),0)
        say(1,-1)
        self.assertGreater(say(3,-1),1)
        self.assertEqual(b.trust[0,0],.25)
        self.assertEqual(say(3,-1),0)
        self.assertEqual(b.trust[0,0],.25)

    def test_promise(self):
        b=Book(2,1)
        b.pledge[0]=1
        broken=b.settle(np.array([[0,1],[0,0]]))
        self.assertEqual(broken.tolist(),[[1,0],[0,0]])
        self.assertAlmostEqual(b.trust[0,0],.2)
        self.assertEqual(b.trust[0,1],1)

    def test_first(self):
        data=json.loads(Path(__file__).with_name('meetings.json').read_text())
        self.assertEqual(list(data),list(old.BRANCHES))
        text=[]
        for key,d in data.items():
            text.append(key)
            for t in d['turns']:
                for l in t['lines']:
                    self.assertTrue(l['trace'] and all(x['source'] for x in l['trace']))
                text.append('%s %s %s'%(t['day'],t['speaker'],' '.join(l['text'] for l in t['lines']) or '['+t['action']+']'))
        self.assertEqual(text,Path(__file__).with_name('first.txt').read_text().splitlines())
