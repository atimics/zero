from minds import *
import unittest

class Plans(unittest.TestCase):
    def test_challenges(self):
        b=(0,2,0)
        a=(0,2,0,1)
        self.assertEqual(outcome(('claim2','call'),(b,a)),(0,1,True))
        self.assertEqual(outcome(('ask2','claim0','call'),(b,a)),(2,0,True))
        self.assertNotIn('call',legal(('ask2',)))

    def test_tree(self):
        def check(h):
            if not legal(h):
                self.assertIn(h[-1],('accept','withdraw','trial','call'))
                return len(h)
            self.assertLess(len(h),5)
            return max(check(h+(a,)) for a in legal(h))
        self.assertEqual(check(()),4)

    def test_frozen(self):
        records=json.loads(Path(__file__).with_name('talk.json').read_text())
        self.assertEqual(set(records),set(old.BRANCHES))
        for game in records.values():
            h=()
            for move in game['plans']:
                p=move['strategy']
                self.assertEqual(set(legal(h)),set(p))
                self.assertAlmostEqual(sum(p.values()),1)
                self.assertEqual(move['action'],max(p,key=p.get))
                h=h+(move['action'],)
            self.assertFalse(legal(h))
            self.assertEqual(list(h),game['actions'])
            for turn in game['turns']:
                for line in turn['lines']:
                    self.assertTrue(all(x['source'] for x in line['trace']))
