import json, unittest
from pathlib import Path
from houses import simulate
from evolve import plan,CHECK
from collections import Counter

ROOT=Path(__file__).parent
class Tests(unittest.TestCase):
    def test_common_shocks(self):
        for case in range(10):
            args=(case,['A','B','C','D'],[(1,1)]*100)
            a,b=simulate(*args),simulate(*args,True)
            self.assertEqual(a,simulate(*args))
            # Discovery changes later marriages, hence future deeds can change.
            # Compare the shared pre-intervention history excluding scheduling.
            def initial(events):
                return [{k:v for k,v in x.items() if k!='open_at'}
                        for x in events if x['year']<8]
            self.assertEqual(initial(a),initial(b))
            self.assertTrue(all(e['open_at']==7 for e in b if e['kind']=='letter'))
            self.assertEqual(sum(x['kind']=='legacy' for x in a),12)
            self.assertEqual(len(plan(dict(events=a,changed=[]),Counter())),8)
    def test_checkpoints(self):
        data=json.loads((ROOT/'samples.json').read_text())
        self.assertEqual([p['gen'] for p in data],list(CHECK))
        self.assertTrue(all((p['case'],p['arm'])==(400,1) for p in data))
        self.assertTrue(all(p['events']==data[0]['events'] for p in data))
        for score in json.loads((ROOT/'audit.json').read_text()).values():
            self.assertEqual(score['copied'],0)
            self.assertGreater(score['matched'],score['shuffled'])
