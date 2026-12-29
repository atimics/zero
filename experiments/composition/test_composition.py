import json, unittest
from pathlib import Path
from perform import concepts, structure
from syntax import rule,linearize
from lyric import five,blocklist

ROOT=Path(__file__).parent


class Composition(unittest.TestCase):
    def test_full_history(self):
        source=json.loads((ROOT/'case.jsonl').read_text())
        self.assertEqual((source['case'],source['arm']),(400,1))
        output=json.loads((ROOT/'raw.json').read_text())
        banned=blocklist()
        for k in ['events','early_discovery']:
            want=[e for e in source[k] if {e['actor'],e['target']}=={'Rose Rillbank','Willem Gannet'}]
            self.assertEqual([s['event'] for s in output[k]],want)
            verse=[]
            for s in output[k]:
                self.assertEqual(concepts(s['event']),[r['facts'] for r in s['record']])
                self.assertEqual(len(s['verse']['grafts']),2)
                verse.extend(s['verse']['text'][:-1].lower().split())
            self.assertTrue(banned.isdisjoint(five(verse)))
        # The letter carries a different future opening date in the alternate history.
        for a,b in zip(output['events'][:4],output['early_discovery'][:4],strict=True):
            self.assertEqual(a['verse'],b['verse'])
            self.assertEqual(a['record'],b['record'])
            self.assertEqual({k:v for k,v in a['event'].items() if k!='open_at'},
                             {k:v for k,v in b['event'].items() if k!='open_at'})
        self.assertNotEqual(output['events'][3]['event']['open_at'],
                            output['early_discovery'][3]['event']['open_at'])

    def test_learned_order(self):
        # Alter only learned counts and verify that the same input changes order.
        m={'rules':{},'forms':{},'source':{}}
        fact=dict(predicate='go',agent='Ada')
        for order in ('@ nsubj','nsubj @'):
            for key,choice in [('NNP|@','@'),('VBD|@ nsubj',order)]:
                m['rules'][key]={choice:1}
                m['source'][key+'|'+choice]=['test',0]
            words,_=linearize(m,structure(fact))
            self.assertEqual(words,order.replace('nsubj','Ada').replace('@','go').split())


if __name__=='__main__': unittest.main()
