from language import *
import unittest

class Speech(unittest.TestCase):
    def test_performances(self):
        records=json.loads(Path(__file__).with_name('conversation.json').read_text())
        self.assertEqual(list(records),list(old.BRANCHES))
        for d in records.values():
            topics=set()
            for i,t in enumerate(d['turns'][:6]):
                self.assertEqual(t['speaker'],CAST[i%2])
                line=t['lines'][0]
                if i%2:
                    self.assertEqual(line['topic'],topic)
                    self.assertNotEqual(line['mode'],'ask')
                else:
                    topic=line['topic']
                    self.assertNotIn(topic,topics)
                    topics.add(topic)
            h=()
            for i,a in enumerate(d['actions']):
                p=d['turns'][6+i]['policy']
                self.assertIn(a,legal(h))
                self.assertAlmostEqual(sum(p.values()),1)
                self.assertEqual(a,max(p,key=p.get))
                h+=(a,)
            self.assertFalse(legal(h))
            for t in d['turns']:
                for l in t['lines']:
                    self.assertTrue(l['trace'])
                    self.assertTrue(all(s['source'] for s in l['trace']))

    def test_channel(self):
        data=json.loads(Path(__file__).with_name('metrics.json').read_text())
        self.assertEqual(data['strings'],len(MODES)*len(REL)*2)
        self.assertEqual(data['explored'],data['strings'])
        self.assertEqual(data['bidmute']['dialogue'],0)
        self.assertGreater(data['bidmute']['actions'],0)
