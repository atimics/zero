import unittest
from shelf import *

class Books(unittest.TestCase):
    def setUp(self):
        self.s=s=Shelf()
        s.advance(2)
        s.enter('A Hill')
        s.enter('B Town')
        self.b=s.bind('Sonnets','A Hill')

    def test_no_learning_by_possession(self):
        s,b=self.s,self.b
        self.assertFalse(s.people[b.owner].words)
        s.lend(b,'A Hill','B Town')
        with self.assertRaises(ValueError): s.read('A Hill',b,0)
        s.read('B Town',b,0)
        self.assertEqual(s.people['B Town'].words,Counter(tokens('Sonnets',0)))
        s.advance(26)
        s.enter('C Hill')
        self.assertEqual(b.holder,'C Hill')
        self.assertFalse(s.people['C Hill'].words)
        with self.assertRaises(ValueError): s.read('B Town',b,0)

    def test_damage_and_copy(self):
        s,b=self.s,self.b
        s.read('A Hill',b,0)
        s.damage(b)
        c=s.bind(b.title,'A Hill',b)
        self.assertNotIn(0,c.leaves)
        with self.assertRaises(ValueError): s.read('A Hill',b,0)
        s.damage(b)
        self.assertNotEqual(b.leaves,c.leaves)
        s.advance(300)
        with self.assertRaises(ValueError): s.read('A Hill',c,1)
        self.assertEqual(s.people['A Hill'].words,Counter(tokens('Sonnets',0)))

    def test_prefix(self):
        events=json.loads((ROOT/'composition/case.jsonl').read_text())['events']
        s=replay(events,400,70)
        self.assertEqual(s.log,replay([e for e in events if e['year']<=70],400,70).log)
        self.assertNotIn('Corin Gannet',s.people)
        with self.assertRaises(ValueError): s.advance(69)

    def test_counterfactual(self):
        case=json.loads((ROOT/'composition/case.jsonl').read_text())
        normal=replay(case['events'],case['case'])
        unread=replay(case['events'],case['case'],access=False)
        lost=replay(case['events'],case['case'],lose_copies=True)
        early=replay(case['early_discovery'],case['case'])
        self.assertTrue(all(not p.words for p in unread.people.values()))
        self.assertEqual(normal.people['Rose Rillbank'].words,lost.people['Rose Rillbank'].words)
        self.assertEqual(normal.people['Mera Rillbank'].words,lost.people['Mera Rillbank'].words)
        self.assertNotEqual(normal.people['Corin Gannet'].words,lost.people['Corin Gannet'].words)
        self.assertEqual(early.people['Corin Gannet'].words,lost.people['Corin Gannet'].words)
        self.assertEqual([e for e in normal.log if e[0]<33],[e for e in early.log if e[0]<33])
