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
