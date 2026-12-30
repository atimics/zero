from scribe import *
import unittest

class Press(unittest.TestCase):
    def setUp(self):
        s=self.s=Shelf()
        s.enter('A Hill')
        self.b=s.publish('A Hill',['first','second','third','last'])
        s.advance(26)
        s.enter('B Hill')

    def test_notes(self):
        s,b=self.s,self.b
        with self.assertRaises(ValueError): s.annotate('B Hill',b,1,'unread')
        s.read('B Hill',b,1)
        s.annotate('B Hill',b,1,'ink')
        self.assertFalse(s.people['B Hill'].words['ink'])
        s.advance(51)
        s.enter('C Hill')
        self.assertEqual(b.author,'A Hill')
        self.assertEqual(b.owner,'C Hill')
        s.read('C Hill',b,0)
        self.assertFalse(s.people['C Hill'].words['ink'])
        s.read('C Hill',b,1)
        self.assertEqual(s.people['C Hill'].words['ink'],1)
        with self.assertRaises(ValueError): s.publish('B Hill',['late'])

    def test_damage(self):
        s,b=self.s,self.b
        for p in (0,1):
            s.read('B Hill',b,p)
            s.annotate('B Hill',b,p,str(p))
        s.damage(b)
        c=s.bind(b.title,'B Hill',b)
        self.assertEqual(c.author,b.author)
        self.assertEqual(c.parent,b.uid)
        self.assertEqual(c.margins,[(26,'B Hill',1,'1')])
        with self.assertRaises(ValueError): c.text(0)
        s.annotate('B Hill',b,1,'later')
        self.assertEqual(len(c.margins),1)

    def test_loans(self):
        s,b=self.s,self.b
        s.enter('D Lake')
        s.lend(b,'B Hill','D Lake')
        with self.assertRaises(ValueError): s.read('B Hill',b,1)
        s.read('D Lake',b,1)
        s.annotate('D Lake',b,1,'pencil')
        self.assertEqual(b.owner,'B Hill')
