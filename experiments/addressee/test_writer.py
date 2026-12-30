import unittest
from writer import *

class Tests(unittest.TestCase):
    def test_personal(self):
        a=dict(kind='legacy',actor='A',target='A',estate=2,dispute=1,deed={'truth':True})
        other=dict(kind='love',actor='B',target='C')
        self.assertEqual(private(None,'A',[a,other]),dict(estate=2,dispute=1,events=['legacy']))

    def test_read_before_echo(self):
        s=Shelf()
        s.enter('A Hill')
        b=s.publish('A Hill',['morning','evening'])
        s.advance(26)
        s.enter('B Hill')
        self.assertFalse(page_words(s,'B Hill','A Hill'))
        s.read('B Hill',b,1)
        self.assertEqual(page_words(s,'B Hill','A Hill'),Counter(evening=1))

    def test_conditioning(self):
        l=Listener()
        for k in CUES: l.study([k],['rain']*10)
        l.study(['future'],['light']*20)
        l.prepare()
        self.assertGreater(l.score('future',['light']),l.score('dead',['light']))
