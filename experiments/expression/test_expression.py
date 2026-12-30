import unittest
from perform102 import *

class TestExpression(unittest.TestCase):
    def test_preposition(self):
        b=dict(author='Rose',recipient='Willem',
               plan=[dict(actor='Rose',target='Mera',kind='letter')],
               final=['I wrote then to Mera.'])
        gov=acquire([b],{'then':{'IN':1,'RB':7},'to':{'TO':12}})
        self.assertEqual(gov['letter'],[('wrote','to',1)])

    def test_induction(self):
        rows=[(['i','saw','you'],'start','book',3),(['the','red','flower'],'end','book',4)]
        tags={'the':{'DT':1},'red':{'JJ':1},'flower':{'NN':1},'saw':{'VBD':1}}
        patterns,images=extract(rows,tags)
        self.assertEqual(patterns[0][-3:],(0,2,1))
        self.assertEqual(images[0][2:],('book',4))

    def test_copy_guard(self):
        self.assertTrue(banned(list('zabcdez'),{tuple('abcde')}))
        self.assertFalse(banned(list('zabcdfz'),{tuple('abcde')}))

    def test_direction(self):
        v=Bard.__new__(Bard)
        v.patterns=[(('i','saw','you'),'end','book',1,0,2,1)]
        v.gov={'love':[('loved','',1)]}
        v.tags={}
        args=dict(kind='love',actor='Maud',target='Mera',year=6)
        book=dict(author='Mera',recipient='child')
        self.assertEqual(v.phrase(args,book,random.Random(1))[0],['Maud','loved','me'])

    def test_evaluation_import(self):
        e=dict(kind='love',actor='A',target='B')
        b=dict(author='A',plan=[e,dict(kind='warn')],final=['',''])
        self.assertEqual(evaluate(Ranker(),[b],'final')['direction']['tie'],1)
