import unittest
from corpus import dataset
from expert import train, parse, render
from evaluate import evaluate
from memory import Memory, changes


class SemanticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.accounts, _ = dataset()
        cls.model = train(cls.rows)
        cls.report = evaluate(cls.model)

    def test_split_and_regression(self):
        r = self.report
        self.assertTrue(set(r['train_worlds']).isdisjoint(r['evaluation_worlds']))
        for key, (correct, total) in r['scores'].items():
            self.assertGreater(total, 0, key)
            self.assertEqual(correct, total, key)
        self.assertEqual(r['company_history'], [(61,'Rodric Tallyman'),(100,'Foryn Underwheel')])
        self.assertEqual(r['focus']['Which band did they join?'],'The Unpaid Company')
        self.assertEqual(r['hypothetical'][1]['effects'][0]['previous'],'war')
        self.assertEqual(r['hypothetical'][1]['effects'][0]['value'],'peace')

    def test_effect_coverage(self):
        for row in self.rows + self.accounts:
            self.assertTrue(list(changes(row)))
            self.assertTrue(render(self.model,row))

    def test_inferred_is_never_remembered(self):
        m = Memory(self.model,1)
        for e in self.report['masked']:
            result = m.ingest(1,1,'probe',e['prompt'])
            self.assertTrue(result['inferred'])
            self.assertFalse(result['effects'])
        self.assertFalse(m.state or m.history or m.sources)
        disabled = Memory(dict(self.model,endings={}),1)
        self.assertIsNone(disabled.ingest(1,1,'probe',e['prompt']))
        self.assertFalse(disabled.state)

    def test_provenance_and_funding(self):
        m = Memory(self.model,1901)
        reserve, funding = [r for r in self.report['observed_examples'] if r['day'] in (14,84)]
        m.ingest(1901,14,'a',reserve['text'])
        for _ in range(2):
            m.ingest(1901,84,'b',funding['text'])
        self.assertEqual(len(m.history),2)
        self.assertEqual(m.state[('reserve_gap','Hollowbarrow')],55)
        self.assertEqual(m.state[('market_funding','Hollowbarrow','Star Oath')],28)
        for args in [(1901,84,'b','conflict'), (1901,1,'c','late'), (0,99,'d','wrong')]:
            with self.assertRaises(ValueError):
                m.ingest(*args)

    def test_unsupported(self):
        for text in ['Alderwatch never closes the treaty bridge.',
                     'Alderwatch might close the bridge.', 'The moon vanished.']:
            self.assertIsNone(parse(self.model,text))


if __name__ == '__main__':
    unittest.main()
