import unittest
from tell import *

class Witness(unittest.TestCase):
    def test_roles(self):
        result=json.loads(Path(__file__).with_name('performance.json').read_text())
        self.assertEqual(set(result),set(BRANCHES))
        for group in result.values():
            self.assertEqual(list(group),[ROSE,WILLEM,'Mera Rillbank','Corin Gannet'])
            self.assertEqual(set(group[WILLEM]['packet']['facts']),
                             {'separation','kept','punishment','forgiveness'})
            for who in ('Mera Rillbank','Corin Gannet'):
                p=group[who]['packet']
                self.assertEqual(set(p['facts']),{'estate','report','dispute','faith'})
                for o in p['things'].values(): self.assertEqual(set(o),{'state','mark','age'})
                self.assertEqual('letter' in p['things'],who=='Mera Rillbank')
                for line in group[who]['lines']:
                    if line['source'] in group[who]['beliefs']:
                        self.assertIn('ccomp',line['trace'][0]['order'])
            self.assertEqual(group['Corin Gannet']['packet']['facts']['report'],None)

    def test_witness_mask(self):
        seq=[dict(kind='letter',truth=True,belief=False)]
        self.assertEqual(testimony(seq),testimony([dict(seq[0],belief=True),dict(kind='secret')]))
        self.assertNotEqual(testimony(seq),testimony(seq+[dict(kind='blood')]))

    def test_metrics(self):
        stats=json.loads(Path(__file__).with_name('metrics.json').read_text())
        for score in stats.values(): self.assertLess(score['evidence'],score['prior'])
