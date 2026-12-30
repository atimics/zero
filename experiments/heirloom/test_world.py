import unittest
from chronicle import *

class TestWorld(unittest.TestCase):
    def test_clock(self):
        h=World(*VOICE,52)
        h.use(next(a for a in h.available(h.reader) if a.verb=='set'),h.reader)
        h.use(next(a for a in h.available(h.reader) if a.verb=='lit'),h.reader)
        other=deepcopy(h)
        h.advance(74)
        for quarter in range(1,89): other.advance(52+quarter/4)
        self.assertEqual(snapshot(h),snapshot(other))
        self.assertEqual(h.state['lamp'],'cold')
        self.assertEqual(h.state['cup'],'shelf')
        h.advance(99)
        self.assertNotIn('cloak',h.objects)
        self.assertFalse(any(a.item=='cloak' for a in h.available(h.reader)))

    def test_transfer(self):
        row=json.loads(CASE.read_text())
        perf=json.loads(Path(__file__).with_name('performance.json').read_text())
        self.assertEqual(perf['events'][:4],perf['early_discovery'][:4])
        for b in BRANCHES:
            scenes=perf[b]
            seq=[e for e in row[b] if {e['actor'],e['target']}==VOICE.keys()]
            h=World(*VOICE,seq[0]['year'])
            for e,s in zip(seq+successors(row[b],h,74),scenes,strict=True):
                if e['kind']=='legacy': h.inherit(e)
                else: h.event(e)
                self.assertEqual(snapshot(h),s['before'])
                if s['gesture']: h.use(Act(**s['gesture']),s['person'])
                self.assertEqual(snapshot(h),s['after'])
            self.assertEqual(h.objects['letter'].owner,'Mera Rillbank')
            self.assertEqual(h.objects['cloak'].owner,'Corin Gannet')
            self.assertEqual(h.objects['letter'].uid,scenes[3]['after']['letter']['uid'])
            self.assertEqual(h.objects['cloak'].uid,scenes[0]['after']['cloak']['uid'])

    def test_wrong_deed(self):
        h=World(*VOICE,52)
        h.event(dict(year=56,kind='letter'))
        h.inherit(dict(actor='Mera Rillbank',year=76,deed=dict(writer='Other',filed=56)))
        self.assertEqual(h.objects['letter'].owner,h.reader)
