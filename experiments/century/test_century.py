import unittest
from chorus import R, private, public, archive, markdown, SPLIT, Path, json

ROOT=Path(__file__).parent


class TestCentury(unittest.TestCase):
    def test_identity_and_labels_not_inputs(self):
        r=R(*([0]*len(R._fields)))
        other=r._replace(id=100,name='X',seed=99,parent=12,author=44,recipient=78,
                         newtrust=88,newvow=1,original=3,date=111,memory=90,filed=80)
        self.assertEqual(public(r,r),public(other,r))
        self.assertEqual(private(r),private(other._replace(action=2)))
        self.assertEqual(archive(r,r),archive(other,other))

    def test_release(self):
        stories=json.loads((ROOT/'plays.json').read_text())
        self.assertEqual([p['seed'] for p in stories],list(range(SPLIT,51080)))
        self.assertEqual(markdown(stories),(ROOT/'Tragedies.md').read_text())
        for p in stories:
            self.assertEqual([len(s['lines']) for s in p['sections']],[4,4,2,2])
            for arm in p['evidence']:
                self.assertLess(arm['source_day'],arm['inherited_day'])
                self.assertGreater(arm['final_generation'],0)
                if arm['correction']:
                    self.assertNotEqual(arm['original'],arm['handed_down'])
                    self.assertEqual(arm['original'],arm['adult_account'])


if __name__=='__main__':
    unittest.main()
