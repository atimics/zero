import sys
import unittest
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments/grounded-5m"))
from neutral_train import FAMILIES,generate_pairs,permute
import grounded_5m as pilot

class NeutralPilot(unittest.TestCase):
    def test_split_counts_and_replay(self):
        datasets={s:generate_pairs(s) for s in FAMILIES}
        pilot.check_splits(datasets)
        self.assertEqual(len(datasets["train"]),64)
        self.assertEqual(len(datasets["confirm"]),16)
        self.assertEqual(datasets,{s:generate_pairs(s) for s in FAMILIES})
    def test_matching_and_ambiguity(self):
        for pair in generate_pairs("confirm",64):
            a,b,h=pair
            self.assertEqual((a["target"],b["target"],h["target"]),pilot.LABELS)
            patterns=[]
            for row in pair:
                self.assertEqual(len(row["visible"]),4)
                self.assertTrue(all(e["ref"].startswith("entry-") for e in row["history"]))
                patterns.append(sorted(Counter(e["ref"] for e in row["visible"]).values()))
            self.assertEqual(patterns[0],patterns[1])
            self.assertEqual(patterns[0],patterns[2])
            self.assertEqual([e for e in b["history"] if e in h["visible"]],h["visible"])
    def test_permutation(self):
        for pair in generate_pairs("confirm",64):
            other=permute(pair)
            for a,b in zip(pair,other):
                self.assertEqual(a["target"],b["target"])
                self.assertNotEqual(a["prompt"],b["prompt"])
                self.assertEqual(sorted(e["id"] for e in a["visible"]),sorted(e["id"] for e in b["visible"]))
                self.assertEqual([e for e in b["history"] if e in b["visible"]],b["visible"])

if __name__=="__main__":unittest.main()
