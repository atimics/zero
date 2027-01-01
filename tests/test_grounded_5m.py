"""Fast contract checks, with heavyweight pilot separate."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from grounded_5m import generate_pairs, check_splits, observe, LABELS, shuffled_targets

class GroundedPilot(unittest.TestCase):
    def test_replay_and_split(self):
        a={s:generate_pairs(s) for s in ("train","validation","test")}
        self.assertEqual(a,{s:generate_pairs(s) for s in a})
        check_splits(a)
        with self.assertRaises(ValueError):
            check_splits({"train":a["train"],"test":a["train"]})
    def test_causal_order_and_unknown(self):
        for pair in generate_pairs("test",8):
            first,second,hidden=pair
            self.assertEqual(first["target"],LABELS[0])
            self.assertEqual(second["target"],LABELS[1])
            self.assertEqual(hidden["target"],LABELS[2])
            self.assertEqual({x["id"] for x in first["history"]},{x["id"] for x in second["history"]})
            self.assertEqual(observe(hidden["visible"],hidden["document"]),LABELS[2])
            self.assertNotIn(hidden["document"]+"\nDecision:",hidden["prompt"])
            self.assertNotIn("test:",hidden["prompt"])
            self.assertEqual(sorted(shuffled_targets(pair,17)),sorted(LABELS))
    def test_matched_hidden_receipts(self):
        for pair in generate_pairs("confirm",32,matched_hidden=True):
            first,second,hidden=pair
            self.assertTrue(all(len(row["visible"])==3 for row in pair))
            self.assertEqual(hidden["target"],LABELS[2])
            self.assertLess(sum(x["ref"]==hidden["document"] for x in hidden["visible"]),2)
            for row in (first,second):
                allowed=[x for x in row["history"] if x in hidden["visible"]]
                self.assertEqual(allowed,hidden["visible"])
    def test_decoy_order_irrelevant(self):
        for pair in generate_pairs("train",8):
            for row in pair:
                relevant=[e for e in row["visible"] if e["ref"]==row["document"]]
                decoy=[e for e in row["visible"] if e["ref"]!=row["document"]]
                self.assertEqual(observe(decoy+relevant,row["document"]),row["target"])
                self.assertEqual(observe(relevant+decoy,row["document"]),row["target"])

if __name__=="__main__":
    unittest.main()
