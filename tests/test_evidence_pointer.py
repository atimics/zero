"""Host boundary and causal/counterfactual conformance before any training."""
import sys
import unittest
from pathlib import Path
from collections import Counter
import copy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from evidence_pointer import *

class EvidencePointers(unittest.TestCase):
    def test_split_and_replay(self):
        data={s:data_split(s) for s in FAMILIES}
        self.assertTrue(validate_splits(data))
        self.assertEqual(data,{s:data_split(s) for s in FAMILIES})
        self.assertEqual(len(data["train"]),96)
        self.assertEqual(len(data["confirm"]),16)
    def test_exact_oracle(self):
        for pair in data_split("confirm",16):
            a,b,h=pair
            self.assertEqual(a["target_ids"],b["target_ids"])
            self.assertEqual(resolve(a["packet"],a["target"])["relation"],"before")
            self.assertEqual(resolve(b["packet"],b["target"])["relation"],"after")
            self.assertEqual(h["target"],ABSTAIN)
            self.assertEqual([e for e in b["history"] if e in h["visible"]],h["visible"])
            for r in pair:
                for candidate in CANDIDATES:
                    v=resolve(r["packet"],candidate)
                    self.assertEqual(v["status"]=="verified",candidate==r["target"] and candidate!=ABSTAIN)
    def test_transforms(self):
        for pair in data_split("confirm",16):
            for kind in ("permute","rename"):
                for a,b in zip(pair,transform(pair,kind)):
                    self.assertEqual(a["target_ids"],b["target_ids"])
                    self.assertNotEqual(a["packet"]["prompt"],b["packet"]["prompt"])
                    self.assertEqual(a["target"]==ABSTAIN,b["target"]==ABSTAIN)
                    self.assertEqual(resolve(a["packet"],a["target"]).get("relation"),resolve(b["packet"],b["target"]).get("relation"))
            shuffled=shuffled_targets(pair,47)
            self.assertEqual(shuffled[0],shuffled[1]);self.assertEqual(shuffled[2],ABSTAIN)
    def test_scope_and_balance(self):
        for pair in data_split("confirm",16):
            patterns=[]
            for r in pair:
                slots=r["packet"]["slots"]
                self.assertEqual(len(slots),4)
                patterns.append((sorted(Counter(x["ref"] for x in slots).values()),
                                 sorted(Counter(x["role"] for x in slots).items()),
                                 sum(x["trusted"] for x in slots)))
                self.assertNotIn(r["world"],r["packet"]["prompt"])
                self.assertTrue(all(x["source"]["id"] not in r["packet"]["prompt"] for x in slots))
            self.assertEqual(patterns[0],patterns[2])
            r=pair[0];v=[dict(e) for e in r["visible"]];v[0]["visible_to"]=[]
            with self.assertRaises(ValueError):packetize(r["world"],r["actor"],r["query"],r["roles"],v)
    def test_sidecar_tamper_rejected(self):
        pair=data_split("confirm")[0]
        packet=copy.deepcopy(pair[0]["packet"])
        packet["slots"][0]["trusted"]=not packet["slots"][0]["trusted"]
        with self.assertRaises(ValueError):oracle(packet)
if __name__=="__main__":unittest.main()
