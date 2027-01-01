#!/usr/bin/env python3
"""Independent integrity and gate calculation for the corrective neutral pilot."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
from verify import verify, read
from neutral_train import FAMILIES,generate_pairs,permute
import grounded_5m as pilot

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def metrics(pairs,scored):
    indexed={r["prompt_sha256"]:r for pair in pairs for r in pair}
    assert {r["prompt_sha256"] for r in scored["rows"]}==set(indexed)
    grouped=defaultdict(list);by_view=defaultdict(lambda:[0,0]);by_pattern=defaultdict(lambda:[0,0])
    for row in scored["rows"]:
        source=indexed[row["prompt_sha256"]]
        assert row["target"]==source["target"]
        pred=min(pilot.LABELS,key=row["candidate_nats"].get)
        assert row["predicted"]==pred
        correct=int(pred==row["target"])
        view=source["view"]
        by_view[view][0]+=correct;by_view[view][1]+=1
        pattern=",".join(str(n) for n in sorted(Counter(e["ref"] for e in source["visible"]).values()))
        by_pattern[pattern][0]+=correct;by_pattern[pattern][1]+=1
        if view=="observed":grouped[row["world"]].append(correct)
    observed,total=by_view["observed"]
    both=sum(all(x) for x in grouped.values())
    hidden=sum(v[0] for k,v in by_view.items() if k!="observed")
    assert (observed,total,both,hidden)==(scored["observed_correct"],scored["observed_total"],scored["both_correct"],scored["hidden_correct"])
    return {"observed":[observed,total],"both":[both,len(grouped)],"by_view":dict(by_view),"by_multiplicity":dict(by_pattern)}

def audit(directory):
    meta=read(directory,"metadata.json")
    aggregate=verify(directory,archived_contrastive=False)
    expected={"steps":96,"threads":2,"worlds":8,"lr":3e-5,"seed":31,"sample_tokens":32,"objective":"contrastive"}
    assert meta["settings"]==expected
    assert meta["runner_sha256"]==sha(Path(pilot.__file__))
    robustness=read(directory,"neutral-robustness.json")
    assert robustness["wrapper_sha256"]==sha(Path(__file__).with_name("neutral_train.py"))
    assert robustness["settings"]==expected and robustness["pilot_runner_sha256"]==meta["runner_sha256"]
    for split in FAMILIES:
        actual=read(directory,split+"-pairs.json")
        assert actual==generate_pairs(split,worlds=8)
    original=read(directory,"confirm-pairs.json")
    alt=[permute(p) for p in original]
    assert robustness["confirm_sha256"]==meta["split_hashes"]["confirm"]
    assert alt==robustness["variants"]
    assert hashlib.sha256(pilot.canonical(alt).encode()).hexdigest()==robustness["variant_sha256"]
    results=read(directory,"results.json")
    summary={}
    for arm,r in results.items():
        raw=r["evaluation"]["confirm"]["tasks"]
        alternate=robustness["scores"][arm]
        assert alternate["weights_sha256"]==r["weights_sha256"]
        prior={x["prompt_sha256"]:x["predicted"] for x in raw["rows"]}
        mapping={x["prompt_sha256"]:x["original_prompt_sha256"] for pair in alt for x in pair}
        changes=sum(x["predicted"]!=prior[mapping[x["prompt_sha256"]]] for x in alternate["tasks"]["rows"])
        assert changes==alternate["changed_predictions"]
        summary[arm]={"original":metrics(original,raw),"permuted":metrics(alt,alternate["tasks"]),"changed_predictions":changes}
    g=summary["grounded"];c=summary["shuffled"]
    def hidden(m):return sum(v[0] for k,v in m["by_view"].items() if k!="observed")
    gate={}
    for label in ("original","permuted"):
        gate[label+"_paired_12"]=g[label]["both"][0]>=12
        gate[label+"_unknown_15"]=hidden(g[label])>=15
        gate[label+"_margin_4"]=g[label]["both"][0]-c[label]["both"][0]>=4
    gate["changed_predictions_at_most_4"]=g["changed_predictions"]<=4
    for split in ("validation","test"):
        delta=results["grounded"]["evaluation"][split]["literary"]["bits_per_byte"]-results["base"]["evaluation"][split]["literary"]["bits_per_byte"]
        gate[split+"_retention_0.01"]=delta<=.010
    gate["all_passed"]=all(gate.values())
    assert gate==read(directory,"neutral-gate.json")
    schedule=read(directory,"schedule.json")
    visited=set(i for i,_ in schedule)
    all_pairs=read(directory,"train-pairs.json")
    coverage={"sampled_original_pairs":sum(i<len(all_pairs)//2 for i in visited),
              "sampled_augmented_pairs":sum(i>=len(all_pairs)//2 for i in visited),
              "total_per_variant":len(all_pairs)//2,"distinct_worlds":len({all_pairs[i][0]["world"] for i in visited}),
              "worlds_both_variants":sum(i in visited and i+len(all_pairs)//2 in visited for i in range(len(all_pairs)//2))}
    return {"summary":summary,"gate":gate,"training_coverage":coverage,
            "base_audit":aggregate,"warning":"Single seed, synthetic order task. No claim of narrative improvement."}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("directory",type=Path);a=p.parse_args()
    print(json.dumps(audit(a.directory),indent=2))
