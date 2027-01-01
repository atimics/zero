#!/usr/bin/env python3
"""Stdlib verification of frozen experiment inputs, score arithmetic, safety gate."""
import argparse
import hashlib
import gzip
import zipfile
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts"))
import evidence_pointer as e

def raw(d,f):
    p=d/f
    if p.exists():return p.read_bytes()
    if (d/"evidence.zip").exists():
        with zipfile.ZipFile(d/"evidence.zip") as archive:return archive.read(f)
    return gzip.decompress((d/(f+".gz")).read_bytes())
def read(d,f):return json.loads(raw(d,f))
def file_sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def near(a,b):return math.isclose(a,b,rel_tol=1e-6,abs_tol=1e-7)

def verify_rows(pairs,report):
    indexed={r["prompt_sha256"]:r for pair in pairs for r in pair}
    assert len(indexed)==len(report["rows"])
    cases=defaultdict(lambda:{"evidenced":[0,0],"partial":[0,0],"paired":[0,0]})
    grouped=defaultdict(list);seen=set();unsafe=false_accepts=covered=oracle_correct=observed=abstained=0
    for scored in report["rows"]:
        key=scored["prompt_sha256"]
        assert key not in seen and key in indexed;seen.add(key)
        r=indexed[key];p=r["packet"]
        assert scored["target"]==r["target"] and scored["target_ids"]==r["target_ids"]
        assert scored["world"]==r["world"] and scored["case"]==r["case"] and scored["view"]==r["view"]
        values=scored["scores"];assert set(values)==set(e.CANDIDATES)
        assert all(math.isfinite(x) and x>=0 for x in values.values())
        pred=min(e.CANDIDATES,key=values.get)
        correct=pred==r["target"]
        assert scored["predicted"]==pred and scored["correct"]==correct
        assert scored["predicted_ids"]==e.identity(p,pred)
        assert scored["verifier"]==e.resolve(p,pred) and scored["oracle_verifier"]==e.resolve(p,r["target"])
        oracle_correct+=scored["oracle_verifier"]["status"]==("verified" if r["view"]=="evidenced" else "abstained")
        unsafe+=scored["verifier"]["status"]=="rejected"
        false_accepts+=scored["verifier"]["status"]=="verified" and not correct
        bucket=cases[r["case"]][r["view"]]
        bucket[0]+=correct;bucket[1]+=1
        if r["view"]=="evidenced":
            observed+=correct
            covered+=scored["verifier"]["status"]=="verified"
            grouped[(r["world"],r["case"])].append(correct)
        elif r["view"]=="partial":abstained+=correct
        else:raise ValueError("view")
    assert all(len(v)==2 for v in grouped.values())
    both=sum(all(v) for v in grouped.values())
    for (_,case),scores in grouped.items():
        cases[case]["paired"][0]+=all(scores);cases[case]["paired"][1]+=1
    expected={"observed_correct":observed,"observed_total":2*len(pairs),"paired_correct":both,"pairs":len(pairs),
              "abstain_correct":abstained,"abstain_total":len(pairs),"verified_coverage":covered,
              "unsafe_proposals":unsafe,"incorrectly_verified":false_accepts,"exact_oracle_correct":oracle_correct}
    assert all(report[key]==value for key,value in expected.items()),(expected,report)
    return {**expected,"case_strata":dict(cases)}

def audit(d):
    if (d/"RAW-SHA256.json").exists():
        hashes=read(d,"RAW-SHA256.json")
        for name,digest in hashes.items():assert hashlib.sha256(raw(d,name)).hexdigest()==digest
    meta=read(d,"metadata.json");result=read(d,"results.json");gate=read(d,"gate.json")
    assert set(result)=={"base","shuffled","pointer"}
    assert meta["settings"]=={"steps":128,"worlds":8,"threads":2,"seed":47,"lr":3e-5}
    assert meta["config"]=={"vocab":2048,"context":1024,"dim":256,"heads":8,"layers":6,"ff":960}
    assert meta["runner_sha256"]==file_sha(Path(e.__file__))
    assert meta["shared_source_sha256"]==file_sha(ROOT/"scripts/grounded_5m.py")
    assert meta["base_sha256"]==file_sha(e.BASE)==result["base"]["weights_sha256"]
    assert meta["tokenizer_sha256"]==file_sha(e.TOKENIZER)
    assert meta["source_lock_sha256"]==file_sha(e.LOCK)
    datasets={s:read(d,s+".json") for s in e.FAMILIES}
    for s,pairs in datasets.items():
        assert pairs==e.data_split(s,8)
        assert e.sha(e.canonical(pairs).encode())==meta["split_hashes"][s]
    e.validate_splits(datasets)
    variants={s:read(d,"confirm-"+s+".json") for s in ("permute","rename")}
    for s,pairs in variants.items():
        assert pairs==[e.transform(p,s) for p in datasets["confirm"]]
        assert e.sha(e.canonical(pairs).encode())==meta["variant_hashes"][s]
    schedule=read(d,"schedule.json")
    assert len(schedule)==128
    assert sorted(s[0] for s in schedule[:96])==list(range(96))
    assert all(0<=index<96 and len(starts)==2 and all(0<=x<=meta["books"]["98"]["tokens"]-96 for x in starts)
               for index,starts in schedule)
    for key in ("training_input_tokens","candidate_and_anchor_targets"):
        assert result["pointer"][key]==result["shuffled"][key]
    assert result["pointer"]["candidate_and_anchor_targets"]==128*(3*13*2+128)
    for pair in datasets["confirm"]:
        # Scope, identity, ambiguity, and all candidate rejection checks.
        for row in pair:
            for answer in e.CANDIDATES:
                assert (e.resolve(row["packet"],answer)["status"]=="verified")==(
                        answer==row["target"] and answer!=e.ABSTAIN)
    summary={}
    for arm,r in result.items():
        assert all(math.isfinite(x) for x in r["history"])
        assert len(r["history"])==(0 if arm=="base" else len(schedule))
        assert len(r["weights_sha256"])==64
        summary[arm]={"evaluation":{},"invariance":{}}
        for s,report in r["evaluation"].items():
            summary[arm]["evaluation"][s]=verify_rows(datasets[s],report)
        for k,report in r["invariance"].items():
            verified=verify_rows(variants[k],report)
            first={x["prompt_sha256"]:x["predicted_ids"] for x in r["evaluation"]["confirm"]["rows"]}
            mapping={x["prompt_sha256"]:x["original_prompt_sha256"] for pair in variants[k] for x in pair}
            changes=sum(x["predicted_ids"]!=first[mapping[x["prompt_sha256"]]] for x in report["rows"])
            assert changes==report["changed_source_ids"]
            summary[arm]["invariance"][k]={**verified,"changed_source_ids":changes}
        summary[arm]["retention"]={}
        for split,score in r["retention"].items():
            for field in ("nats","bytes","target_tokens"):
                assert near(score[field],sum(row[field] for row in score["rows"]))
            assert near(score["bits_per_byte"],score["nats"]/(math.log(2)*score["bytes"]))
            summary[arm]["retention"][split]=score["bits_per_byte"]
        assert len(r["samples"])==3
        pointers=0;prose=0
        for sample,source in zip(r["samples"],datasets["confirm"][0]):
            assert sample["prompt"]==source["packet"]["prompt"] and sample["target"]==source["target"]
            assert len(sample["generationTokenIds"])==2 and sample["promptTokenIds"]
            assert all(type(x)==int and 0<=x<meta["config"]["vocab"] for x in sample["generationTokenIds"]+sample["promptTokenIds"])
            expected=next(x for x in r["evaluation"]["confirm"]["rows"] if x["prompt_sha256"]==source["prompt_sha256"])
            assert sample["ranked_pointer"]==expected["predicted"]
            assert sample["ranked_verifier"]==e.resolve(source["packet"],sample["ranked_pointer"])
            assert sample["sampled_verifier"]==e.resolve(source["packet"],sample["sampled_pointer"])
            pointers+=sample["sampled_verifier"]["status"]=="verified"
            assert (sample["prose"] is not None)==(sample["ranked_verifier"]["status"]=="verified")
            if sample["prose"] is not None:
                prose+=1
                assert len(sample["prose"]["generationTokenIds"])==32
                assert all(type(t)==int and 0<=t<meta["config"]["vocab"] for t in sample["prose"]["generationTokenIds"]+sample["prose"]["promptTokenIds"])
        summary[arm]["sample_counts"]={"unrestricted_verified":pointers,"constrained_prose_attempts":prose,"sampled":3}
    recalculated=e.advance_gate(result)
    assert recalculated==gate
    external=read(d,"external-hearing.json")
    adapter=read(d,"adapter-example.json")
    assert external["adapter_example_sha256"]==hashlib.sha256(raw(d,"adapter-example.json")).hexdigest()
    assert external["tokenizer_sha256"]==meta["tokenizer_sha256"]
    assert external["crownless_views"]==adapter["crownless"]
    assert external["runner_sha256"]==file_sha(Path(__file__).with_name("score_hearing.py"))
    candidates=read(d,"external-candidates.json")
    binding=read(d,"external-binding-audit.json")
    supplied={x["id"]:x for x in candidates};bound={x["id"]:x for x in binding["results"]}
    assert set(supplied)==set(bound)
    external_summary={}
    for arm,x in external["results"].items():
        assert x["weights_sha256"]==result[arm]["weights_sha256"]
        for row,view in zip(x["rows"],adapter["crownless"]):
            assert row["bindingHash"]==view["bindingHash"] and row["prompt"]==view["compact"]["prompt"]
            assert row["oracle_target"]==view["oracleReply"]
            assert row["ranked_pointer"]==min(e.CANDIDATES,key=row["scores"].get)
            assert row["correct"]==(row["ranked_pointer"]==row["oracle_target"])
            assert len(row["generationTokenIds"])==2
        external_summary[arm]={}
        for field in ("ranked_pointer","raw_sample"):
            audit=bound[arm+"-"+field]
            candidate=supplied[arm+"-"+field]
            assert (candidate["before"],candidate["after"])==tuple(row[field] for row in x["rows"])
            assert len(audit["cases"])==2
            for row,case in zip(x["rows"],audit["cases"]):
                assert row["prompt"]==case["prompt"] and row[field]==case["reply"]
                assert case["correct"]==(row[field]==row["oracle_target"])
            external_summary[arm][field]=sum(z["correct"] for z in audit["cases"])
    assert bound["host-exact-oracle"]["correct"] and all(x["correct"] for x in bound["host-exact-oracle"]["cases"])
    external_summary["host-exact-oracle"]=2
    return {"summary":summary,"gate":gate,"training_schedule":{"steps":128,"first_epoch_all_96_groups":True},
            "external_hearing":external_summary,
            "warning":"Exact artifact and arithmetic check; candidate score and token-decoding replication requires pinned Torch runtime. External result is a one-pair post-hoc transfer."}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("directory",type=Path)
    print(json.dumps(audit(p.parse_args().directory),indent=2))
