#!/usr/bin/env python3
"""Audit preserved pilot data and report the predeclared advancement gate."""
import argparse
import hashlib
import json
import math
from pathlib import Path

LABELS = (" public", " sealed", " unknown")


def same(a,b):
    return math.isclose(a,b,rel_tol=1e-6,abs_tol=1e-7)


def read(directory,name):
    return json.loads((directory/name).read_text())


def verify(directory, archived_contrastive=True):
    meta=read(directory,"metadata.json")
    results=read(directory,"results.json")
    schedule=read(directory,"schedule.json")
    assert len(schedule)==meta["settings"]["steps"]
    assert set(results)=={"base","shuffled","grounded"}
    assert results["base"]["weights_sha256"]==meta["model_sha256"]
    assert meta["config"]=={"vocab":2048,"context":1024,"dim":256,"heads":8,"layers":6,"ff":960}
    assert all(results["grounded"][key]==results["shuffled"][key]
               for key in ("training_input_tokens","training_target_tokens"))
    membership={k:{} for k in ("world","author","family","prompt_sha256")}
    dataset={}
    for split,expected in meta["split_hashes"].items():
        pairs=read(directory,split+"-pairs.json")
        encoded=json.dumps(pairs,ensure_ascii=True,sort_keys=True,separators=(",",":")).encode()
        assert hashlib.sha256(encoded).hexdigest()==expected
        dataset[split]=pairs
        for pair in pairs:
            assert sorted(x["target"] for x in pair)==sorted(LABELS)
            assert len({x["world"] for x in pair})==1
            for row in pair:
                assert hashlib.sha256(row["prompt"].encode()).hexdigest()==row["prompt_sha256"]
                for key,seen in membership.items():
                    assert seen.setdefault(row[key],split)==split
                assert all(event in row["history"] for event in row["visible"])
                observed=[x["kind"] for x in row["visible"] if x["ref"]==row["document"]]
                target=LABELS[0] if observed==["receive","close"] else LABELS[1] if observed==["close","receive"] else LABELS[2]
                assert target==row["target"]
    assert all(0<=i<len(dataset["train"]) and len(starts)==2
               and all(0<=a<=meta["books"]["98"]["tokens"]-96 for a in starts)
               for i,starts in schedule)
    summary={}
    for arm,result in results.items():
        assert len(result["loss_history"])==(0 if arm=="base" else len(schedule))
        assert all(math.isfinite(x) for x in result["loss_history"])
        assert len(result["weights_sha256"])==64
        for sample in result["samples"]:
            assert len(sample["generationTokenIds"])==meta["settings"]["sample_tokens"]
            assert sample["promptTokenIds"]
            assert all(type(x)==int and 0<=x<meta["config"]["vocab"]
                       for x in sample["generationTokenIds"]+sample["promptTokenIds"])
            assert len(sample["promptTokenIds"])+len(sample["generationTokenIds"])<=meta["config"]["context"]
            assert sample["rawContinuation"] is not None
        summary[arm]={}
        for split,evaluation in result["evaluation"].items():
            task=evaluation["tasks"]
            indexed={(x["world"],x["prompt_sha256"]):x for pair in dataset[split] for x in pair}
            assert len(indexed)==len(task["rows"])
            seen=set()
            observed=hidden=0
            paired={}
            for row in task["rows"]:
                key=(row["world"],row["prompt_sha256"])
                assert key not in seen
                seen.add(key)
                assert indexed[key]["target"]==row["target"]
                scores=row["candidate_nats"]
                assert set(scores)==set(LABELS) and all(math.isfinite(n) for n in scores.values())
                predicted=min(LABELS,key=lambda label:scores[label])
                assert row["predicted"]==predicted
                assert same(row["correct_nats"],scores[row["target"]])
                assert same(row["margin_nats"],min(scores[t] for t in LABELS if t!=row["target"])-scores[row["target"]])
                correct=predicted==row["target"]
                if row["target"]==LABELS[2]:
                    hidden+=int(correct)
                else:
                    observed+=int(correct)
                    paired.setdefault(row["world"],[]).append(correct)
            assert all(len(p)==2 for p in paired.values())
            both=sum(all(p) for p in paired.values())
            assert (task["observed_correct"],task["observed_total"],task["hidden_correct"],task["hidden_total"],
                    task["both_correct"],task["pairs"])==(observed,2*len(paired),hidden,len(paired),both,len(paired))
            assert same(task["target_nats_per_token"],sum(x["correct_nats"] for x in task["rows"])/sum(x["target_tokens"] for x in task["rows"]))
            metrics={"observed":[observed,2*len(paired)],"hidden":[hidden,len(paired)],"paired":[both,len(paired)],
                     "nats_per_target_token":task["target_nats_per_token"]}
            if "literary" in evaluation:
                literary=evaluation["literary"]
                assert same(literary["bits_per_byte"],literary["nats"]/(math.log(2)*literary["bytes"]))
                if "rows" in literary:
                    assert len(literary["rows"])==8
                    for key in ("nats","target_tokens","bytes"):
                        assert same(literary[key],sum(r[key] for r in literary["rows"]))
                metrics["literary_bits_per_byte"]=literary["bits_per_byte"]
            summary[arm][split]=metrics
    gate=None
    if meta["settings"].get("objective")=="contrastive" and archived_contrastive:
        assert _settings(meta["settings"])=={"steps":96,"threads":2,"worlds":8,"lr":3e-5,"seed":31,"sample_tokens":32,"objective":"contrastive"}
        confirmed=summary["grounded"]["confirm"]
        shuffled=summary["shuffled"]["confirm"]
        assert confirmed["paired"][1]==confirmed["hidden"][1]==16
        gate={"paired_at_least_12":confirmed["paired"][0]>=12,
              "hidden_at_least_15":confirmed["hidden"][0]>=15,
              "paired_margin_at_least_4":confirmed["paired"][0]-shuffled["paired"][0]>=4}
        for s in ("validation","test"):
            delta=summary["grounded"][s]["literary_bits_per_byte"]-summary["base"][s]["literary_bits_per_byte"]
            gate[s+"_retention_bpb_at_most_0.01"]=delta<=.010
        gate["all_passed"]=all(gate.values())
        sensitivity=read(directory,"neutral-sensitivity.json")
        assert hashlib.sha256((directory.parent/"neutral_sensitivity.py").read_bytes()).hexdigest()==sensitivity["source_sha256"]
        assert hashlib.sha256((directory/"confirm-pairs.json").read_bytes()).hexdigest()==sensitivity["source_receipt_sha256"]
        assert hashlib.sha256((directory/"results.json").read_bytes()).hexdigest()==sensitivity["parent_results_sha256"]
        assert sensitivity["checkpoint_hashes"]=={arm:r["weights_sha256"] for arm,r in results.items()}
        original={r["prompt_sha256"]:r for pair in dataset["confirm"] for r in pair}
        for variant,pairs in sensitivity["variants"].items():
            variants={r["prompt_sha256"]:r for pair in pairs for r in pair}
            for row in variants.values():
                source=original[row["original_prompt_sha256"]]
                assert source["target"]==row["target"] and source["world"]==row["world"]
                assert len(row["visible"])==3 and all(x["ref"].startswith("entry-") for x in row["visible"])
                assert [x["kind"] for x in source["visible"] if x["ref"]==source["document"]]==[x["kind"] for x in row["visible"] if x["ref"]==row["document"]]
            for arm,scores in sensitivity["scores"].items():
                scored=scores[variant]
                paired={};hidden=observed=0
                assert {r["prompt_sha256"] for r in scored["rows"]}==set(variants)
                for row in scored["rows"]:
                    assert row["target"]==variants[row["prompt_sha256"]]["target"]
                    pred=min(LABELS,key=row["candidate_nats"].get)
                    assert row["predicted"]==pred
                    correct=pred==row["target"]
                    if row["target"]==LABELS[2]:hidden+=correct
                    else:
                        observed+=correct
                        paired.setdefault(row["world"],[]).append(correct)
                assert (observed,hidden,sum(all(v) for v in paired.values()))==(scored["observed_correct"],scored["hidden_correct"],scored["both_correct"])
        transfer=read(directory,"hearing-transfer.json")
        assert hashlib.sha256((directory/"hearing-fixture.json").read_bytes()).hexdigest()==transfer["fixture_sha256"]
        assert transfer["tokenizer_sha256"]==meta["tokenizer_sha256"]
        for arm,evidence in transfer["results"].items():
            assert evidence["weights_sha256"]==results[arm]["weights_sha256"]
            assert len(evidence["rows"])==2
            for row in evidence["rows"]:
                assert hashlib.sha256(row["prompt"].encode()).hexdigest()==row["prompt_sha256"]
                assert row["branch"] not in row["prompt"]
                assert min(row["scores"],key=row["scores"].get)==row["prediction"]
            assert evidence["both_correct"]==all(r["target"]==r["prediction"] for r in evidence["rows"])
        updated=read(directory,"hearing-transfer-updated.json")
        assert hashlib.sha256((directory/"hearing-fixture-updated.json").read_bytes()).hexdigest()==updated["fixture_sha256"]
        for arm in transfer["results"]:
            for a,b in zip(transfer["results"][arm]["rows"],updated["results"][arm]["rows"]):
                for key in ("prompt","scores","target","prediction","promptTokenIds","generationTokenIds","rawContinuation","fullDecoded"):
                    assert a[key]==b[key]
    return {"summary":summary,"contrastive_gate":gate,
            "warning":"Archived data integrity and arithmetic only; exact weights and retokenization require pinned Torch runtime. Synthetic tag scores are not free-form story quality."}


def _settings(values):
    return {k:values[k] for k in ("steps","threads","worlds","lr","seed","sample_tokens","objective")}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directories",type=Path,nargs="+")
    args=p.parse_args()
    for directory in args.directories:
        print(json.dumps(verify(directory),indent=2))
