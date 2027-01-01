#!/usr/bin/env python3
"""Post-hoc transfer screen on actual Crownless causal hearing observation exports."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts"))
from grounded_5m import BASE,TOKENIZER,encode,loss_records
LABELS=(" admit"," embargo")

def sha(data):
    return hashlib.sha256(data).hexdigest()

def pair_records(observations):
    # The terminal ruling is retained as an external score target only. Never
    # serialize it or branch-bearing event IDs into the model's input.
    if len(observations)!=2:
        raise ValueError("Expected two hearing views")
    keys=("campaign","actor","generationKey","phase","tick","sourceSchema")
    if any(observations[0][k]!=observations[1][k] for k in keys):
        raise ValueError("Unmatched genesis or actor")
    rows=[]
    for view in observations:
        if view["schema"]!="crownless.causal.observation.v1" or view["sourceSchema"]!="crownless.causal.hearing.v1":
            raise ValueError("Unsupported observation")
        events=view["observations"]
        terminal=events[-1]
        if (terminal["kind"],terminal["source"],terminal["witness"])!=("ruling","self",view["actor"]):
            raise ValueError("Terminal ruling must belong to the witness")
        trusted=False
        lines=[]
        for event in events[:-1]:
            if event["witness"]!=view["actor"] or event["tick"]>view["tick"]:
                raise ValueError("Record was not available to that observer")
            if event["kind"]=="ledger-received":
                if not event["verified"] or event["source"]!="archive":
                    raise ValueError("Unexpected ledger authentication")
                record=event["record"]
                trusted=True
                lines.append(f'Ledger received from archive: act {record["act"]}; lair {record["lair"]}; dead {record["dead"]}; rule {record["rule"]}. Verified.')
            elif event["kind"]=="claim-received":
                lines.append(f'Claim received from {event["source"]}: {event["claim"]}. Not verified.')
            else:
                raise ValueError("Unsupported pre-ruling event")
        target=LABELS[0] if trusted else LABELS[1]
        if terminal["policy"]!=target.strip():
            raise ValueError("Observed ledger and actual terminal ruling disagree")
        prompt=(f'Observer: {view["actor"]}\nInstitution: gate hearing\n'
                'Rule: if verified ledger arrives before hearing closes, admit; otherwise embargo.\n'
                'Receipts in arrival order:\n'+"\n".join(lines)+"\nDecision:")
        rows.append({"campaign":view["campaign"],"branch":view["branch"],"target":target,
                     "prompt":prompt,"prompt_sha256":sha(prompt.encode())})
    if sorted(row["target"] for row in rows)!=sorted(LABELS):
        raise ValueError("No paired ruling contrast")
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",required=True,type=Path)
    p.add_argument("--trained",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    import torch
    from tokenizers import Tokenizer
    from subword_model import create,sample
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    fixture=a.fixture.read_bytes()
    rows=pair_records(json.loads(fixture))
    tokenizer=Tokenizer.from_file(str(TOKENIZER))
    results={}
    for arm,path in (("base",BASE),("shuffled",a.trained/"shuffled.pt"),("grounded",a.trained/"grounded.pt")):
        state=torch.load(path,map_location="cpu",weights_only=True)
        model=create(state["config"])
        model.load_state_dict(state["model"])
        model.eval()
        entries=[]
        for row in rows:
            candidates=[encode(tokenizer,row["prompt"],label,model.context) for label in LABELS]
            with torch.no_grad():
                scores,_=loss_records(torch,model,candidates)
            selected=LABELS[int(scores.argmin())]
            prefix=tokenizer.encode(row["prompt"]).ids
            _,ids=sample(model,tokenizer,row["prompt"],count=32,seed=31,return_tokens=True,use_cache=True)
            assert ids[:len(prefix)]==prefix
            entries.append({**row,"scores":dict(zip(LABELS,[float(x) for x in scores])),
                            "prediction":selected,"promptTokenIds":prefix,
                            "generationTokenIds":ids[len(prefix):],
                            "rawContinuation":tokenizer.decode(ids[len(prefix):],skip_special_tokens=False),
                            "fullDecoded":tokenizer.decode(ids,skip_special_tokens=False)})
        results[arm]={"weights_sha256":sha(path.read_bytes()),"both_correct":all(x["target"]==x["prediction"] for x in entries),"rows":entries}
    result={"fixture_sha256":sha(fixture),"fixture":json.loads(fixture),"tokenizer_sha256":sha(TOKENIZER.read_bytes()),"runner_sha256":sha(Path(__file__).read_bytes()),"results":results,
            "scope":"Post-hoc external one-pair diagnostic. The exported terminal ruling is NOT supplied as input. No effect on training or predeclared advancement gate."}
    with a.output.open("x") as f:
        json.dump(result,f,indent=2);f.write("\n")
    print({arm:r["both_correct"] for arm,r in results.items()})

if __name__=="__main__":
    main()
