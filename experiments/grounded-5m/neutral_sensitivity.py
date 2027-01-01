"""Independent post-run sensitivity: neutralize receipt-reference prefixes; optionally interleave independent decoys."""
import argparse, copy, hashlib, json, random, sys
from pathlib import Path

P=argparse.ArgumentParser();P.add_argument("--repo",type=Path,required=True);P.add_argument("--pilot",type=Path,required=True);P.add_argument("--output",type=Path,required=True);args=P.parse_args()
sys.path.insert(0,str(args.repo/"scripts"))
import torch
from tokenizers import Tokenizer
from subword_model import create
from grounded_5m import record,diagnostic_score,LABELS,canonical
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
meta=json.loads((args.pilot/"metadata.json").read_text());results=json.loads((args.pilot/"results.json").read_text())
assert set(results)=={"base","shuffled","grounded"}, "pilot incomplete"
assert sha(args.repo/"scripts/grounded_5m.py")==meta["runner_sha256"], "runner differs from frozen pilot"
original=json.loads((args.pilot/"confirm-pairs.json").read_text())
assert hashlib.sha256(canonical(original).encode()).hexdigest()==meta["split_hashes"]["confirm"]
state_path=args.repo/"models/subword/5m-1024.pt"
token_path=args.repo/"experiments/subword-scaling/tokenizer.json"
assert sha(state_path)==meta["model_sha256"] and sha(token_path)==meta["tokenizer_sha256"]
tokenizer=Tokenizer.from_file(str(token_path))
variants={}
def rename(pair,interleave=False):
    source_refs=sorted({e["ref"] for row in pair for e in row["history"]}|{row["document"] for row in pair})
    mapping={r:"entry-"+hashlib.sha256(("sensitivity-v1:"+pair[0]["world"]+":"+r).encode()).hexdigest()[:8] for r in source_refs}
    assert len(set(mapping.values()))==len(mapping)
    def mapped(events):
        return [{**e,"ref":mapping[e["ref"]]} for e in events]
    rows=[]
    for row in pair:
        r=mapping[row["document"]]
        history=mapped(row["history"])
        visible=mapped(row["visible"])
        if interleave:
            relevant=[e for e in visible if e["ref"]==r]
            decoys=[e for e in visible if e["ref"]!=r]
            # A topological merge preserving each subsequence's relative order;
            # same world salt means before/after with two related events use the same interleaving.
            rng=random.Random("sensitivity-v1-decoy:"+row["world"])
            visible=[]
            while relevant or decoys:
                if not decoys or (relevant and rng.randrange(2)==0):visible.append(relevant.pop(0))
                else:visible.append(decoys.pop(0))
        # Extend the new visible order to a legal full order preserving all
        # same-document dependencies, including unobserved ones. A change in
        # decoy position cannot change the latent outcome for the target.
        if interleave:
            original_history=history
            deps={e["id"]:set() for e in history}
            previous={}
            for e in history:
                if e["ref"] in previous:deps[e["id"]].add(previous[e["ref"]])
                previous[e["ref"]]=e["id"]
            for a,b in zip(visible,visible[1:]):deps[b["id"]].add(a["id"])
            history=[];done=set()
            while len(history)<len(original_history):
                candidates=[e for e in original_history if e["id"] not in done and deps[e["id"]]<=done]
                assert candidates,"interleaving violates causality"
                history.append(candidates[0]);done.add(candidates[0]["id"])
            assert [e["kind"] for e in history if e["ref"]==r]==[e["kind"] for e in original_history if e["ref"]==r]
            assert [e["id"] for e in history if e["id"] in {v["id"] for v in visible}]==[v["id"] for v in visible]
        altered=record(row["world"],row["family"],row["author"],r,history,visible)
        altered["original_prompt_sha256"]=row["prompt_sha256"]
        altered["original_history"]=row["history"]
        assert len(altered["visible"])==3 and altered["target"]==row["target"]
        assert all(x["ref"].startswith("entry-") for x in altered["visible"])
        rows.append(altered)
    return rows
variants["neutral"]=[rename(pair) for pair in original]
variants["neutral_interleaved"]=[rename(pair,True) for pair in original]
out={"interpretation":"Exploratory post-run sensitivity; no retraining, no protocol gate revision; same frozen confirm pairs, neutral ID renaming plus optional legal interleaving of visible independent decoys. Not an independent replication.","source_sha256":sha(Path(__file__)),"source_receipt_sha256":sha(args.pilot/"confirm-pairs.json"),"parent_results_sha256":sha(args.pilot/"results.json"),"checkpoint_hashes":{},"variants":variants,"scores":{}}
for arm in ("base","shuffled","grounded"):
    path=state_path if arm=="base" else args.pilot/(arm+".pt")
    assert sha(path)==results[arm]["weights_sha256"]
    state=torch.load(path,map_location="cpu",weights_only=True)
    model=create(state["config"]);model.load_state_dict(state["model"],strict=True);model.eval()
    out["checkpoint_hashes"][arm]=sha(path)
    out["scores"][arm]={name:diagnostic_score(torch,model,tokenizer,pairs,state["config"]["context"]) for name,pairs in variants.items()}
    print(arm,{name:{k:v[k] for k in ("both_correct","pairs","observed_correct","observed_total","hidden_correct","hidden_total")} for name,v in out["scores"][arm].items()},flush=True)
assert not args.output.exists()
args.output.write_text(json.dumps(out,indent=2)+"\n")
print("raw record",sha(args.output),args.output)

