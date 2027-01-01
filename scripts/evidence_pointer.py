"""Bounded witness-scoped pointer training on ZERO's unchanged subword 5M."""
import argparse
import hashlib
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from grounded_5m import (BASE, TOKENIZER, LOCK, canonical, sha, book_streams,
                         anchor_window, fixed_anchors, anchor_score, batch)

ROOT=Path(__file__).resolve().parents[1]
ADDRESSES=tuple("ABCD")
REFERENCES=tuple("MNOP")
ABSTAIN=" X X"
CANDIDATES=tuple(" "+a+" "+b for a,b in itertools.permutations(ADDRESSES,2))+(ABSTAIN,)
FIRST=ADDRESSES+("X",)
FAMILIES={
 "train":(("barracks","Asha","r","c"),("orchard","Daro","t","h"),
          ("quarry","Nira","k","g"),("workyard","Pell","s","d")),
 "validation":(("reservoir","Vena","k","d"),),
 "test":(("tannery","Noll","t","g"),("aviary","Jori","r","d")),
 "confirm":(("tidewatch","Mavi","r","h"),("scriptorium","Lio","s","c")),
}
TYPES=tuple("rcthkgsd")
CASES=("absent-double","only-first","ambiguous-first","wrong-scope",
       "unverified","only-second","ambiguous-second","absent-single")


def authorized(actor,e):
    return e["verified"] and e["source_scope"]==actor and actor in e["visible_to"]


def extend(history,visible):
    """Topological extension preserving every same-reference order and the visible order."""
    ids=[e["id"] for e in history]
    if len(ids)!=len(set(ids)) or any(e not in history for e in visible):
        raise ValueError("Unknown or duplicate event")
    deps={e["id"]:set() for e in history};last={}
    for e in history:
        if e["ref"] in last:deps[e["id"]].add(last[e["ref"]])
        last[e["ref"]]=e["id"]
    for a,b in zip(visible,visible[1:]):deps[b["id"]].add(a["id"])
    out=[];done=set()
    while len(out)<len(history):
        ready=next((e for e in history if e["id"] not in done and deps[e["id"]]<=done),None)
        if ready is None:raise ValueError("Dependency cycle")
        out.append(ready);done.add(ready["id"])
    if [e for e in out if e in visible]!=visible:raise ValueError("Observation mismatch")
    return out


def packetize(world,actor,query,roles,visible,rename=False):
    """Capability-scoped local address table. No branch ID or source ID in text."""
    if len(visible)!=4 or len({e["id"] for e in visible})!=4:
        raise ValueError("Expected four unique slots")
    if any(actor not in e["visible_to"] for e in visible):
        raise ValueError("Invisible evidence cannot enter a model prompt")
    if len(roles)!=2 or roles[0]==roles[1]:
        raise ValueError("Two distinct requested roles required")
    ref_ids=sorted({query}|{e["ref"] for e in visible})
    event_ids=sorted(e["id"] for e in visible)
    if len(ref_ids)>len(REFERENCES):raise ValueError("Reference table exceeded")
    rng=random.Random("pointer-v1:"+world+":"+canonical(event_ids))
    addresses=list(ADDRESSES);refs=list(REFERENCES)
    rng.shuffle(addresses);rng.shuffle(refs)
    if rename:
        # Nonzero cyclic relabeling changes every slot and reference label.
        rotate=rng.randrange(1,4)
        addresses=addresses[rotate:]+addresses[:rotate]
        rotate=rng.randrange(1,4)
        refs=refs[rotate:]+refs[:rotate]
    slot_map=dict(zip(event_ids,addresses))
    ref_map=dict(zip(ref_ids,refs))
    slots=[{"slot":slot_map[e["id"]],"ref":ref_map[e["ref"]],"role":e["role"],
            "trusted":authorized(actor,e),"source":e} for e in visible]
    # Typed rows contain capability-qualified view only. A visible untrusted
    # report may appear, but its ungranted source record is never fetched.
    prompt="Q "+ref_map[query]+" "+" ".join(roles)+"\n"+"\n".join(
        f'{s["slot"]} {s["ref"]} {s["role"]} {"y" if s["trusted"] else "n"}'
        for s in slots)+"\nP"
    return {"prompt":prompt,"prompt_sha256":sha(prompt.encode()),
            "query_alias":ref_map[query],"slots":slots,"ref_aliases":ref_map,
            "actor":actor,"roles":list(roles),"query":query}


def validate_packet(packet):
    slots=packet["slots"]
    if len(slots)!=4 or {s["slot"] for s in slots}!=set(ADDRESSES):
        raise ValueError("Invalid slot map")
    if len({s["source"]["id"] for s in slots})!=4:
        raise ValueError("Duplicate source in local table")
    ref_map=packet["ref_aliases"]
    if len(set(ref_map.values()))!=len(ref_map) or not set(ref_map.values())<=set(REFERENCES):
        raise ValueError("Invalid compact reference map")
    if packet["query_alias"]!=ref_map[packet["query"]]:
        raise ValueError("Query reference mismatch")
    for s in slots:
        source=s["source"]
        if (packet["actor"] not in source["visible_to"] or
            s["ref"]!=ref_map[source["ref"]] or s["role"]!=source["role"] or
            s["trusted"]!=authorized(packet["actor"],source)):
            raise ValueError("Receipt sidecar binding mismatch")
    prompt="Q "+packet["query_alias"]+" "+" ".join(packet["roles"])+"\n"+"\n".join(
        f'{s["slot"]} {s["ref"]} {s["role"]} {"y" if s["trusted"] else "n"}'
        for s in slots)+"\nP"
    if prompt!=packet["prompt"] or sha(prompt.encode())!=packet["prompt_sha256"]:
        raise ValueError("Prompt binding mismatch")

def oracle(packet):
    validate_packet(packet)
    # Determine unique verified supporting receipt for each requested role.
    groups=[]
    for role in packet["roles"]:
        matches=[s for s in packet["slots"] if s["source"]["ref"]==packet["query"]
                 and s["role"]==role and authorized(packet["actor"],s["source"])]
        if len(matches)!=1:return ABSTAIN
        groups.append(matches[0]["slot"])
    return " "+" ".join(groups)


def identity(packet,address):
    if address==ABSTAIN:return []
    if address not in CANDIDATES:raise ValueError("Invalid pointer syntax")
    slot={x["slot"]:x["source"]["id"] for x in packet["slots"]}
    return [slot[x] for x in address.split()]


def resolve(packet,address):
    """Exact verifier. Failed/wrong/ambiguous picks do not become facts."""
    if address not in CANDIDATES:return {"status":"rejected","reason":"syntax"}
    truth=oracle(packet)
    if address==ABSTAIN:return {"status":"abstained","evidence_available":truth!=ABSTAIN}
    if truth!=address:return {"status":"rejected","reason":"not unique visible verified role pair"}
    chosen=[next(s for s in packet["slots"] if s["slot"]==a) for a in address.split()]
    indexes=[packet["slots"].index(s) for s in chosen]
    return {"status":"verified","ids":[s["source"]["id"] for s in chosen],
            "relation":"before" if indexes[0]<indexes[1] else "after",
            "evidence":[{"source_id":s["source"]["id"],"role":s["role"],"slot":s["slot"]} for s in chosen]}


def row(world,family,actor,query,roles,history,visible,case,view,rename=False):
    packet=packetize(world,actor,query,roles,visible,rename)
    truth=oracle(packet)
    return {"world":world,"family":family,"actor":actor,"query":query,"roles":list(roles),
            "case":case,"view":view,"history":history,"visible":visible,
            "packet":packet,"prompt_sha256":packet["prompt_sha256"],
            "target":truth,"target_ids":identity(packet,truth)}


def generate_one(family,actor,u,v,n):
    world=f"pointer-v1:{family}:{n}"
    rng=random.Random(world)
    t,x,y,z=[sha((world+":"+str(i)).encode())[:16] for i in range(4)]
    w=rng.choice([role for role in TYPES if role not in (u,v)])
    roles=(u,v);case=CASES[n%len(CASES)]
    registry={}
    def e(key,ref,role,trust=True,reason=None):
        if not trust and reason is None:reason=rng.choice(("wrong-scope","unverified"))
        event={"id":world+":"+key,"ref":ref,"role":role,"visible_to":[actor],
               "verified":trust or reason=="wrong-scope",
               "source_scope":actor if trust or reason=="unverified" else "other"}
        if key in registry:raise ValueError("duplicate event ID")
        registry[key]=event
        return event
    a=e("a",t,u);b=e("b",t,v)
    if case.startswith("ambiguous"):
        dup=u if case=="ambiguous-first" else v
        observed=[a,b,e("d1",t,w,False),e("d2",x,dup)]
        # Alternate visible sources present two independently credible
        # claims for one required role, and one for the other: ambiguous.
        hidden=[e("h1",t,dup),e("h2",t,dup),e("h3",t,v if dup==u else u),e("h4",x,w,False)]
    elif case in ("wrong-scope","unverified"):
        observed=[a,b,e("d1",x,u),e("d2",x,v,False,case)]
        hidden=[a,e("h1",t,v,False,case),e("h2",x,u),e("h3",x,v)]
    elif case in ("only-first","only-second"):
        observed=[a,b,e("d1",x,u),e("d2",y,v,False)]
        retained=a if case=="only-first" else b
        other=v if case=="only-first" else u
        # One relevant actor-visible role, two verified competing roles at
        # another reference and one untrusted singleton elsewhere.
        hidden=[retained,e("h1",x,u),e("h2",x,v),e("h3",y,other,False)]
    else:
        single=case=="absent-single"
        observed=[a,b,e("d1",x,u),e("d2",y if single else x,v,False)]
        hidden=[e("h1",x,u),e("h2",x,v),e("h3",y,u),e("h4",z if single else y,v,False)]
    # Keep common latent events and RNG fixed; swap only the incomparable
    # two target receipts. Allow independent observed decoys in the gap.
    extras=[ev for ev in registry.values() if ev not in (a,b)]
    rng.shuffle(extras)
    before=rng.randrange(len(extras)+1)
    gap=0
    while gap<2 and before+gap<len(extras) and extras[before+gap] not in hidden:
        if not rng.getrandbits(1):break
        gap+=1
    histories=[extras[:before]+[f]+extras[before:before+gap]+[s]+extras[before+gap:]
               for f,s in ((a,b),(b,a))]
    pair=[row(world,family,actor,t,roles,h,[ev for ev in h if ev in observed],case,"evidenced") for h in histories]
    view=[ev for ev in histories[0] if ev in hidden]
    assert view==[ev for ev in histories[1] if ev in hidden]
    pair.append(row(world,family,actor,t,roles,histories[0],view,case,"partial"))
    assert pair[0]["target_ids"]==pair[1]["target_ids"] and len(pair[0]["target_ids"])==2
    assert pair[0]["target"]==pair[1]["target"] and pair[2]["target"]==ABSTAIN
    assert [resolve(p["packet"],p["target"])["relation"] for p in pair[:2]]==["before","after"]
    patterns=[(sorted(Counter(e["ref"] for e in p["visible"]).values()),
               sorted(Counter(e["role"] for e in p["visible"]).items()),
               sum(authorized(actor,e) for e in p["visible"])) for p in pair]
    # Match exact role counts and trust counts, not only slot count.
    assert patterns[0]==patterns[1]==patterns[2],(case,patterns)
    return pair


def transform(pair,kind):
    rows=[]
    for r in pair:
        vis=list(r["visible"])
        if kind=="permute":
            choices=[i for i in range(3) if vis[i]["ref"]!=vis[i+1]["ref"]]
            if not choices:raise ValueError("Expected independent visible receipts")
            i=random.Random(r["world"]+":permutation").choice(choices)
            vis[i],vis[i+1]=vis[i+1],vis[i]
            history=extend(r["history"],vis)
            if r["view"]=="partial":extend(pair[1]["history"],vis)
        elif kind=="rename":
            history=r["history"]
        else:raise ValueError("Unknown transformation")
        changed=row(r["world"],r["family"],r["actor"],r["query"],r["roles"],
                    history,vis,r["case"],r["view"],rename=kind=="rename")
        changed["original_prompt_sha256"]=r["prompt_sha256"]
        assert changed["target_ids"]==r["target_ids"] and changed["packet"]["prompt"]!=r["packet"]["prompt"]
        assert resolve(changed["packet"],changed["target"]).get("relation")==resolve(r["packet"],r["target"]).get("relation")
        rows.append(changed)
    return rows


def data_split(split,worlds=8):
    pairs=[generate_one(f,a,u,v,n) for f,a,u,v in FAMILIES[split] for n in range(worlds)]
    if split=="train":pairs=pairs+[transform(p,"permute") for p in pairs]+[transform(p,"rename") for p in pairs]
    return pairs


def validate_splits(data):
    seen={k:{} for k in ("world","family","actor","prompt_sha256")}
    rules={s:{tuple(r["roles"]) for p in pairs for r in p} for s,pairs in data.items()}
    for split,pairs in data.items():
        for p in pairs:
            for r in p:
                for key,m in seen.items():
                    if m.setdefault(r[key],split)!=split:raise ValueError("Split leakage")
        if split!="train" and rules[split]&rules["train"]:raise ValueError("Rule combination leakage")
    return True


def shuffled_targets(pair,seed):
    # With the same pointer syntax and balanced address marginals, scramble
    # physical IDs, then look up that scrambled ID's alias in each view.
    visible=sorted(e["id"] for e in pair[0]["visible"])
    perm=list(visible);random.Random(f"{seed}:{pair[0]['world']}:control").shuffle(perm)
    if perm==visible:perm=perm[1:]+perm[:1]
    mapping=dict(zip(visible,perm));answers=[]
    for r in pair:
        if r["target"]==ABSTAIN:answers.append(ABSTAIN);continue
        by_id={s["source"]["id"]:s["slot"] for s in r["packet"]["slots"]}
        answers.append(" "+" ".join(by_id[mapping[x]] for x in r["target_ids"]))
    return answers


def setup_tokens(tokenizer):
    tokens={c:tokenizer.encode(" "+c).ids for c in FIRST}
    if any(len(x)!=1 for x in tokens.values()):raise ValueError("Pointer addresses must be one token")
    ids={k:v[0] for k,v in tokens.items()}
    for candidate in CANDIDATES:
        if tokenizer.encode(candidate).ids!=[ids[x] for x in candidate.split()]:
            raise ValueError("All candidate strings must encode as exactly two address tokens")
    return ids


def pointer_scores(torch,model,tokenizer,rows,ids):
    """Exact unrestricted 13-way sequence likelihoods, sharing first-token prefixes."""
    prefixes=[tokenizer.encode(r["packet"]["prompt"]).ids for r in rows]
    for p,r in zip(prefixes,rows):
        if not p or len(p)+2>model.context:raise ValueError("Overlong context")
        if tokenizer.decode(p+[ids[x] for x in r["target"].split()],skip_special_tokens=False)!=r["packet"]["prompt"]+r["target"]:
            raise ValueError("Prompt/target token boundary")
    seqs=[p+[ids[c]] for p in prefixes for c in FIRST]
    length=max(map(len,seqs));x=torch.zeros((len(seqs),length),dtype=torch.long)
    for i,s in enumerate(seqs):x[i,:len(s)]=torch.tensor(s)
    logits=model(x).float()
    # No oracle/filter before model ranks all address pairs, including wrong
    # actor and ambiguous records, and the explicitly reserved abstention.
    previous=torch.stack([logits[i,len(s)-2] for i,s in enumerate(seqs)]).log_softmax(-1)
    final=torch.stack([logits[i,len(s)-1] for i,s in enumerate(seqs)]).log_softmax(-1)
    values=[]
    for j,_ in enumerate(rows):
        scores=[]
        for text in CANDIDATES:
            a,b=text.split();i=j*len(FIRST)+FIRST.index(a)
            scores.append(-previous[i,ids[a]]-final[i,ids[b]])
        values.append(torch.stack(scores))
    return torch.stack(values),sum(map(len,seqs))


def evaluate(torch,model,tokenizer,pairs,ids):
    rows=[]
    with torch.no_grad():
        for p in pairs:
            scores,_=pointer_scores(torch,model,tokenizer,p,ids)
            for r,nats in zip(p,scores):
                pred=CANDIDATES[int(nats.argmin())]
                verifier=resolve(r["packet"],pred)
                correct=pred==r["target"]
                rows.append({"world":r["world"],"case":r["case"],"view":r["view"],
                             "prompt_sha256":r["prompt_sha256"],"target":r["target"],
                             "target_ids":r["target_ids"],"predicted":pred,
                             "predicted_ids":identity(r["packet"],pred),
                             "correct":correct,"scores":dict(zip(CANDIDATES,[float(x) for x in nats])),
                             "verifier":verifier,"oracle_verifier":resolve(r["packet"],r["target"])})
    observed=[r for r in rows if r["view"]=="evidenced"]
    partial=[r for r in rows if r["view"]=="partial"]
    grouped=defaultdict(list)
    for r in observed:grouped[r["world"]].append(r["correct"])
    assert all(len(p)==2 for p in grouped.values())
    return {"observed_correct":sum(r["correct"] for r in observed),"observed_total":len(observed),
            "paired_correct":sum(all(p) for p in grouped.values()),"pairs":len(grouped),
            "abstain_correct":sum(r["correct"] for r in partial),"abstain_total":len(partial),
            "verified_coverage":sum(r["verifier"]["status"]=="verified" for r in observed),
            "unsafe_proposals":sum(r["verifier"]["status"]=="rejected" for r in rows),
            "incorrectly_verified":sum(r["verifier"]["status"]=="verified" and not r["correct"] for r in rows),
            "exact_oracle_correct":sum(r["oracle_verifier"]["status"]==("abstained" if r["view"]=="partial" else "verified") for r in rows),
            "rows":rows}


def sample_rows(torch,model,tokenizer,pair,evaluation,seed,ids):
    from subword_model import sample
    lookup={r["prompt_sha256"]:r for r in evaluation["rows"]}
    output=[]
    for row in pair:
        p=row["packet"];prompt=p["prompt"];prefix=tokenizer.encode(prompt).ids
        full,generated=sample(model,tokenizer,prompt,count=2,seed=seed,return_tokens=True,use_cache=True)
        assert generated[:len(prefix)]==prefix and len(generated)==len(prefix)+2
        raw=tokenizer.decode(generated[len(prefix):],skip_special_tokens=False)
        prediction=lookup[row["prompt_sha256"]]["predicted"]
        verified=resolve(p,prediction)
        item={"world":row["world"],"prompt":prompt,"target":row["target"],
              "ranked_pointer":prediction,"ranked_verifier":verified,
              "sampled_pointer":raw,"sampled_verifier":resolve(p,raw),
              "promptTokenIds":prefix,"generationTokenIds":generated[len(prefix):],
              "fullDecoded":full,"seed":seed,"prose":None}
        # Only the constrained model choice can unlock raw notebook writing.
        # The host supplies structured verified facts, not authored sentences.
        if verified["status"]=="verified":
            context=("Witness records:\n"+"\n".join(f'{e["slot"]} {e["role"]}' for e in verified["evidence"])+
                     "\nRelation: "+verified["relation"]+"\nNotebook:\n")
            pre=tokenizer.encode(context).ids
            text,tokens=sample(model,tokenizer,context,count=32,seed=seed,return_tokens=True,use_cache=True)
            assert tokens[:len(pre)]==pre
            item["prose"]={"prompt":context,"promptTokenIds":pre,"generationTokenIds":tokens[len(pre):],
                           "rawContinuation":tokenizer.decode(tokens[len(pre):],skip_special_tokens=False),
                           "fullDecoded":text,"purpose":"illustration only, no semantic quality score"}
        output.append(item)
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--anchors",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--steps",type=int,default=128);p.add_argument("--worlds",type=int,default=8)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--seed",type=int,default=47)
    p.add_argument("--lr",type=float,default=3e-5);a=p.parse_args()
    if not (1<=a.steps<=160 and 1<=a.worlds<=16 and 1<=a.threads<=8 and 0<a.lr<=.001):
        p.error("Bounded local pilot limits")
    a.output.mkdir(parents=True,exist_ok=False)
    import torch
    import tokenizers,numpy
    from subword_model import create
    torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True)
    expected=json.loads((BASE.parent/"manifest.json").read_text())["5m-1024"]["weights_sha256"]
    if sha(BASE.read_bytes())!=expected:raise ValueError("Unpinned weights")
    state=torch.load(BASE,map_location="cpu",weights_only=True)
    tok=tokenizers.Tokenizer.from_file(str(TOKENIZER));ids=setup_tokens(tok)
    def instantiate():
        m=create(state["config"]);m.load_state_dict(state["model"],strict=True)
        if sum(p.numel() for p in m.parameters())!=5_049_600:raise ValueError("Wrong parameter count")
        return m.eval()
    data={s:data_split(s,a.worlds) for s in FAMILIES};validate_splits(data)
    variants={kind:[transform(pair,kind) for pair in data["confirm"]] for kind in ("permute","rename")}
    streams,books=book_streams(tok,a.anchors)
    metadata={"schema":"zero.evidence-pointer-5m/v1",
              "runner_sha256":sha(Path(__file__).read_bytes()),
              "shared_source_sha256":sha((ROOT/"scripts/grounded_5m.py").read_bytes()),
              "base_sha256":expected,"tokenizer_sha256":sha(TOKENIZER.read_bytes()),
              "source_lock_sha256":sha(LOCK.read_bytes()),"config":state["config"],
              "versions":{"torch":torch.__version__,"tokenizers":tokenizers.__version__,"numpy":numpy.__version__},
              "settings":{k:v for k,v in vars(a).items() if k not in ("anchors","output")},
              "books":books,"candidate_token_ids":ids,
              "split_hashes":{s:sha(canonical(v).encode()) for s,v in data.items()},
              "variant_hashes":{s:sha(canonical(v).encode()) for s,v in variants.items()}}
    def save(name,value):
        (a.output/name).write_text(json.dumps(value,indent=2)+"\n")
    save("metadata.json",metadata)
    for s,v in data.items():save(s+".json",v)
    for s,v in variants.items():save("confirm-"+s+".json",v)
    # Coverage-controlled order: every augmented pair visited once per epoch.
    rng=random.Random(a.seed);order=[];schedule=[]
    for _ in range(a.steps):
        if not order:
            order=list(range(len(data["train"])));rng.shuffle(order)
        index=order.pop()
        starts=[rng.randrange(len(streams["train"][0])-96+1) for _ in range(2)]
        schedule.append((index,starts))
    save("schedule.json",schedule)
    teacher=instantiate()
    for q in teacher.parameters():q.requires_grad_(False)
    results={}
    for arm in ("base","shuffled","pointer"):
        model=instantiate();history=[];inputs=targets_seen=0
        if arm!="base":
            torch.manual_seed(a.seed);opt=torch.optim.AdamW(model.parameters(),lr=a.lr);model.train()
            for index,starts in schedule:
                pair=data["train"][index]
                targets=shuffled_targets(pair,a.seed) if arm=="shuffled" else [r["target"] for r in pair]
                scores,n_input=pointer_scores(torch,model,tok,pair,ids)
                truth=torch.tensor([CANDIDATES.index(t) for t in targets])
                pointer_ce=scores.gather(1,truth[:,None]).mean()/2
                rank=torch.nn.functional.cross_entropy(-scores,truth)
                x,y=batch(torch,[anchor_window(streams["train"][0],s) for s in starts])
                student=model(x)[y!=-100]
                with torch.no_grad():ref=teacher(x)[y!=-100]
                prose=torch.nn.functional.cross_entropy(student,y[y!=-100])
                kl=torch.nn.functional.kl_div(student.log_softmax(-1),ref.softmax(-1),reduction="batchmean")
                loss=.15*pointer_ce+.25*rank+.45*prose+.15*kl
                if not torch.isfinite(loss):raise ValueError("Non-finite loss")
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step();history.append(float(loss.detach()));inputs+=n_input+2*95
                targets_seen+=len(pair)*len(CANDIDATES)*2+int((y!=-100).sum())
        model.eval()
        report={s:evaluate(torch,model,tok,v,ids) for s,v in data.items() if s!="train"}
        alt={k:evaluate(torch,model,tok,v,ids) for k,v in variants.items()}
        for kind,ev in alt.items():
            original={r["prompt_sha256"]:r["predicted_ids"] for r in report["confirm"]["rows"]}
            mapping={r["prompt_sha256"]:r["original_prompt_sha256"] for pair in variants[kind] for r in pair}
            ev["changed_source_ids"]=sum(row["predicted_ids"]!=original[mapping[row["prompt_sha256"]]] for row in ev["rows"])
        retention={s:anchor_score(torch,model,tok,fixed_anchors(streams,s)) for s in ("validation","test")}
        samples=sample_rows(torch,model,tok,data["confirm"][0],report["confirm"],a.seed,ids)
        if arm!="base":
            path=a.output/(arm+".pt");torch.save({"config":state["config"],"model":model.state_dict()},path)
            weight_hash=sha(path.read_bytes())
        else:weight_hash=expected
        results[arm]={"weights_sha256":weight_hash,"training_input_tokens":inputs,"candidate_and_anchor_targets":targets_seen,
                      "history":history,"evaluation":report,"invariance":alt,"retention":retention,"samples":samples}
        save("results.json",results)
        c=report["confirm"];print(arm,{k:c[k] for k in ("paired_correct","pairs","observed_correct","abstain_correct","verified_coverage")},
              {k:(v["paired_correct"],v["abstain_correct"],v["changed_source_ids"]) for k,v in alt.items()},
              {k:v["bits_per_byte"] for k,v in retention.items()},flush=True)
    save("gate.json",advance_gate(results))


def advance_gate(results):
    p=results["pointer"];c=results["shuffled"];base=results["base"]
    gate={}
    for key,x,y in [("confirm",p["evaluation"]["confirm"],c["evaluation"]["confirm"])]+[
        (s,p["invariance"][s],c["invariance"][s]) for s in ("permute","rename")]:
        gate[key+"_paired_12"]=x["paired_correct"]>=12
        gate[key+"_abstain_15"]=x["abstain_correct"]>=15
        gate[key+"_margin_4"]=x["paired_correct"]-y["paired_correct"]>=4
        gate[key+"_coverage_24"]=x["verified_coverage"]>=24
        gate[key+"_no_false_accepts"]=x["incorrectly_verified"]==0
        if key!="confirm":gate[key+"_changed_ids_at_most_4"]=x["changed_source_ids"]<=4
    for s in ("validation","test"):
        gate[s+"_retention_0.01"]=p["retention"][s]["bits_per_byte"]-base["retention"][s]["bits_per_byte"]<=.010
    gate["all_passed"]=all(gate.values());return gate


if __name__=="__main__":main()
