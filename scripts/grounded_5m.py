"""Frozen 5M witness-order diagnostic: paired continuation training, not prose supervision."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "models/subword/5m-1024.pt"
TOKENIZER = ROOT / "experiments/subword-scaling/tokenizer.json"
LOCK = ROOT / "corpus/gutenberg/sources.lock.json"
# World families and observers never cross splits. Names are deliberately disjoint.
FAMILIES = {
    "train": (("archive", "Iona", "ballad"), ("council", "Tavin", "petition"),
              ("market", "Orla", "charter"), ("school", "Sela", "notebook")),
    "validation": (("temple", "Nessa", "testament"),),
    "test": (("harbor", "Edda", "manifest"), ("mill", "Fenn", "ledger")),
    # Never used in training or in the first 32-step pilot.
    "confirm": (("watchtower", "Roan", "dispatch"), ("bakery", "Una", "tally")),
}
LABELS = (" public", " sealed", " unknown")
BOOKS = {"train": (98,), "validation": (77,), "test": (163,)}


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def generate_pairs(split, worlds=4, matched_hidden=False):
    """Generate receipts before deriving targets, keeping schedule labels out of prompts."""
    if split not in FAMILIES or worlds < 1:
        raise ValueError("invalid split or world count")
    pairs = []
    for family, observer, document in FAMILIES[split]:
        for number in range(worlds):
            world = f"{family}:{number}"
            rng = random.Random(int(sha(world.encode())[:16], 16))
            ref = f"{document}-{rng.randrange(10000, 99999)}"
            other = f"notice-{rng.randrange(10000, 99999)}"
            a = {"id": world + ":receipt", "kind": "receive", "ref": ref}
            b = {"id": world + ":closure", "kind": "close", "ref": ref}
            d = {"id": world + ":other", "kind": rng.choice(("receive", "close")), "ref": other}
            # Same logical instant: the two next deliveries are incomparable.
            # Insert the identical irrelevant event at the same position in both histories.
            insert = rng.randrange(3)
            rows = []
            extras = []
            if matched_hidden:
                # Two authentic decoy receipts follow the disputed tie. Both
                # possible source histories include them, but recipients may
                # see different subsets. All views now have three receipt lines.
                other2 = f"request-{rng.randrange(10000, 99999)}"
                extras = [{"id": world + ":other2", "kind": "receive", "ref": other2},
                          {"id": world + ":other3", "kind": "close", "ref": other2}]
                if rng.getrandbits(1):
                    extras.reverse()
            for order in ((a, b), (b, a)):
                events = list(order)
                events.insert(insert, d)
                rows.append(record(world, family, observer, ref, events+extras, events))
            # Both schedules induce the same partial observation when neither
            # conflicting order can be reconstructed. In the matched control we
            # vary zero/one relevant receipts, with irrelevant receipts filling
            # the remaining slots instead of leaking the answer by line count.
            if matched_hidden:
                retained = rng.choice((None,a,b))
                hidden = [retained if retained is not None else d] + extras
            else:
                hidden = [d]
            rows.append(record(world, family, observer, ref, rows[0]["history"] if matched_hidden else [a,b,d], hidden))
            if sorted(r["target"] for r in rows[:2]) != sorted(LABELS[:2]):
                raise ValueError("Pair must flip the underlying outcome")
            pairs.append(rows)
    return pairs


def observe(events, ref):
    """Outcome derivation depends on received facts; no access to hidden schedule."""
    relevant = [e["kind"] for e in events if e["ref"] == ref]
    if relevant == ["receive", "close"]:
        return LABELS[0]
    if relevant == ["close", "receive"]:
        return LABELS[1]
    return LABELS[2]


def record(world, family, observer, ref, history, visible):
    prompt = ("Observer: " + observer + "\nInstitution: " + family + "\nDocument: " + ref +
              "\nRule: receive before close means public; close before receive means sealed. "
              "If the order is not witnessed, unknown.\nReceipts in arrival order:\n" +
              "\n".join(f'{e["kind"]} {e["ref"]}' for e in visible) + "\nDecision:")
    # Derive from visibility only, not the simulator's latent state.
    target = observe(visible, ref)
    return {"world": world, "family": family, "author": observer, "document": ref,
            "visible": visible, "history": history, "prompt": prompt, "target": target,
            "prompt_sha256": sha(prompt.encode())}


def check_splits(data):
    for key in ("world", "family", "author", "prompt_sha256"):
        memberships = {}
        for split, pairs in data.items():
            for pair in pairs:
                for row in pair:
                    if memberships.setdefault(row[key], split) != split:
                        raise ValueError(f"{key} leakage between splits")


def shuffled_targets(pair, seed):
    """A matched control, same prompts/lengths; randomly swap paired outcomes."""
    if random.Random(f"{seed}:{pair[0]['world']}").getrandbits(1):
        return [pair[1]["target"], pair[0]["target"], pair[2]["target"]]
    return [r["target"] for r in pair]


def encode(tokenizer, prompt, target, context):
    # Encode the prefix and target separately on purpose to define an exact
    # continuation boundary; no retokenizing sampled output to infer its IDs.
    p, t = tokenizer.encode(prompt).ids, tokenizer.encode(target).ids
    if not p or not t or len(p) + len(t) > context:
        raise ValueError("empty or overlong record, refusing to truncate")
    if tokenizer.decode(p + t, skip_special_tokens=False) != prompt + target:
        raise ValueError("continuation boundary failed to round trip")
    return p + t, len(p)


def batch(torch, records):
    longest = max(len(ids) - 1 for ids, _ in records)
    x = torch.zeros((len(records), longest), dtype=torch.long)
    y = torch.full_like(x, -100)
    for i, (ids, prompt_len) in enumerate(records):
        x[i, :len(ids)-1] = torch.tensor(ids[:-1])
        y[i, prompt_len-1:len(ids)-1] = torch.tensor(ids[prompt_len:])
    return x, y


def loss_records(torch, model, records):
    x, y = batch(torch, records)
    logits = model(x)
    losses = torch.nn.functional.cross_entropy(logits.transpose(1, 2), y,
                                               ignore_index=-100, reduction="none")
    return losses.sum(1), (y != -100).sum(1)


def book_streams(tokenizer, directory):
    # Exact pinned raw editions, checked before cleaning; no downloads inside a training run.
    from build_gutenberg_corpus import clean_book, split_for
    lock = {b["id"]: b for b in json.loads(LOCK.read_text())["books"]}
    streams, meta = {}, {}
    for split, ids in BOOKS.items():
        streams[split] = []
        for book_id in ids:
            b = lock[book_id]
            raw = (directory / f"{book_id}.txt").read_bytes()
            if b["split"] != split or split_for(b["work_group"]) != split:
                raise ValueError("Anchor book violates frozen author split")
            if sha(raw) != b["raw_sha256"]:
                raise ValueError(f"Anchor book {book_id} differs from frozen raw edition")
            clean = clean_book(raw)
            if sha(clean.encode()) != b["clean_sha256"]:
                raise ValueError(f"Anchor book {book_id} differs after cleaning")
            tokens = []
            for line in clean.splitlines(keepends=True):
                tokens.extend(tokenizer.encode(line).ids)
            if tokenizer.decode(tokens, skip_special_tokens=False) != clean:
                raise ValueError("Anchor book roundtrip failed")
            streams[split].append(tokens)
            meta[str(book_id)] = {"split": split, "author": b["author"], "title": b["title"],
                                  "url": b["url"], "raw_sha256": b["raw_sha256"],
                                  "clean_sha256": b["clean_sha256"], "tokens": len(tokens)}
    return streams, meta


def anchor_window(tokens, start, length=96, target=64):
    return tokens[start:start+length], length-target


def fixed_anchors(streams, split, windows=8):
    result = []
    for tokens in streams[split]:
        for i in range(windows):
            start = (len(tokens) - 96) * (i+1) // (windows+1)
            result.append(anchor_window(tokens, start))
    return result


def anchor_score(torch, model, tokenizer, records):
    with torch.no_grad():
        losses, counts = loss_records(torch, model, records)
    nats = float(losses.sum())
    byte_count = sum(len(tokenizer.decode(ids[boundary:], skip_special_tokens=False).encode())
                     for ids, boundary in records)
    rows = [{"nats": float(loss), "target_tokens": int(count),
             "bytes": len(tokenizer.decode(ids[boundary:], skip_special_tokens=False).encode()),
             "window_sha256": sha(canonical(ids).encode())}
            for loss,count,(ids,boundary) in zip(losses,counts,records)]
    return {"nats": nats, "target_tokens": int(counts.sum()), "bytes": byte_count,
            "bits_per_byte": nats / (math.log(2)*byte_count), "rows": rows}


def diagnostic_score(torch, model, tokenizer, pairs, model_context):
    details = []
    with torch.no_grad():
        for pair in pairs:
            for row in pair:
                encodings = [encode(tokenizer, row["prompt"], label, model_context) for label in LABELS]
                losses, counts = loss_records(torch, model, encodings)
                values = [float(x) for x in losses]
                pick = LABELS[min(range(len(LABELS)), key=lambda i: values[i])]
                truth = LABELS.index(row["target"])
                details.append({"world": row["world"], "family": row["family"], "target": row["target"],
                                "prompt_sha256": row["prompt_sha256"], "predicted": pick,
                                "candidate_nats": dict(zip(LABELS, values)),
                                "target_tokens": int(counts[truth]),
                                "correct_nats": values[truth],
                                "margin_nats": min(v for i,v in enumerate(values) if i != truth)-values[truth]})
    observed = [x for x in details if x["target"] != LABELS[2]]
    hidden = [x for x in details if x["target"] == LABELS[2]]
    grouped = {x["world"]: [] for x in observed}
    for row in observed:
        grouped[row["world"]].append(row)
    return {"observed_correct": sum(r["target"] == r["predicted"] for r in observed),
            "observed_total": len(observed),
            "hidden_correct": sum(r["target"] == r["predicted"] for r in hidden),
            "hidden_total": len(hidden), "both_correct": sum(all(x["target"] == x["predicted"] for x in v) for v in grouped.values()),
            "pairs": len(grouped),
            "target_nats_per_token": sum(x["correct_nats"] for x in details)/sum(x["target_tokens"] for x in details),
            "rows": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchors", type=Path, required=True, help="Pinned raw Gutenberg editions (98,77,163.txt)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--sample-tokens", type=int, default=32)
    parser.add_argument("--objective", choices=("plain","contrastive"), default="plain")
    args = parser.parse_args()
    if not 1 <= args.steps <= 512 or not 1 <= args.threads <= 8 or not 1 <= args.worlds <= 64 or not 1 <= args.sample_tokens <= 128 or not 0 < args.lr <= .001:
        parser.error("bounded local pilot limits exceeded")
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    import tokenizers
    import numpy
    from subword_model import create, sample
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    checkpoint = torch.load(BASE, map_location="cpu", weights_only=True)
    manifest = json.loads((BASE.parent / "manifest.json").read_text())
    if sha(BASE.read_bytes()) != manifest["5m-1024"]["weights_sha256"]:
        raise ValueError("Base checkpoint differs from released weights")
    tokenizer = tokenizers.Tokenizer.from_file(str(TOKENIZER))
    context = checkpoint["config"]["context"]
    if tokenizer.get_vocab_size() != checkpoint["config"]["vocab"]:
        raise ValueError("Model/tokenizer vocabulary mismatch")
    def instantiate():
        model = create(checkpoint["config"])
        model.load_state_dict(checkpoint["model"], strict=True)
        if sum(p.numel() for p in model.parameters()) != 5_049_600:
            raise ValueError("Parameter count differs")
        model.eval()
        return model
    datasets = {s: generate_pairs(s,args.worlds,matched_hidden=args.objective=="contrastive") for s in FAMILIES
                if args.objective == "contrastive" or s != "confirm"}
    check_splits(datasets)
    streams, books = book_streams(tokenizer, args.anchors)
    metadata = {"schema": "zero.grounded-5m-pilot/v1",
                "model_sha256": sha(BASE.read_bytes()), "tokenizer_sha256": sha(TOKENIZER.read_bytes()),
                "runner_sha256": sha(Path(__file__).read_bytes()), "source_lock_sha256": sha(LOCK.read_bytes()),
                "versions": {"torch": torch.__version__, "tokenizers": tokenizers.__version__, "numpy": numpy.__version__},
                "settings": {k: v for k,v in vars(args).items() if k not in ("anchors","output")},
                "books": books, "config": checkpoint["config"],
                "split_hashes": {s: sha(canonical(pairs).encode()) for s,pairs in datasets.items()}}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    for s, data in datasets.items():
        (args.output / (s+"-pairs.json")).write_text(json.dumps(data, indent=2)+"\n")
    train_rng = random.Random(args.seed)
    # Schedule is frozen independently of model/arm. Each update has paired
    # supervised tags (two opposite labels, one unknown) and two prose windows.
    schedule = []
    for step in range(args.steps):
        index = train_rng.randrange(len(datasets["train"]))
        anchors = []
        for _ in range(2):
            tokens = streams["train"][0]
            anchors.append(train_rng.randrange(len(tokens)-96+1))
        schedule.append((index, anchors))
    (args.output / "schedule.json").write_text(json.dumps(schedule)+"\n")
    results = {}
    teacher = instantiate() if args.objective=="contrastive" else None
    if teacher is not None:
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
    for arm in ("base", "shuffled", "grounded"):
        model = instantiate()
        train_tokens = train_inputs = 0
        history = []
        if arm != "base":
            torch.manual_seed(args.seed)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
            model.train()
            for step,(index, starts) in enumerate(schedule,1):
                pair = datasets["train"][index]
                targets = shuffled_targets(pair,args.seed) if arm=="shuffled" else [r["target"] for r in pair]
                anchors = [anchor_window(streams["train"][0], start) for start in starts]
                if args.objective == "contrastive":
                    # All candidate sequences are scored on every visible view.
                    # A paired control still sees the exact same candidates and
                    # examples; only the two observed truth indices are shuffled.
                    tasks = [encode(tokenizer,r["prompt"],candidate,context)
                             for r in pair for candidate in LABELS]
                    losses,counts = loss_records(torch,model,tasks)
                    scores = losses.reshape(3,3)
                    token_counts = counts.reshape(3,3)
                    truth = torch.tensor([LABELS.index(t) for t in targets], dtype=torch.long)
                    selected = scores.gather(1,truth[:,None]).sum()
                    tag_loss = selected / token_counts.gather(1,truth[:,None]).sum()
                    rank_loss = torch.nn.functional.cross_entropy(-scores,truth)
                    # Replay original prose while constraining prediction drift
                    # on its target tokens against the frozen parent checkpoint.
                    x,y = batch(torch,anchors)
                    student = model(x)[y!=-100]
                    with torch.no_grad():
                        reference = teacher(x)[y!=-100]
                    prose_loss = torch.nn.functional.cross_entropy(student,y[y!=-100])
                    kl = torch.nn.functional.kl_div(student.log_softmax(-1),
                                                    reference.softmax(-1),
                                                    reduction="batchmean")
                    loss = .10*tag_loss + .20*rank_loss + .50*prose_loss + .20*kl
                    counts = torch.cat((counts, (y!=-100).sum(1)))
                else:
                    tasks = [encode(tokenizer,r["prompt"],target,context) for r,target in zip(pair,targets)]
                    losses,counts = loss_records(torch,model,tasks+anchors)
                    # Equal aggregate task/prose weighting keeps short tags
                    # visible despite 128 prose target tokens per update.
                    loss = .5*losses[:3].sum()/counts[:3].sum() + .5*losses[3:].sum()/counts[3:].sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
                train_tokens += int(counts.sum())
                train_inputs += sum(len(ids)-1 for ids,_ in tasks+anchors)
                history.append(float(loss.detach()))
        model.eval()
        evaluation = {s: {"tasks":diagnostic_score(torch,model,tokenizer,datasets[s],context)}
                      for s in datasets if s!="train"}
        for s in ("validation","test"):
            evaluation[s]["literary"]=anchor_score(torch,model,tokenizer,fixed_anchors(streams,s))
        # These are diagnostic continuations, not fluent narrative claims. Save
        # all six samples without stopping, filtering, selection or rewriting.
        samples=[]
        sample_split="confirm" if args.objective=="contrastive" else "test"
        sample_views=[(row,row["prompt"],"diagnostic") for row in datasets[sample_split][0]]
        if args.objective=="contrastive":
            for row in datasets[sample_split][0][:2]:
                notebook = ("Notebook of " + row["author"] + "\n"
                            "Received records:\n" +
                            "\n".join(f'{e["kind"]} {e["ref"]}' for e in row["visible"]) +
                            "\nThe manuscript:\n")
                sample_views.append((row,notebook,"free_form_observation_not_a_scored_target"))
        for row,prompt,purpose in sample_views:
            prefix=tokenizer.encode(prompt).ids
            if len(prefix)+args.sample_tokens>context:
                raise ValueError("Sample exceeds frozen context")
            text,ids=sample(model,tokenizer,prompt,args.sample_tokens,args.seed,return_tokens=True,use_cache=True)
            if ids[:len(prefix)]!=prefix or len(ids)!=len(prefix)+args.sample_tokens:
                raise ValueError("Sampler violated token prefix/count")
            samples.append({"world":row["world"],"prompt":prompt,"target":row["target"] if purpose=="diagnostic" else None,"purpose":purpose,
                            "promptTokenIds":prefix,"generationTokenIds":ids[len(prefix):],
                            "rawContinuation": tokenizer.decode(ids[len(prefix):],skip_special_tokens=False),
                            "fullDecoded":tokenizer.decode(ids,skip_special_tokens=False),
                            "samplerFullDecoded":text,"seed":args.seed,"temperature":0.7,"top_k":40,
                            "repetition_penalty":1.0})
        if arm != "base":
            output_path=args.output / (arm+".pt")
            torch.save({"config":checkpoint["config"],"model":model.state_dict()},output_path)
            weights_hash=sha(output_path.read_bytes())
        else:
            weights_hash=metadata["model_sha256"]
        results[arm]={"weights_sha256":weights_hash,"training_target_tokens":train_tokens,
                      "training_input_tokens":train_inputs,"loss_history":history,"evaluation":evaluation,
                      "samples":samples}
        (args.output/"results.json").write_text(json.dumps(results,indent=2)+"\n")
        print(arm, {s:{"observed":e["tasks"]["observed_correct"],"both":e["tasks"]["both_correct"],
                       "unknown":e["tasks"]["hidden_correct"],"bpB":e.get("literary",{}).get("bits_per_byte")}
                    for s,e in evaluation.items()},flush=True)


if __name__=="__main__":
    main()
