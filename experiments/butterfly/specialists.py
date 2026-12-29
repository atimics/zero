"""Inspect fixed expert contributions without routing on the target token."""
import argparse
import collections
import json
import os
from pathlib import Path
import re

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from pieces import Codec, V


class Neural:
    def __init__(self, path, meta, width, clocks):
        self.meta, self.clocks = meta, clocks
        data = np.fromfile(path, '<f4')
        sizes = [V*width, (V-1)*width, V-1] + [3*width]*3
        if len(data) != sum(sizes):
            raise ValueError("checkpoint width mismatch")
        self.emb, self.head, self.bias, self.edge, rate, self.second = [
            x.reshape(-1, width) if len(x) != V-1 else x
            for x in np.split(data, np.cumsum(sizes)[:-1])]
        self.keep = 1 / (1 + np.exp(-rate))
        self.j = [(np.arange(width)+s) % width for s in (12, 17, 41)]
        self.k = [(np.arange(width)+s) % width for s in (3, 1, 7)]
        self.reset()

    def reset(self):
        self.h = np.zeros_like(self.edge)

    def consume(self, token):
        v = self.emb[token]
        for l in range(3):
            prev, j, k = self.h[l], self.j[l], self.k[l]
            z = v + self.second[l]*prev[k] + self.edge[l]*np.maximum(0, v[j])*prev[j]
            h = self.keep[l]*prev + (1-self.keep[l])*np.clip(z, -1, 1)
            if l:
                h = (v+h)*.5
                if self.clocks and not self.meta[token, l]:
                    h[1::2] = prev[1::2]
            self.h[l] = v = h

    def distribution(self):
        z = (self.head @ self.h[-1] + self.bias).astype(float)
        prob = np.ones(1)
        for d in range(11):
            logits = z[2**d-1:2**(d+1)-1]
            children = np.repeat(prob, 2)
            children[::2] /= 1 + np.exp(logits)
            children[1::2] /= 1 + np.exp(-logits)
            prob = children
        return prob


def cluster(train):
    # Classes share left and right neighbours. No POS tags or held-out data.
    ids = train.astype(np.int64)
    joint = np.bincount(ids[:-1]*V+ids[1:], minlength=V*V).reshape(V,V)
    neighbours = np.argsort(-joint.sum(0))[:96]
    x = np.column_stack((joint[:, neighbours], joint.T[:, neighbours])).astype(float)
    x = np.sqrt(x / np.maximum(x.sum(1, keepdims=True), 1))
    centers = x[neighbours[:48]].copy()
    for _ in range(16):
        labels = (x @ centers.T).argmax(1)
        centers.fill(0)
        np.add.at(centers, labels, x)
        centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)
    return labels


class Experts:
    def __init__(self, train, codec):
        self.table = codec.table
        self.letters = np.array([s.isalpha() for s in self.table])
        self.next = collections.defaultdict(set)
        self.words = set()
        for word in set(re.findall(rb' ?[A-Za-z]+', codec.decode(train))):
            prefix = b''
            for token in codec.encode(word):
                if prefix:
                    self.next[prefix].add(token)
                prefix += self.table[token]
            self.words.add(prefix)
        self.labels = cluster(train)
        c = self.labels[train]
        counts = np.bincount(c, minlength=48)
        prior = (counts + 1)/(len(c)+48)
        triples = np.bincount(c[:-2]*48**2+c[1:-1]*48+c[2:], minlength=48**3)
        triples = triples.reshape(48,48,48) + 40*prior
        self.grammar = (triples/triples.sum(2,keepdims=True)/prior)**.25

        # Co-occurrence across 128-piece passages. Restrict the topic signal
        # to word-like pieces of moderate frequency.
        freq = np.bincount(train, minlength=V)
        self.content = np.array([len(s.strip())>=4 and s.strip().isalpha()
                                 for s in self.table]) & (freq>=40) & (freq<4000)
        ids = np.flatnonzero(self.content)
        self.index = {v:i for i,v in enumerate(ids)}
        mat = np.zeros((len(ids), len(train)//128), dtype=np.float32)
        for i in ids:
            where = np.flatnonzero(train[:mat.shape[1]*128] == i)
            mat[self.index[i], where//128] = 1
        hits = mat.sum(1)
        expected = np.outer(hits,hits)/mat.shape[1]
        lift = (mat @ mat.T + 4)/(expected + 4)
        self.topic = np.ones((len(ids), V))
        self.topic[:,ids] = np.clip(lift,.5,8)**.35

    def factors(self, context):
        # Only consumed input can influence probabilities.
        prefix = b''
        for i in reversed(context):
            s = self.table[i]
            if not s.lstrip(b' ').isalpha():
                break
            prefix = s + prefix
            if s.startswith(b' '):
                break
        spelling = np.ones(V)
        if prefix and (prefix in self.words or prefix in self.next):
            spelling[self.letters if prefix in self.words else slice(None)] = .02
            spelling[list(self.next.get(prefix, ()))] = 1
        grammar = np.ones(V)
        if len(context)>=2:
            a,b = self.labels[context[-2:]]
            grammar = self.grammar[a,b,self.labels]
        recent = [self.index[i] for i in context[-64:] if i in self.index][-6:]
        topic = self.topic[recent].mean(0) if recent else np.ones(V)
        return spelling, grammar, topic


def evaluate(model, experts, tokens, codec, blocks):
    # Use evenly spaced, whole, non-overlapping windows on both plays.
    loss = np.zeros(5)
    size = 0
    starts = (range(0,len(tokens)-1,128) if blocks == 0 else
              np.linspace(0,(len(tokens)-1)//128-1,blocks,dtype=int)*128)
    for start in starts:
        model.reset()
        history = []
        for i in range(start,min(start+128,len(tokens)-1)):
            x,y = tokens[i:i+2]
            model.consume(x)
            history.append(x)
            p = model.distribution()
            s,g,t = experts.factors(history)
            for j,q in enumerate((p,p*s,p*g,p*t,p*s*g*t)):
                loss[j] -= np.log2(q[y]/q.sum())
            size += len(codec.table[y])
    return dict(bytes=size, bpb=dict(zip(('neural','spelling','grammar','topic','combined'),
                                         (loss/size).tolist())))


def sample(model, experts, codec, prompt, seed, combined):
    rng = np.random.default_rng(seed)
    history = codec.encode(prompt.encode())
    if not history:
        raise ValueError("empty prompt")
    out = []
    model.reset()
    for x in history:
        model.consume(x)
    for _ in range(96):
        p = model.distribution()
        if combined:
            for f in experts.factors(history):
                p *= f
        p **= 1/.8
        x = rng.choice(V,p=p/p.sum())
        model.consume(x)
        history.append(x)
        out.append(x)
    return codec.decode(out).decode(errors="backslashreplace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pieces',type=Path)
    ap.add_argument('weights',type=Path)
    ap.add_argument('--width',type=int,default=128)
    ap.add_argument('--single-clock',action='store_true')
    ap.add_argument('--blocks',type=int,default=0)
    args = ap.parse_args()
    d = args.pieces
    codec = Codec(json.loads((d/'merges.json').read_text()))
    meta = np.fromfile(d/'meta','u1').reshape(V,3)
    model = Neural(args.weights,meta,args.width,not args.single_clock)
    experts = Experts(np.fromfile(d/'train','<u2'),codec)
    freq = np.bincount(np.fromfile(d/'train','<u2'),minlength=V)
    result = {"classes": {str(k):[codec.table[i].decode(errors="backslashreplace")
                          for i in np.argsort(-freq) if experts.labels[i]==k][:8]
                          for k in range(48)}}
    for name in ('valid','test'):
        tokens = np.fromfile(d/name,'<u2')
        if not 0<=args.blocks<=(len(tokens)-1)//128:
            raise ValueError('invalid window count')
        result[name] = evaluate(model,experts,tokens,codec,args.blocks)
    result['samples'] = {p: {label:sample(model,experts,codec,p,i+12,flag)
                              for label,flag in [('neural',False),('combined',True)]}
                         for i,p in enumerate(['To be, or not to be','My lord,','The moon'])}
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__ == '__main__':
    main()
