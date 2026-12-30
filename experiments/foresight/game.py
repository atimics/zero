"""Alternating offers with private evidence and enforceable challenges."""
import sys,json,gzip,math
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'stakes'))
import bargain as old
from reconstruct import samples
from meet import surface,pron,obj,clause,answer
A,B=old.A,old.B
CAST=(B,A)

def card(w,x,g):
    # A claimant can assert a patch. The respondent can assert an open letter.
    # Assets are capped at two units, the largest possible award.
    small=min(g['estate'],2)
    need=int(g['need']>1)
    if w==B: return (int(x['cloth']=='patched'),small,need)
    return (int(x['location']=='open'),small,need,int(x['record'] is True))

def deals(rows,m):
    for x,_,a,b in samples(rows,m):
        yield card(B,x,old.motives(B,b)),card(A,x,old.motives(A,a))

def legal(h):
    if not h: return ('claim2','ask2','claim1','ask1')
    if h[-1] in ('accept','trial','withdraw','call'): return ()
    acts=['accept','trial']
    if h[-1].startswith('claim'): acts.append('call')
    if len(h)%2==0: acts.append('withdraw')
    if len(h)<5:
        last=int(h[-1][-1])
        for n in range(3):
            if (n<last if len(h)%2 else n>last):
                if len(h)==1: acts.append('claim'+str(n))
                # No repeat offers by one side.
                if not any(x.endswith(str(n)) for x in h[::2] if len(h)%2==0) and not any(x.endswith(str(n)) for x in h[1::2] if len(h)%2==1):
                    acts.append('ask'+str(n))
        if len(h)>1:
            acts=[x for x in acts if not x.startswith('ask') or
                  (int(x[-1])<int(h[-2][-1]) if len(h)%2==0 else int(x[-1])>int(h[-2][-1]))]
    return tuple(acts)

def outcome(h,cards):
    b,a=cards
    end=h[-1]
    # The court can subpoena both objects if the bargaining breaks down.
    # A proven lie forfeits the case. Otherwise the court reviews both.
    caught=end=='call' and not cards[len(h)%2][0]
    if end=='accept': award=int(h[-2][-1])
    elif end=='withdraw': award=0
    elif caught: award=2*(len(h)%2)
    else: award=2*int(a[3] and (not a[0] or b[0]))
    transfer=min(award,a[1])
    fee=min(b[1],int(end in ('trial','call') and award==0))
    return transfer,fee,bool(caught)

def payoff(h,cards):
    t,f,caught=outcome(h,cards)
    court=h[-1] in ('trial','call')
    gains=[(t-f)*(1+.5*cards[0][2]),-t*(1+.5*cards[1][2])]
    for i,c in enumerate(cards):
        if court: gains[i]-=.42
        if caught and i==len(h)%2: gains[i]-=1
        if any(x.startswith('claim') for x in h[i::2]) and not c[0]: gains[i]-=.035
        gains[i]-=.035*len(h)
    # The Gannet heir values a public vindication. Rillbank values privacy.
    if court and t: gains[0]+=.6
    if court and not cards[1][0]: gains[1]-=.75
    if h[-1]=='withdraw': gains[0]-=.28
    return gains

def encode(h): return '/'.join(h)
