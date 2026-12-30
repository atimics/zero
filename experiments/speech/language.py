"""Semantic moves. Learn linear order from the existing dependency model."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'foresight'))
from stage import *
from meet import name
import re

# A relation lexicon, no ordered utterances. Arguments are semantic roles.
R,W=name('Rose'),name('Willem')
REL=[
 ('doubt','doubted',R,W),('punish','punished',R,W),
 ('forgive','forgave',R,W),('love','loved',R,W),
 ('keep','kept',W,obj('promise','his')),('hide','hid',R,obj('letter','the')),
 ('mend','mended',R,obj('cloak','the')),('read','read',R,obj('letter','the')),
 ('answer','answered',R,W),('trust','trusted',W,R),
 ('wear','wore',R,obj('cloak','the')),('betray','betrayed',W,R)]
MODES=['ask','think','admit','hope','suspect','fear','swear','regret','insist']

def realize_speech(m,t,negative,mode):
    base,past,agent,patient=REL[t]
    e=dict(nsubj=agent,obj=patient)
    ask=mode=='ask'
    if ask or negative: e['aux']=('VBD','do',{})
    if negative: e['advmod']=('RB','not',{})
    if not ask: e['mark']=('IN','that',{})
    tree=('VB',base,e) if ask or negative else ('VBD',past,e)
    if not ask: tree=('VBP',mode,dict(nsubj=pron('I'),ccomp=tree))
    if ask and negative:
        # Negation follows the inverted subject in uncontracted questions.
        slot="VB|@ advmod aux nsubj obj"
        rules=dict(m["syntax"]["rules"])
        rules[slot]={k:v for k,v in rules[slot].items() if k.split().index("nsubj")<k.split().index("advmod")<k.split().index("@")}
        m=dict(m,syntax=dict(m["syntax"],rules=rules))
    return surface(m,tree,ask)

def moves(m):
    return [dict(topic=t,negative=neg,mode=mode,**realize_speech(m,t,neg,mode))
            for t in range(len(REL)) for neg in (False,True) for mode in MODES]

def words(line):
    return re.findall("[a-z']+|[?]",line.lower())
