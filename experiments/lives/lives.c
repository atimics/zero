// Experimental private state alongside the native Crownless simulation.
// Fixed identities. Simultaneous decisions. No access to the other mind.
#include "sim/cc_sim.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static CcSim sim;
typedef struct {
    CcId id;
    int love, trust, duty, fear, regret, jealous, silence, secret, vow;
    int freedom, last, scar, memory, force;
} Mind;
enum { WAIT, WRITE, CONFESS, VOW, BURN, MEND };
static int bound(int x){ return x<0?0:x>100?100:x; }

// Common shocks across arms, independent of the number of decisions taken.
static unsigned draw(unsigned seed,unsigned step,unsigned lane){
    unsigned x=seed+step*0x9e3779b9u+lane*0xb5297a4du;
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu;
    return x^(x>>16);
}

static CcCharacter *person(CcId id){
    for(int i=0;i<sim.character_count;i++)
        if(sim.characters[i].id==id) return &sim.characters[i];
    return NULL;
}

static const char *surname(const char *s){
    const char *p=strrchr(s,' ');
    return p?p+1:s;
}

static Mind cast(unsigned seed,int side,const CcCharacter *other){
    CcCharacter *pool[CC_MAX_CHARACTERS];
    int n=0;
    for(int i=0;i<sim.character_count;i++){
        CcCharacter *p=&sim.characters[i];
        const CcSettlement *home=CcSimSettlement(&sim,p->home_settlement_id);
        if(!home || home->kingdom_id!=sim.kingdoms[side].id ||
           p->death_day<=sim.current_day || CcCharacterAgeYears(&sim,p)<18) continue;
        if(other && (!strcmp(surname(p->name),surname(other->name)) ||
           p->ancestor_id==other->id || other->ancestor_id==p->id ||
           (p->ancestor_id && p->ancestor_id==other->ancestor_id))) continue;
        pool[n++]=p;
    }
    if(!n) abort();
    CcCharacter *p=pool[draw(seed,0,side)%n];
    return (Mind){.id=p->id,.love=35+draw(seed,0,side+2)%46,
        .trust=32+draw(seed,0,side+4)%39,.duty=15+draw(seed,0,side+6)%76,
        .freedom=draw(seed,0,side+8)%101,.secret=1,.fear=100-bound(p->courage)};
}

static int decide(Mind a,const CcCharacter *p,int war,int hunger,int shock){
    int risk=war*(a.duty/2+a.fear/3)+p->stress/3+hunger/3;
    int reach=(a.love+a.trust)/2+a.regret/3-a.jealous/2-risk+shock-a.freedom/6;
    if(a.scar && a.regret>13 && reach+a.regret/2>0) return MEND;
    if((a.jealous>24 || (war && a.last==WRITE && a.duty>64) || a.vow)
       && reach<-12 && !a.scar) return BURN;
    if(reach<18) return WAIT;
    if(a.secret && a.trust>54 && reach>45) return CONFESS;
    if(!a.secret && !a.vow && a.trust>67 && a.love>45+a.freedom*3/5 && reach>55) return VOW;
    return WRITE;
}

static void apply(Mind *m,CcCharacter *p,int mine,int received,int war,int day){
    int kind=received==WRITE || received==VOW || received==CONFESS || received==MEND;
    int hurt=received==BURN;
    m->silence=kind?0:m->silence+1;
    m->jealous=bound(m->jealous+(m->silence>=2?7:-8)+hurt*15);
    m->trust=bound(m->trust+kind*4+(received==CONFESS)*8+(received==MEND)*7
                   -hurt*28-(m->silence>2)*4);
    m->love=bound(m->love+kind*(4-m->freedom/24)+(received==CONFESS)*4-hurt*12-(m->silence>3)*3);
    m->fear=bound(m->fear+war*3+hurt*10-kind*5-(!war)*2);
    if(mine==CONFESS) m->secret=0;
    if(mine==VOW) m->vow=1;
    if(mine==BURN){ m->scar=1; m->vow=0; }
    if(mine==MEND) m->scar=0;
    m->regret=bound(m->regret+(mine==BURN)*22+(m->scar?5:0)-(mine==MEND)*28-2);
    m->last=received;
    int impact=(mine==BURN || hurt)?45:(mine==VOW || received==VOW)?36:
               (mine==MEND || received==MEND)?32:(mine==CONFESS || received==CONFESS)?21:kind?6:0;
    m->force=bound(m->force-2);
    if(impact && impact>=m->force){ m->memory=day; m->force=impact; }
    p->stress=bound(p->stress+hurt*12+(mine==BURN)*6+(m->silence>2)*2-kind*4);
}

int main(int argc,char **argv){
    if(argc!=3) return 2;
    for(int seed=atoi(argv[1]);seed<atoi(argv[2]);seed++)
    for(int arm=0;arm<2;arm++){
        CcSimInit(&sim,seed);
        Mind m[2];
        m[0]=cast(seed,0,NULL);
        m[1]=cast(seed,1,person(m[0].id));
        if(!arm) sim.diplomacy[0][1]=sim.diplomacy[1][0]=CC_DIPLOMACY_PEACE;
        for(int step=1;step<=26;step++){
            CcCharacter *p[2]={person(m[0].id),person(m[1].id)};
            if(!p[0] || !p[1] || p[0]->death_day<=sim.current_day ||
               p[1]->death_day<=sim.current_day) break;
            int war=sim.diplomacy[0][1]==CC_DIPLOMACY_WAR;
            int action[2],hunger[2];
            for(int i=0;i<2;i++){
                const CcSettlement *home=CcSimSettlement(&sim,p[i]->home_settlement_id);
                hunger[i]=home->hunger;
                action[i]=decide(m[i],p[i],war,hunger[i],(int)(draw(seed,step,i)%61)-30);
            }
            for(int i=0;i<2;i++){
                Mind a=m[i];
                int stress=p[i]->stress;
                apply(&m[i],p[i],action[i],action[1-i],war,sim.current_day);
                printf("%d\t%d\t%d\t%d\t%llu\t%s\t%d\t%s\t%d",seed,arm,sim.current_day,i,
                  (unsigned long long)a.id,p[i]->name,CcCharacterAgeYears(&sim,p[i]),
                  CcSimSettlement(&sim,p[i]->home_settlement_id)->name,war);
                int fields[]={hunger[i],stress,a.love,a.trust,a.duty,a.fear,a.regret,a.jealous,
                  a.silence,a.secret,a.vow,a.last,a.scar,a.memory,action[i],m[i].trust,m[i].love,
                  m[i].vow,m[i].memory,p[i]->stress,a.freedom};
                for(size_t j=0;j<sizeof(fields)/sizeof(fields[0]);j++) printf("\t%d",fields[j]);
                puts("");
            }
            CcSimAdvanceDays(&sim,14);
        }
        char error[512];
        if(!CcSimValidate(&sim,error,sizeof error)){
            fprintf(stderr,"%d %d %s\n",seed,arm,error); return 1;
        }
    }
    return ferror(stdout)!=0;
}
