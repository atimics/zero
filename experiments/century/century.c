// Extend the paired experiment in one continuous native world per arm.
#define main previous_experiment
#include "../lives/lives.c"
#undef main
#include <assert.h>

typedef struct {
    int date, act, report, weight, debt;
    CcId author, recipient;
} Legacy;

static void tell(Legacy *b,int date,int act,CcId author,CcId recipient){
    int weight[]={0,1,4,7,8,6};
    if(!act || weight[act]<b->weight) return;
    b->date=date; b->act=b->report=act; b->weight=weight[act];
    b->author=author; b->recipient=recipient;
}

static void run(int seed,int arm){
    CcSimInit(&sim,seed);
    Mind m[2]; int slot[2], gen[2]={0}, opened[2]={0};
    Legacy letters[2]={0};
    for(int i=0;i<2;i++){
        // Pick older adults to allow a second handover. Never inspect their death dates.
        for(int k=0;k<4;k++){
            Mind next=cast(seed+7919*k,i,i?person(m[0].id):NULL);
            if(!k || CcCharacterAgeYears(&sim,person(next.id))>CcCharacterAgeYears(&sim,person(m[i].id)))
                m[i]=next;
        }
        slot[i]=(int)(person(m[i].id)-sim.characters);
    }
    if(!arm) sim.diplomacy[0][1]=sim.diplomacy[1][0]=CC_DIPLOMACY_PEACE;
    for(int q=0;q<=400;q++){
        CcCharacter *p[2]; const CcSettlement *town[2];
        int age[2],act[2]={-1,-1},changed[2]={0},discovered[2]={0};
        for(int i=0;i<2;i++){
            p[i]=&sim.characters[slot[i]];
            age[i]=CcCharacterAgeYears(&sim,p[i]);
            town[i]=CcSimSettlement(&sim,p[i]->home_settlement_id);
            assert(town[i]);
            Legacy *b=&letters[i];
            if(p[i]->id!=m[i].id){
                assert(p[i]->ancestor_id==m[i].id);
                gen[i]++; changed[i]=1; opened[i]=0;
                unsigned lane=20*gen[i]+i;
                m[i]=(Mind){.id=p[i]->id,.love=38+draw(seed,0,lane)%40,
                  .trust=44,.secret=1,.fear=100-bound(p[i]->courage),
                  .duty=15+draw(seed,0,lane+2)%76,.freedom=draw(seed,0,lane+4)%101};
                // Oral accounts can invert a promise and a rejection. Never edit the original.
#ifndef FAITHFUL_ARCHIVE
                if(b->date && draw(seed,0,lane+6)%3==0) b->report=b->report==BURN?VOW:BURN;
#endif
                b->weight/=2;
            }
            if(!opened[i] && age[i]>=18){
                opened[i]=1;
                if(gen[i] && b->date){
                    if(draw(seed,0,20*gen[i]+i+8)%2 && b->act!=b->report){
                        discovered[i]=1;
                        b->report=b->act;
                    }
                    m[i].trust=bound(m[i].trust+(b->report==BURN?-24:15)-b->debt);
                    m[i].fear=bound(m[i].fear+b->debt);
                }
            }
        }
        int war=CcSimKingdomsAtWar(&sim,town[0]->kingdom_id,town[1]->kingdom_id);
        int active=q<400 && opened[0] && opened[1] && gen[0]==gen[1];
        if(active) for(int i=0;i<2;i++)
            act[i]=decide(m[i],p[i],war,town[i]->hunger,(int)(draw(seed,q+1,i)%61)-30);
        for(int i=0;i<2;i++){
            Mind a=m[i]; Legacy b=letters[i]; int stress=p[i]->stress;
            if(active){
                apply(&m[i],p[i],act[i],act[1-i],war,sim.current_day);
                // Each household keeps what arrived. Burning encumbers the family
                // claim to a shared field. Restitution reduces the disputed share.
                tell(&letters[i],sim.current_day,act[1-i],p[1-i]->id,p[i]->id);
                letters[i].debt=bound(b.debt+10*(act[1-i]==BURN)-10*(act[1-i]==MEND));
                if(letters[i].debt>30) letters[i].debt=30;
            }
            printf("%d\t%d\t%d\t%d\t%llu\t%llu\t%s\t%s\t%llu\t%llu",seed,arm,q,i,
               (unsigned long long)p[i]->id,(unsigned long long)p[i]->ancestor_id,p[i]->name,town[i]->name,
               (unsigned long long)b.author,(unsigned long long)b.recipient);
            int v[]={age[i],gen[i],changed[i],discovered[i],war,town[i]->hunger,stress,
                a.love,a.trust,a.duty,a.fear,a.regret,a.jealous,a.silence,a.secret,a.vow,
                a.last,a.scar,a.freedom,b.date,b.act,b.report,b.debt,act[i],m[i].trust,m[i].vow,
                m[i].memory,letters[i].date};
            for(size_t k=0;k<sizeof v/sizeof *v;k++) printf("\t%d",v[k]);
            puts("");
        }
        if(q<400) CcSimAdvanceDays(&sim,91);
    }
    assert(sim.current_day==36401);
    char error[512];
    if(!CcSimValidate(&sim,error,sizeof error)){
        fprintf(stderr,"%d %d %s\n",seed,arm,error); exit(1);
    }
}
int main(int argc,char **argv){
    if(argc!=2) return 2;
    for(int arm=0;arm<2;arm++) run(atoi(argv[1]),arm);
    return ferror(stdout)!=0;
}
