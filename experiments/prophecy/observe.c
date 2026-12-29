// Compile against Crownless 37549cda83a727467bcc1a50c790ab8e0a96a2f7.
#include "sim/cc_sim.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static CcSim sim;

static void snapshot(int seed, int arm) {
    int wars=0, lost=0;
    for(int i=0;i<sim.kingdom_count;i++)
        for(int j=i+1;j<sim.kingdom_count;j++)
            wars += sim.diplomacy[i][j]==CC_DIPLOMACY_WAR;
    for(int i=0;i<sim.war_party_count;i++) lost+=sim.war_parties[i].casualties;
    const CcEvent *e=NULL;
    for(int i=0;i<sim.event_count;i++) {
        const CcEvent *x=CcSimRecentEvent(&sim,i);
        if(x->day<=sim.current_day-7) break;
        if(x->kind==CC_EVENT_RELATIONSHIP_CHANGED &&
           (strstr(x->text,"stand watch together") || strstr(x->text,"burned granaries"))) {
            if(e) abort();
            e=x;
        }
    }
    printf("%d\t%d\t%d\t%d\t%d\t%d\t%d",seed,arm,sim.current_day,wars,lost,
           sim.relationship_count,e?e->magnitude:0);
    if(e) {
        const CcRelationship *r=CcSimRelationship(&sim,e->actor_id,e->target_id);
        printf("\t%s\t%s\t%s\t%d\t%d\t%s",CcSimCharacter(&sim,e->actor_id)->name,
            CcSimCharacter(&sim,e->target_id)->name,CcSimSettlement(&sim,e->location_id)->name,
            r->trust,r->affinity,e->text);
    } else printf("\t-\t-\t-\t0\t0\t-");
    for(int i=0;i<sim.settlement_count;i++){
        const CcSettlement *t=&sim.settlements[i];
        CcFoodEconomy f={0};
        if(!CcSimFoodEconomyAtSettlement(&sim,t->id,&f)) abort();
        printf("\t%s,%d,%d,%d,%d,%d,%d,%d",t->name,t->hunger,f.stock,f.incoming,
               f.weekly_production,f.weekly_consumption,t->security,t->prosperity);
    }
    puts("");
}

int main(int argc,char **argv) {
    if(argc!=4) return 2;
    for(int seed=atoi(argv[1]);seed<atoi(argv[2]);seed++) {
        for(int arm=0;arm<2;arm++){
            CcSimInit(&sim,seed);
            // Control removes only the opening wars. All subsequent dynamics are native.
            if(!arm) for(int i=0;i<sim.kingdom_count;i++)
                for(int j=0;j<sim.kingdom_count;j++) sim.diplomacy[i][j]=CC_DIPLOMACY_PEACE;
            snapshot(seed,arm);
            for(int w=0;w<atoi(argv[3]);w++){
                CcSimAdvanceDays(&sim,7);
                snapshot(seed,arm);
            }
            char error[512];
            if(!CcSimValidate(&sim,error,sizeof error)){
                fprintf(stderr,"%d %d %s\n",seed,arm,error);
                return 1;
            }
        }
    }
    return ferror(stdout)!=0;
}
