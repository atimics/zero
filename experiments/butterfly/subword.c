#define ZERO_PIECES
#define TOKEN_BITS 11
#include "deep.c"

typedef struct { size_t start; double key; } Block;
static int compare(const void *x, const void *y)
{
    const Block *a=x, *b=y;
    return a->key < b->key ? -1 : a->key > b->key ? 1 :
           (a->start>b->start)-(a->start<b->start);
}

static double bpb(Butterfly *b, Corpus *set)
{
    double total = 0;
    size_t bytes = 0;
    for (size_t i=0; i+1<set->length; i+=WINDOW) {
        size_t left = set->length-1-i;
        int n = left < WINDOW ? (int)left : WINDOW;
        total += n * pass(b,set->data+i,n,0,NULL);
    }
    for (size_t i=1;i<set->length;++i) bytes += meta[set->data[i]][0];
    return total / log(2.) / bytes;
}

int main(int argc, char **argv)
{
    if (argc!=6) fail("subword DIR MODE SEED EPOCHS WEIGHTS");
    long mode=parse_long(argv[2],"mode"), seed=parse_long(argv[3],"seed");
    long epochs=parse_long(argv[4],"epochs");
    if (mode<0 || mode>3 || seed<0 || epochs < -1 || epochs>100) fail("bad run");
    clocks = mode >= 2;
    int curriculum = mode & 1;
    depth=3; mix=1; tied=0;
    Butterfly b;
    init(&b,seed);
    char path[4096];
    if (strlen(argv[1])>4000) fail("path too long");
    snprintf(path,sizeof path,"%s/meta",argv[1]);
    FILE *fp=fopen(path,"rb");
    if (!fp || fread(meta,1,sizeof meta,fp)!=sizeof meta) fail("bad meta");
    fclose(fp);
    for (int i=0;i<ALPHABET;++i) if (!meta[i][0]) fail("empty piece");
    if (epochs==-1) { check(&b); free_fly(&b); return 0; }
    Corpus sets[3]={0};
    const char *names[]={"train","valid","test"};
    for (int i=0;i<3;++i) {
        snprintf(path,sizeof path,"%s/%s",argv[1],names[i]);
        corpus_add_file(&sets[i],path,2);
        if (sets[i].length<=WINDOW) fail("short corpus");
        for (size_t j=0;j<sets[i].length;++j)
            if (sets[i].data[j]>=ALPHABET) fail("bad token");
    }
    size_t count[ALPHABET]={0}, n=(sets[0].length-1)/WINDOW;
    for (size_t i=0;i<sets[0].length;++i) ++count[sets[0].data[i]];
    Block *plan=zero_alloc(n,sizeof(Block));
    Parameter slices[2*ALPHABET], *refs[2*ALPHABET+GROUPS];
    Model active={0};
    Rng order;
    rng_seed(&order, seed+1000000ULL);
    if (!epochs) weights(&b,argv[5],0);
    printf("mode=%ld seed=%ld params=%zu blocks=%zu\n",mode,seed,model_parameter_total(&b.adam),n);
    for (int epoch=0;epoch<epochs;++epoch) {
        for (size_t i=0;i<n;++i) {
            double rarity=0;
            Token *x=sets[0].data+i*WINDOW;
            for (int j=1;j<=WINDOW;++j) rarity += log((double)sets[0].length/count[x[j]]);
            // Overlapping difficulty bands, followed by fully shuffled replay.
            plan[i]=(Block){i*WINDOW, rng_unit(&order)+(curriculum && !epoch ? rarity/WINDOW : 0)};
        }
        qsort(plan,n,sizeof(Block),compare);
        for (size_t i=0;i<n;++i) {
            Token *x=sets[0].data+plan[i].start;
            rows(&b,&active,slices,refs,x);
            model_zero_grad(&active);
            if (!isfinite(pass(&b,x,WINDOW,1,NULL))) fail("nonfinite");
            optimizer_update(&active,epoch*n+i+1,.003f/(1.f+.3f*epoch),0,1,1);
        }
        printf("epoch=%d valid_bpb=%.6f\n",epoch+1,bpb(&b,&sets[1]));
        fflush(stdout);
    }
    if (epochs) weights(&b,argv[5],1);
    printf("test_bpb=%.6f\n",bpb(&b,&sets[2]));
    free(plan);
    free_fly(&b);
    for (int i=0;i<3;++i) corpus_destroy(&sets[i]);
    return 0;
}
