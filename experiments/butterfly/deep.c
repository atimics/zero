// Build on the same byte tree and visited-row optimizer as the width sweep.
#define ZERO_DEEP
#include "wide.c"

enum { MAX_LAYERS = 3 };
static int depth, tied, mix;
#ifdef ZERO_PIECES
static unsigned char meta[ALPHABET][3];
static int clocks;
static int copy_memory(Token token, int layer, int i)
{
    // Half of each upper layer tracks the fast path at every step.
    return clocks && layer && (i & 1) && !meta[token][layer];
}
#endif
static float state[MAX_LAYERS][WINDOW+1][WIDTH], grad[MAX_LAYERS][WINDOW+1][WIDTH];
static float candidate[MAX_LAYERS][WINDOW][WIDTH], keep[MAX_LAYERS][WIDTH];
static int offset(int l) { return tied ? 0 : l * WIDTH; }
static int stride(int l) { return mix && l ? (l == 1 ? 17 : 41) : 12; }
static int second(int l) { return mix && l ? (l == 1 ? 1 : 7) : 3; }

static void init(Butterfly *b, long seed)
{
    init_fly(b, 0, 0, seed);
#ifdef ZERO_PIECES
    Rng rng;
    rng_seed(&rng, seed);
    for (int g = EMB; g <= BIAS; ++g) {
        Parameter *p = &b->group[g];
        parameter_destroy(p);
        size_t count = g == BIAS ? ALPHABET-1 : (ALPHABET-(g==HEAD))*WIDTH;
        parameter_create(p, "piece", count, 0);
        if (g != BIAS) parameter_random(p,&rng,g==EMB ? .4f : .2f);
    }
#endif
    for (int g = EDGE; g <= SECOND; ++g) {
        Parameter *p = &b->group[g];
        parameter_destroy(p);
        parameter_create(p, "recurrent", (tied ? 1 : depth) * WIDTH, 0);
        for (size_t i = 0; i < p->count; ++i)
            p->w[i] = g != RATE ? .25f : i % WIDTH % 4 == 0 ? 0 : i % WIDTH % 4 == 1 ? -2 : -4;
    }
    for (size_t i = 0; i < b->group[HEAD].count; ++i)
        b->group[HEAD].w[i] *= sqrtf(32.f / WIDTH);
}

// Each layer has distinct temporal memory. The upper layers add a damped
// correction to the current lower-layer signal before the single readout.
static double pass(Butterfly *b, const Token *x, int len, int train, Rng *sample)
{
    Parameter *p = b->group;
    double loss = 0;
    if (train) memset(grad, 0, sizeof grad);
    for (int l = 0; l < depth; ++l)
        for (int i = 0; i < WIDTH; ++i) keep[l][i] = logistic(p[RATE].w[offset(l)+i]);
    for (int t = 0; t < len; ++t) {
        float *v = p[EMB].w + x[t] * WIDTH;
        for (int l = 0; l < depth; ++l) {
            float *prev = state[l][t], *out = state[l][t+1];
            for (int i = 0; i < WIDTH; ++i) {
#ifdef ZERO_PIECES
                if (copy_memory(x[t],l,i)) {
                    out[i] = prev[i];
                    continue;
                }
#endif
                int j = (i + stride(l)) % WIDTH, k = (i + second(l)) % WIDTH;
                int a = offset(l) + i;
                float z = v[i] + p[SECOND].w[a] * prev[k];
                if (v[j] > 0) z += p[EDGE].w[a] * v[j] * prev[j];
                float c = candidate[l][t][i] = fmaxf(-1, fminf(1, z));
                float h = keep[l][i] * prev[i] + (1 - keep[l][i]) * c;
                out[i] = l ? .5f * (v[i] + h) : h;
            }
            v = out;
        }
        if (sample && t+1 < len) continue;
        int node = 0;
        for (int bit = TOKEN_BITS-1; bit >= 0; --bit) {
            int base = node * WIDTH;
            float z = p[BIAS].w[node];
            for (int i = 0; i < WIDTH; ++i) z += v[i] * p[HEAD].w[base+i];
            int y = sample ? rng_unit(sample) < logistic(z / .8f) : (x[t+1] >> bit) & 1;
            loss += fmaxf(0,z) - y*z + log1p(exp(-fabs(z)));
            if (train) {
                float dz = (logistic(z)-y)/len;
                p[BIAS].g[node] += dz;
                for (int i = 0; i < WIDTH; ++i) {
                    p[HEAD].g[base+i] += dz * v[i];
                    grad[depth-1][t+1][i] += dz * p[HEAD].w[base+i];
                }
            }
            node = 2*node+1+y;
        }
        if (sample) return node - (ALPHABET-1);
    }
    if (!train) return loss / len;
    for (int t = len-1; t >= 0; --t) {
        for (int l = depth-1; l >= 0; --l) {
            float *v = l ? state[l-1][t+1] : p[EMB].w + x[t]*WIDTH;
            float *dv = l ? grad[l-1][t+1] : p[EMB].g + x[t]*WIDTH;
            float *prev = state[l][t], *dp = grad[l][t];
            for (int i = 0; i < WIDTH; ++i) {
#ifdef ZERO_PIECES
                if (copy_memory(x[t],l,i)) {
                    dp[i] += grad[l][t+1][i];
                    continue;
                }
#endif
                int j = (i + stride(l)) % WIDTH, k = (i + second(l)) % WIDTH;
                int a = offset(l)+i;
                float d = grad[l][t+1][i] * (l ? .5f : 1.f);
                if (l) dv[i] += d;
                float r = keep[l][i], c = candidate[l][t][i];
                p[RATE].g[a] += d * (prev[i]-c) * r * (1-r);
                dp[i] += d*r;
                float dz = fabsf(c) < 1 ? d*(1-r) : 0;
                dv[i] += dz;
                p[SECOND].g[a] += dz * prev[k];
                dp[k] += dz * p[SECOND].w[a];
                if (v[j] > 0) {
                    p[EDGE].g[a] += dz * v[j] * prev[j];
                    dv[j] += dz * p[EDGE].w[a] * prev[j];
                    dp[j] += dz * p[EDGE].w[a] * v[j];
                }
            }
        }
    }
    return loss / len;
}

#ifndef ZERO_PIECES
static double score_split(Butterfly *b, const Corpus *data)
{
    double nats = 0;
    for (size_t i = 0; i+1 < data->length; i += WINDOW) {
        size_t left = data->length-1-i;
        int len = left < WINDOW ? (int)left : WINDOW;
        nats += len * pass(b, data->data+i, len, 0, NULL);
    }
    return nats / (data->length-1) / log(2.);
}

#endif

static void check(Butterfly *b)
{
    Token x[WINDOW+1];
    for (int i = 0; i <= WINDOW; ++i) x[i] = (i*37)%256;
    double base = pass(b,x,WINDOW,1,NULL);
    if (depth == 1) {
        b->stride = 12;
        b->second = 3;
        b->activation = 2;
        b->feedback = 0;
        double ref = fly_sequence(&b->adam,x,0);
        if (fabs(ref-base)>1e-5) fail("shallow parity");
    }
    for (int g = 0; g < GROUPS; ++g) {
        Parameter p = b->group[g];
        if (!p.count) continue;
        size_t span = g >= EDGE ? WIDTH : p.count;
        for (size_t a = 0; a < p.count; a += span) {
            size_t k = a;
            for (size_t i = a; i < a+span; ++i)
                if (fabs(p.g[i]) > fabs(p.g[k])) k = i;
            float w = p.w[k], eps = .001f;
            p.w[k] = w + eps;
            double plus = pass(b,x,WINDOW,0,NULL);
            p.w[k] = w - eps;
            double minus = pass(b,x,WINDOW,0,NULL);
            p.w[k] = w;
            double num = (plus-minus)/(2*eps);
            if (!isfinite(num+p.g[k]) || p.g[k]==0 || fabs(num-p.g[k]) > 2e-5+.025*fabs(num))
                fail("gradient mismatch");
        }
    }
    puts("gradient checks passed");
}

#ifndef ZERO_PIECES
int main(int argc, char **argv)
{
    if (argc < 7) fail("deep MODE SEED STEPS ORDER DIR WEIGHTS [PROMPT...]");
    long mode = parse_long(argv[1],"mode"), seed = parse_long(argv[2],"seed");
    long steps = parse_long(argv[3],"steps"), shuffle = parse_long(argv[4],"order");
    if (mode<0 || mode>3 || seed<0 || steps < -1 || steps>10000000 || shuffle<0 || shuffle>1)
        fail("bad configuration");
    depth = mode ? 3 : 1;
    tied = mode != 3;
    mix = mode >= 2;
    Butterfly b;
    init(&b,seed);
    if (steps == -1) {
        check(&b);
        free_fly(&b);
        return 0;
    }
    Corpus sets[3] = {0};
    const char *names[] = {"train","valid","test"};
    for (int i = 0; i < 3; ++i) {
        char path[4096];
        if (snprintf(path,sizeof path,"%s/%s",argv[5],names[i]) >= (int)sizeof path) fail("path");
        corpus_add_file(&sets[i],path,1);
        if (sets[i].length <= WINDOW) fail("short split");
    }
    size_t blocks = (sets[0].length-1)/WINDOW;
    size_t *order = zero_alloc(blocks,sizeof *order);
    Rng rng;
    rng_seed(&rng,1000000ULL+seed);
    Model active = {0};
    Parameter slices[512], *refs[520];
    if (steps == 0) weights(&b,argv[6],0);
    double start = wall_seconds();
    for (long step = 1; step <= steps; ++step) {
        size_t ix = (step-1)%blocks;
        if (shuffle && !ix) {
            for (size_t i = 0; i < blocks; ++i) {
                size_t j = rng_next(&rng)%(i+1);
                order[i] = order[j];
                order[j] = i;
            }
        }
        size_t pos = shuffle ? order[ix]*WINDOW : rng_next(&rng)%(sets[0].length-WINDOW);
        Token *x = sets[0].data+pos;
        rows(&b,&active,slices,refs,x);
        model_zero_grad(&active);
        if (!isfinite(pass(&b,x,WINDOW,1,NULL))) fail("nonfinite loss");
        optimizer_update(&active,step,.003f*sqrtf(486.f/WIDTH),0,1,1);
        if (step==15000 || step==steps) {
            printf("mode=%ld seed=%ld shuffle=%ld params=%zu steps=%ld seconds=%.2f ",
                   mode,seed,shuffle,model_parameter_total(&b.adam),step,wall_seconds()-start);
            double before = wall_seconds();
            printf("valid=%.6f\n",score_split(&b,&sets[1]));
            fflush(stdout);
            start += wall_seconds()-before;
        }
    }
    if (steps) weights(&b,argv[6],1);
    printf("test=%.6f\n",score_split(&b,&sets[2]));
    for (int i = 7; i < argc; ++i) {
        size_t n = strlen(argv[i]);
        if (!n || n>WINDOW) fail("prompt length");
        Token x[WINDOW];
        for (size_t j = 0; j<n; ++j) x[j]=(unsigned char)argv[i][j];
        Rng gen;
        rng_seed(&gen,i+5);
        printf("[%s]",argv[i]);
        for (int j = 0; j<180; ++j) {
            int y = (int)pass(&b,x,(int)n,0,&gen);
            if (n==WINDOW) {
                --n;
                memmove(x,x+1,n*sizeof(Token));
            }
            x[n++]=y;
            if (y==10 || (y>=32 && y<=126)) putchar(y);
            else printf("\\x%02x",y);
        }
        puts("");
    }
    free(order);
    for (int i=0;i<3;++i) corpus_destroy(&sets[i]);
    free_fly(&b);
    return 0;
}
#endif
