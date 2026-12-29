// Per byte: rotate pairs, pass positive signals to a neighbour, update leaky
// memory, then predict the next byte one bit at a time. No dense projections.
enum { PAIRS = WIDTH / 2, LEVELS = 5, NODES = 255 };
#ifndef ZERO_WIDE
_Static_assert(WIDTH == 1 << LEVELS, "butterfly width");
#endif
enum { EMB, HEAD, BIAS, ANGLE, EDGE, RATE, SECOND, GROUPS };
typedef struct {
    Model adam;
    Parameter group[GROUPS], *refs[GROUPS];
    int depth, reverse, stride, linear, second, activation, horizon;
    float feedback;
} Butterfly;

static void init_fly(Butterfly *b, int depth, int reverse, long seed)
{
    *b = (Butterfly){.depth = depth, .reverse = reverse, .stride = 1, .horizon = WINDOW, .feedback = .5f};
    b->adam.parameters = b->refs;
    b->adam.parameter_count = GROUPS;
    const char *names[] = {"input", "tree", "bias", "angle", "edge", "rate", "second"};
    size_t sizes[] = {256 * WIDTH, NODES * WIDTH, NODES,
                      (size_t)depth * PAIRS, WIDTH, WIDTH, WIDTH};
    Rng rng;
    rng_seed(&rng, seed);
    for (int i = 0; i < GROUPS; ++i) {
        b->refs[i] = b->group + i;
        parameter_create(b->refs[i], names[i], sizes[i] ? sizes[i] : 1, 0);
    }
    b->group[SECOND].count = 0;
    if (!depth) b->group[ANGLE].count = 0;
    parameter_random(&b->group[EMB], &rng, .4f);
    parameter_random(&b->group[HEAD], &rng, .2f);
    parameter_random(&b->group[ANGLE], &rng, .75f);
    for (int i = 0; i < WIDTH; ++i) {
        b->group[EDGE].w[i] = .25f;
        b->group[RATE].w[i] = i % 4 == 0 ? 2.f : i % 4 == 1 ? 0.f : -2.f;
    }
}

static void free_fly(Butterfly *b)
{
    for (int i = 0; i < GROUPS; ++i) parameter_destroy(&b->group[i]);
}

static float logistic(float z)
{
    return 1.f / (1.f + expf(-z));
}

static void expand_fly(Butterfly *b, int second, int activation, int horizon)
{
    b->second = second;
    b->activation = activation;
    b->horizon = horizon;
    if (second) {
        b->group[SECOND].count = WIDTH;
        for (int i = 0; i < WIDTH; ++i) b->group[SECOND].w[i] = .25f;
    }
}

static double fly_pass(Model *m, const Token *x, int train, float *last)
{
    // adam is the first member of Butterfly.
    Butterfly *b = (Butterfly *)m;
    Parameter *p = b->group;
    float c[LEVELS * PAIRS], s[LEVELS * PAIRS], keep[WIDTH];
#ifdef ZERO_WIDE
    // Single-model CPU runner. Zero rotation stages, fixed scratch off stack.
    static float stage[128][1][WIDTH], state[129][WIDTH];
    static float candidate[128][WIDTH], grad[129][WIDTH];
    if (b->depth) fail("wide runner requires zero rotations");
    if (train) memset(grad, 0, sizeof grad);
#else
    float stage[128][LEVELS + 1][WIDTH], state[129][WIDTH] = {{0}};
    float candidate[128][WIDTH], grad[129][WIDTH] = {{0}};
#endif
    double loss = 0;
    for (int k = 0; k < b->depth * PAIRS; ++k) {
        c[k] = cosf(p[ANGLE].w[k]);
        s[k] = sinf(p[ANGLE].w[k]);
    }
    for (int i = 0; i < WIDTH; ++i) keep[i] = logistic(p[RATE].w[i]);
    for (int t = 0; t < b->horizon; ++t) {
        for (int i = 0; i < WIDTH; ++i)
            stage[t][0][i] = p[EMB].w[x[t] * WIDTH + i] + b->feedback * state[t][i];
        for (int l = 0; l < b->depth; ++l) {
            int stride = 1 << (b->reverse ? LEVELS - 1 - l : l);
            float *in = stage[t][l], *out = stage[t][l + 1];
            int k = l * PAIRS;
            for (int i = 0; i < WIDTH; ++i) if (!(i & stride)) {
                int j = i + stride;
                out[i] = c[k] * in[i] - s[k] * in[j];
                out[j] = s[k] * in[i] + c[k] * in[j];
                ++k;
            }
        }
        float *v = stage[t][b->depth], *h = state[t + 1];
        for (int i = 0; i < WIDTH; ++i) {
            int j = (i + b->stride) % WIDTH;
            float z = v[i];
            if (b->linear) z += p[EDGE].w[i] * state[t][j];
            else if (v[j] > 0) z += p[EDGE].w[i] * v[j] * state[t][j];
            if (b->second) z += p[SECOND].w[i] * state[t][(i + b->second) % WIDTH];
            candidate[t][i] = b->activation == 1 ? z / (1 + fabsf(z)) :
                              b->activation == 2 ? fmaxf(-1, fminf(1, z)) : tanhf(z);
            h[i] = keep[i] * state[t][i] + (1 - keep[i]) * candidate[t][i];
        }
        if (last) {
            if (t + 1 == b->horizon) memcpy(last, h, WIDTH * sizeof(float));
            continue;
        }
        int node = 0;
        for (int bit = 7; bit >= 0; --bit) {
            int target = (x[t + 1] >> bit) & 1;
            int base = node * WIDTH;
            float z = p[BIAS].w[node];
            for (int i = 0; i < WIDTH; ++i) z += h[i] * p[HEAD].w[base + i];
            loss += fmaxf(0, z) - target * z + log1p(exp(-fabs(z)));
            if (train) {
                float d = (logistic(z) - target) / b->horizon;
                p[BIAS].g[node] += d;
                for (int i = 0; i < WIDTH; ++i) {
                    p[HEAD].g[base + i] += d * h[i];
                    grad[t + 1][i] += d * p[HEAD].w[base + i];
                }
            }
            node = 2 * node + 1 + target;
        }
    }
    if (!train) return loss / b->horizon;
    for (int t = b->horizon - 1; t >= 0; --t) {
        float dv[WIDTH] = {0}, *v = stage[t][b->depth];
        for (int i = 0; i < WIDTH; ++i) {
            int j = (i + b->stride) % WIDTH;
            float d = grad[t + 1][i], a = candidate[t][i];
            p[RATE].g[i] += d * (state[t][i] - a) * keep[i] * (1 - keep[i]);
            grad[t][i] += d * keep[i];
            float slope = b->activation == 1 ? (1 - fabsf(a)) * (1 - fabsf(a)) :
                          b->activation == 2 ? (float)(fabsf(a) < 1) : 1 - a * a;
            float dz = d * (1 - keep[i]) * slope;
            if (b->second) {
                int k = (i + b->second) % WIDTH;
                p[SECOND].g[i] += dz * state[t][k];
                grad[t][k] += dz * p[SECOND].w[i];
            }
            dv[i] += dz;
            if (b->linear) {
                p[EDGE].g[i] += dz * state[t][j];
                grad[t][j] += dz * p[EDGE].w[i];
            } else if (v[j] > 0) {
                p[EDGE].g[i] += dz * v[j] * state[t][j];
                dv[j] += dz * p[EDGE].w[i] * state[t][j];
                grad[t][j] += dz * p[EDGE].w[i] * v[j];
            }
        }
        for (int l = b->depth - 1; l >= 0; --l) {
            int stride = 1 << (b->reverse ? LEVELS - 1 - l : l);
            float *out = stage[t][l + 1];
            int k = l * PAIRS;
            for (int i = 0; i < WIDTH; ++i) if (!(i & stride)) {
                int j = i + stride;
                float u = dv[i], w = dv[j];
                p[ANGLE].g[k] += w * out[i] - u * out[j];
                dv[i] = c[k] * u + s[k] * w;
                dv[j] = c[k] * w - s[k] * u;
                ++k;
            }
        }
        for (int i = 0; i < WIDTH; ++i) {
            p[EMB].g[x[t] * WIDTH + i] += dv[i];
            grad[t][i] += b->feedback * dv[i];
        }
    }
    return loss / b->horizon;
}

static double fly_sequence(Model *m, const Token *x, int train)
{
    return fly_pass(m, x, train, NULL);
}

// Recompute a sliding context for short qualitative samples.
static void sample_bytes(Butterfly *b, const char *prompt, long seed)
{
    Token history[128];
    int n = 0, limit = b->horizon;
    Rng rng;
    rng_seed(&rng, seed);
    for (const unsigned char *p = (const unsigned char *)prompt; *p; ++p) {
        if (n == limit) {
            --n;
            memmove(history, history + 1, n * sizeof(Token));
        }
        history[n++] = *p;
    }
    printf("\n[%s]", prompt);
    for (int t = 0; t < 180; ++t) {
        float h[WIDTH];
        b->horizon = n;
        fly_pass(&b->adam, history, 0, h);
        int node = 0;
        for (int bit = 7; bit >= 0; --bit) {
            float z = b->group[BIAS].w[node];
            for (int i = 0; i < WIDTH; ++i)
                z += h[i] * b->group[HEAD].w[node * WIDTH + i];
            node = 2 * node + 1 + (rng_unit(&rng) < logistic(z / .8f));
        }
        int value = node - 255;
        if (n == limit) {
            --n;
            memmove(history, history + 1, n * sizeof(Token));
        }
        history[n++] = value;
        if (value == 10 || (value >= 32 && value <= 126)) putchar(value);
        else printf("\\x%02x", value);
    }
    b->horizon = limit;
    putchar(10);
}
