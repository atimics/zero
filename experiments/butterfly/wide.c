// Width-only scaling of the selected sparse cell. Compile with -DWIDTH=N.
#define main literary_cli
#include "../../literary_lm.c"
#undef main
#define ZERO_WIDE
enum { WINDOW = 128, HOLD = 4097 };
#include "butterfly.h"

_Static_assert(WIDTH > 12, "need two distinct neighbours");

#ifndef TOKEN_BITS
#define TOKEN_BITS 8
#endif
enum { ALPHABET = 1 << TOKEN_BITS };

// Adam on visited input and tree rows. Unvisited rows freeze, including moments.
static void rows(Butterfly *b, Model *active, Parameter *slices, Parameter **refs,
                 const Token *x)
{
    int seen[2][ALPHABET] = {{0}};
    for (int t = 0; t < WINDOW; ++t) {
        seen[EMB][x[t]] = 1;
        int node = 0;
        for (int bit = TOKEN_BITS - 1; bit >= 0; --bit) {
            seen[HEAD][node] = 1;
            node = 2 * node + 1 + ((x[t + 1] >> bit) & 1);
        }
    }
    int n = 0;
    for (int g = EMB; g <= HEAD; ++g) {
        Parameter p = b->group[g];
        for (int i = 0; i < ALPHABET; ++i) if (seen[g][i]) {
            int offset = i * WIDTH;
            slices[n] = (Parameter){p.name, WIDTH, 0, p.w + offset, p.g + offset,
                                    p.m + offset, p.v + offset};
            refs[n] = &slices[n];
            ++n;
        }
    }
    for (int g = BIAS; g < GROUPS; ++g) if (b->group[g].count) refs[n++] = b->group + g;
    active->parameter_count = n;
    active->parameters = refs;
}

static void weights(Butterfly *b, const char *path, int save)
{
    FILE *f = fopen(path, save ? "wb" : "rb");
    if (!f) fail("checkpoint open failed");
    for (int i = 0; i < GROUPS; ++i) {
        Parameter p = b->group[i];
        size_t n = save ? fwrite(p.w, sizeof(float), p.count, f)
                        : fread(p.w, sizeof(float), p.count, f);
        if (n != p.count) fail("checkpoint size or IO error");
    }
    if (!save && fgetc(f) != EOF) fail("wrong checkpoint width");
    if (fclose(f)) fail("checkpoint close failed");
}

#ifndef ZERO_DEEP
static double evaluate_wide(Butterfly *b, const Token *x)
{
    double total = 0;
    for (int i = 0; i < HOLD - 1; i += WINDOW)
        total += fly_sequence(&b->adam, x + i, 0);
    return total / 32 / log(2.);
}

int main(int argc, char **argv)
{
    if (argc < 4) fail("wide CORPUS STEPS WEIGHTS [PROMPT...] (0 steps loads weights)");
    long steps = parse_long(argv[2], "steps");
    if (steps < 0 || steps > 10000000) fail("invalid steps");
    Butterfly b;
    init_fly(&b, 0, 0, 301);
    expand_fly(&b, 3, 2, 128);
    b.stride = 12;
    b.feedback = 0;
    for (int i = 0; i < WIDTH; ++i) b.group[RATE].w[i] -= 2;
    for (size_t i = 0; i < b.group[HEAD].count; ++i)
        b.group[HEAD].w[i] *= sqrtf(32.f / WIDTH);
    Corpus data = {0};
    corpus_add_file(&data, argv[1], 1);
    if (data.length <= 2 * HOLD + WINDOW) fail("short corpus");
    size_t train = data.length - 2 * HOLD;
    Rng rng;
    rng_seed(&rng, 1000301);
    Model active = {0};
    Parameter slices[512], *refs[520];
    float lr = .003f * sqrtf(486.f / WIDTH);
    printf("width=%d params=%zu lr=%g\n", WIDTH, model_parameter_total(&b.adam), lr);
    double start = wall_seconds();
    if (!steps) weights(&b, argv[3], 0);
    for (long step = 1; step <= steps; ++step) {
        const Token *x = data.data + rng_next(&rng) % (train - WINDOW);
        rows(&b, &active, slices, refs, x);
        model_zero_grad(&active);
        double loss = fly_sequence(&b.adam, x, 1);
        if (!isfinite(loss)) fail("nonfinite training loss");
        optimizer_update(&active, step, lr, 0, 1, 1);
        if (step == 100 || step % 1000 == 0 || step == steps) {
            printf("step=%ld seconds=%.2f valid_bpb=%.6f\n", step, wall_seconds()-start,
                   evaluate_wide(&b, data.data + train));
            fflush(stdout);
        }
    }
    if (steps) weights(&b, argv[3], 1);
    printf("test_bpb=%.6f\n", evaluate_wide(&b, data.data + train + HOLD));
    for (int i = 4; i < argc; ++i) {
        if (!argv[i][0]) fail("empty prompt");
        sample_bytes(&b, argv[i], i + 8);
    }
    corpus_destroy(&data);
    free_fly(&b);
    return 0;
}
#endif
