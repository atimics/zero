// Share the production transformer, Adam, byte loader and RNG without changing its CLI.
#define main literary_cli
#include "../../literary_lm.c"
#undef main

enum { WINDOW = 32, WIDTH = 32, BLOCKS = 128, HOLD = WINDOW * BLOCKS + 1 };

#include "butterfly.h"

static double baseline(Model *m, const Token *x, int train)
{
    double loss = model_forward(m, x, x + 1, 0, NULL);
    if (train) model_backward(m, x, x + 1);
    return loss;
}

typedef double (*Sequence)(Model *, const Token *, int);

static double batch128(Model *m, const Token *data, int train)
{
    int length = ((Butterfly *)m)->horizon;
    double loss = 0;
    for (int t = 0; t < 128; t += length) loss += fly_sequence(m, data + t, train);
    return loss * length / 128;
}

static double score(Model *m, Sequence sequence, const Token *data)
{
    double total = 0;
    int batch = sequence == batch128 ? 128 : WINDOW;
    for (int i = 0; i < HOLD - 1; i += batch)
        total += sequence(m, data + i, 0);
    return total / ((HOLD - 1) / batch) / log(2.0);
}

static double run(Model *m, Sequence sequence, const Corpus *data, long steps, long seed)
{
    Rng windows;
    rng_seed(&windows, seed + 1000000ULL);
    size_t train_size = data->length - 2 * HOLD;
    int batch = sequence == batch128 ? 128 : WINDOW;
    float scale = sequence == batch128 ? ((Butterfly *)m)->horizon / 128.f : 1.f;
    double start = wall_seconds();
    for (long step = 1; step <= steps; ++step) {
        size_t offset = rng_next(&windows) % (train_size - batch);
        model_zero_grad(m);
        if (!isfinite(sequence(m, data->data + offset, 1))) fail("nonfinite loss");
        optimizer_update(m, step, .003f, 0, 1, scale);
    }
    double seconds = wall_seconds() - start;
    double valid = score(m, sequence, data->data + train_size);
    if (!isfinite(valid)) fail("nonfinite score");
    printf("params=%zu train_s=%.6f valid_bpb=%.6f ",
           model_parameter_total(m), seconds, valid);
    return valid;
}

static void report(Model *m, Sequence seq, const Corpus *data, const char *label)
{
    double start = wall_seconds();
    double test = score(m, seq, data->data + data->length - HOLD);
    double seconds = wall_seconds() - start;
    if (!isfinite(test)) fail("nonfinite test score");
    printf("%s test_bpb=%.6f score_s=%.6f\n", label, test, seconds);
}

static void check_gradients(int linear, int activation)
{
    Token x[WINDOW + 1];
    for (int i = 0; i <= WINDOW; ++i) x[i] = (i * 71) % 256;
    Butterfly b;
    init_fly(&b, LEVELS, 1, 42);
    if (linear) {
        b.linear = 1;
        b.stride = 7;
        b.feedback = .75f;
    }
    expand_fly(&b, activation ? 13 : 0, activation, WINDOW);
    fly_sequence(&b.adam, x, 1);
    for (int i = 0; i < GROUPS; ++i) {
        Parameter *p = b.group + i;
        if (!p->count) continue;
        size_t k = 0;
        for (size_t j = 1; j < p->count; ++j)
            if (fabs(p->g[j]) > fabs(p->g[k])) k = j;
        float w = p->w[k], eps = .001f;
        p->w[k] = w + eps;
        double plus = fly_sequence(&b.adam, x, 0);
        p->w[k] = w - eps;
        double minus = fly_sequence(&b.adam, x, 0);
        p->w[k] = w;
        double numeric = (plus - minus) / (2 * eps);
        printf("%s analytic=%g numerical=%g\n", p->name, p->g[k], numeric);
        if (!isfinite(numeric + p->g[k]) || p->g[k] == 0 ||
            fabs(numeric - p->g[k]) > .00001 + .01 * fabs(numeric))
            fail("gradient mismatch");
    }
    free_fly(&b);
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1], "--check")) {
        check_gradients(0, 0);
        check_gradients(1, 0);
        check_gradients(0, 1);
        check_gradients(1, 2);
        return 0;
    }
    int sample = argc >= 13 && !strcmp(argv[1], "--sample");
    if (sample || ((argc == 9 || argc == 12) && (!strcmp(argv[1], "--fit") || !strcmp(argv[1], "--confirm")))) {
        long steps = parse_long(argv[3], "steps"), seed = parse_long(argv[4], "seed");
        long stride = parse_long(argv[5], "stride"), linear = parse_long(argv[6], "linear");
        long feedback = parse_long(argv[7], "feedback"), shift = parse_long(argv[8], "shift");
        if (steps < 1 || steps > 10000000 || seed < 0 || stride < 1 || stride >= WIDTH ||
            linear < 0 || linear > 1 || feedback < 0 || feedback > 4 || shift < -2 || shift > 2)
            fail("invalid genome or budget");
        Corpus data = {0};
        corpus_add_file(&data, argv[2], 1);
        if (data.length <= 2 * HOLD + WINDOW) fail("corpus too short");
        Butterfly b;
        init_fly(&b, 0, 0, seed);
        b.stride = (int)stride;
        b.linear = (int)linear;
        b.feedback = feedback * .25f;
        for (int i = 0; i < WIDTH; ++i) b.group[RATE].w[i] += shift;
        Sequence seq = fly_sequence;
        if (argc >= 12) {
            long second = parse_long(argv[9], "second");
            long activation = parse_long(argv[10], "activation");
            long horizon = parse_long(argv[11], "horizon");
            if (second < 0 || second >= WIDTH || second == stride ||
                activation < 0 || activation > 2 || data.length <= 2 * HOLD + 128 ||
                (horizon != 32 && horizon != 64 && horizon != 128)) fail("invalid expansion");
            expand_fly(&b, second, activation, horizon);
            seq = batch128;
        }
        run(&b.adam, seq, &data, steps, seed);
        if (!strcmp(argv[1], "--confirm")) report(&b.adam, seq, &data, "fixed");
        else puts("");
        if (sample) for (int i = 12; i < argc; ++i) {
            if (!argv[i][0]) fail("empty prompt");
            sample_bytes(&b, argv[i], i);
        }
        free_fly(&b);
        corpus_destroy(&data);
        return 0;
    }
    if (argc != 4 && argc != 5) fail("bench CORPUS STEPS SEED [ID]");
    long id = argc == 5 ? parse_long(argv[4], "id") : -2;
    if (argc == 5 && (id < -1 || id > 4)) fail("expected -1 through 4");
    long steps = parse_long(argv[2], "steps"), seed = parse_long(argv[3], "seed");
    if (steps < 1 || steps > 10000000 || seed < 0) fail("invalid steps or seed");
    Corpus data = {0};
    corpus_add_file(&data, argv[1], 1);
    if (data.length <= 2 * HOLD + WINDOW) fail("corpus too short");
    printf("seed=%ld steps=%ld bytes=%ld\n", seed, steps, steps * WINDOW);
    if (id < 0) {
        Rng rng;
        rng_seed(&rng, seed);
        Model m = {0};
        Config cfg = {WINDOW, WIDTH, 2, 1, 64, 1, 256};
        model_create(&m, cfg, &rng);
        run(&m, baseline, &data, steps, seed);
        report(&m, baseline, &data, "transformer");
        model_destroy(&m);
    }
    if (id == -1) {
        corpus_destroy(&data);
        return 0;
    }
    // Charge .001 bits/byte per 16 pair rotations. Select without test scores.
    Butterfly pool[5];
    int winner = 1;
    double best = INFINITY;
    for (int i = 0; i < 5; ++i) {
        if (id >= 0 && i != id) continue;
        int depth = i == 0 ? 0 : i <= 2 ? 2 : LEVELS;
        init_fly(&pool[i], depth, i && !(i % 2), seed);
        printf("id=%d depth=%d reverse=%d ", i, depth, pool[i].reverse);
        double valid = run(&pool[i].adam, fly_sequence, &data, steps, seed);
        double objective = valid + .001 * depth;
        printf("objective=%.6f\n", objective);
        if (id >= 0) {
            report(&pool[i].adam, fly_sequence, &data, "fixed");
            free_fly(&pool[i]);
            corpus_destroy(&data);
            return 0;
        }
        if (i && objective < best) {
            winner = i;
            best = objective;
        }
    }
    report(&pool[0].adam, fly_sequence, &data, "no_rotation");
    printf("id=%d ", winner);
    report(&pool[winner].adam, fly_sequence, &data, "selected");
    for (int i = 0; i < 5; ++i) free_fly(&pool[i]);
    corpus_destroy(&data);
    return 0;
}
