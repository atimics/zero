// Share the production transformer, Adam, byte loader and RNG without changing its CLI.
#define main literary_cli
#include "../../literary_lm.c"
#undef main

enum { WINDOW = 32, WIDTH = 32, BLOCKS = 128, HOLD = WINDOW * BLOCKS + 1 };

static double baseline(Model *m, const Token *x, int train)
{
    double loss = model_forward(m, x, x + 1, 0, NULL);
    if (train) model_backward(m, x, x + 1);
    return loss;
}

typedef double (*Sequence)(Model *, const Token *, int);

static double score(Model *m, Sequence sequence, const Token *data)
{
    double total = 0;
    for (int i = 0; i < BLOCKS; ++i)
        total += sequence(m, data + i * WINDOW, 0);
    return total / BLOCKS / log(2.0);
}

static void run(Model *m, Sequence sequence, const Corpus *data, long steps, long seed)
{
    Rng windows;
    rng_seed(&windows, seed + 1000000ULL);
    size_t train_size = data->length - 2 * HOLD;
    double start = wall_seconds();
    for (long step = 1; step <= steps; ++step) {
        size_t offset = rng_next(&windows) % (train_size - WINDOW);
        model_zero_grad(m);
        if (!isfinite(sequence(m, data->data + offset, 1))) fail("nonfinite loss");
        optimizer_update(m, step, .003f, 0, 1, 1);
    }
    double seconds = wall_seconds() - start;
    double valid = score(m, sequence, data->data + train_size);
    start = wall_seconds();
    double test = score(m, sequence, data->data + train_size + HOLD);
    double elapsed = wall_seconds() - start;
    if (!isfinite(valid + test)) fail("nonfinite score");
    printf("params=%zu train_s=%.6f valid_bpb=%.6f test_bpb=%.6f score_s=%.6f\n",
           model_parameter_total(m), seconds, valid, test, elapsed);
}

int main(int argc, char **argv)
{
    if (argc != 4) fail("bench CORPUS STEPS SEED");
    long steps = parse_long(argv[2], "steps"), seed = parse_long(argv[3], "seed");
    if (steps < 1 || steps > 10000000 || seed < 0) fail("invalid steps or seed");
    Corpus data = {0};
    corpus_add_file(&data, argv[1], 1);
    if (data.length <= 2 * HOLD + WINDOW) fail("corpus too short");
    Rng rng;
    rng_seed(&rng, seed);
    Model m = {0};
    Config cfg = {WINDOW, WIDTH, 2, 1, 64, 1, 256};
    model_create(&m, cfg, &rng);
    run(&m, baseline, &data, steps, seed);
    model_destroy(&m);
    corpus_destroy(&data);
    return 0;
}
