// Score dramatic lines with the frozen ZERO literary checkpoint.
#define main literary_cli
#include "../../literary_infer.c"
#undef main

double likelihood(const char *prefix, const char *line) {
    lm_reset();
    lm_feed('\n');
    for (; *prefix; ++prefix) lm_feed((unsigned char)*prefix);
    double sum=0;
    int len=0;
    for (; *line; ++line) {
        int c=(unsigned char)*line;
        if (c >= (int)config.vocab) return -INFINITY;
        double peak=logits[0], z=0;
        for(unsigned j=1;j<config.vocab;j++) peak=fmax(peak,logits[j]);
        for(unsigned j=0;j<config.vocab;j++) z+=exp(logits[j]-peak);
        sum+=logits[c]-peak-log(z);
        lm_feed(c);
        len++;
    }
    return sum/(len?len:1);
}
