#include "../benchmark_data.h"
#include <stdio.h>
int main(){for(unsigned i=0;i<BENCH_MODELS;i++){unsigned exact=0,correct=0;for(unsigned n=0;n<BENCH_SAMPLES;n++){int32_t out[BENCH_OUTPUTS];bench_models[i].fn(bench_samples[n],out);bool same=true;unsigned best=0;for(unsigned j=0;j<BENCH_OUTPUTS;j++){same&=out[j]==bench_models[i].ref[n][j];if(out[j]>out[best])best=j;}exact+=same;correct+=best==bench_labels[n];}printf("%s,%u/%u exact,%u correct\n",bench_models[i].name,exact,BENCH_SAMPLES,correct);if(exact!=BENCH_SAMPLES)return 1;}return 0;}
