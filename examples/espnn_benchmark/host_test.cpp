#include "benchmark_data.h"
#include <cstdio>
int main(){for(const auto&m:bench_models){unsigned n=0,c=0;for(unsigned i=0;i<BENCH_SAMPLES;i++){int32_t y[6];m.fn(bench_samples[i],y);bool same=true;unsigned best=0;for(unsigned j=0;j<6;j++){if(y[j]!=m.ref[i][j])same=false;if(y[j]>y[best])best=j;}n+=same;c+=best==bench_labels[i];}printf("%s exact=%u/192 correct=%u\n",m.name,n,c);if(n!=192)return 1;}return 0;}
