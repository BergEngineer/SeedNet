#include "benchmark_data.h"
#include <cstdio>
int main(){unsigned all=0;for(auto&m:bench_models){unsigned n=0,c=0;for(unsigned i=0;i<m.samples;i++){int32_t y[MAX_OUTPUTS];m.fn(m.input+i*m.stride,y);bool same=true;unsigned best=0;for(unsigned j=0;j<m.outputs;j++){if(y[j]!=m.ref[i*m.outputs+j])same=false;if(y[j]>y[best])best=j;}n+=same;c+=best==m.labels[i];}printf("%s exact=%u/%u correct=%u\n",m.name,n,m.samples,c);if(n!=m.samples)return 1;all+=n;}printf("PASS %u exact host samples\n",all);}
