#include "benchmark_data.h"
#include "relu32.h"
#include <initializer_list>
#include <cstdio>
#include <climits>
static int8_t oldrelu(int32_t x){if(x<=0)return 0;int64_t q=((int64_t)x*14136+8388608)>>24;return q>127?127:(int8_t)q;}
int main(){
for(int32_t x=-1;x<=150138;x++)if(sn_relu32(x)!=oldrelu(x))return 1;
for(int32_t x:{INT_MIN,INT_MAX})if(sn_relu32(x)!=oldrelu(x))return 2;
uint32_t r=1;alignas(16) int8_t x[192];int32_t expected[6],actual[6];
for(unsigned trial=0;trial<4096;trial++){
 for(unsigned i=0;i<192;i++){r=r*1664525u+1013904223u;x[i]=(int8_t)(r>>24);}
 if(trial==0)for(auto &a:x)a=INT8_MIN;if(trial==1)for(auto &a:x)a=INT8_MAX;
 seednet_fast_predict(x,expected);
 for(unsigned m=10;m<BENCH_MODELS;m++){bench_models[m].fn(x,actual);for(unsigned j=0;j<6;j++)if(actual[j]!=expected[j]){printf("Mismatch %s trial %u\n",bench_models[m].name,trial);return 3;}}
}
printf("150140 clamp boundary inputs + 20480 randomized/extreme sample comparisons exact\n");
}
