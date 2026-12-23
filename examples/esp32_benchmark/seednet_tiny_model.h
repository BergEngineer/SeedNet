/* SeedNet group-permutation integer inference; input/output must not alias. */
#ifndef SEEDNET_AFFINE_H
#define SEEDNET_AFFINE_H
#include <stdint.h>
static inline uint32_t sna_hash(uint32_t seed,uint32_t index) { uint32_t r=seed ^ ((index+1u)*UINT32_C(0x9e3779b9)); r^=r>>16; r*=UINT32_C(0x7feb352d); return r^(r>>15); }
static inline int32_t sna_get4(const uint8_t*p,unsigned i) { uint32_t v=(p[i>>1]>>(4*(i&1)))&15u; return (int32_t)(v^8u)-8; }
#define SEEDNET_INPUT_QMAX 127
static inline int8_t sna_relu(int32_t x,int32_t m){ if(x<=0)return 0; int64_t q=((int64_t)x*m+INT64_C(8388608))>>24; return q>SEEDNET_INPUT_QMAX?SEEDNET_INPUT_QMAX:(int8_t)q; }
#define SEEDNET_INPUTS 192
#define SEEDNET_OUTPUTS 6
#define SEEDNET_MODEL_DATA_BYTES 1184
#define SEEDNET_ACTIVATION_BYTES 16
#define SEEDNET_TILE_SCRATCH_BYTES 16
#define SEEDNET_INPUT_SCALE 0.0072829821917015734
#define SEEDNET_OUTPUT_SCALE 0.032441716762474392
static inline int32_t sna_dot8(const int8_t*p,const int8_t*x,unsigned n){ int32_t d=0; unsigned a=0;
 for(;a<n;a++) { d+=(int32_t)p[a]*x[a]; } return d; }
static inline int32_t sna_dot4(const uint8_t*p,unsigned base,const int8_t*x,unsigned n){ int32_t d=0; unsigned a=0; if((base&1u)&&n){ d=sna_get4(p,base)*x[0]; a=1; }
 for(;a+2<=n;a+=2){ uint32_t u=p[(base+a)>>1]; d+=((int32_t)((u&15u)^8u)-8)*x[a]+((int32_t)((u>>4)^8u)-8)*x[a+1]; }
 for(;a<n;a++) { d+=sna_get4(p,base+a)*x[a]; } return d; }
static const uint8_t sna_p0[] = {17,17,0,0,0,15,15,1,0,1,0,16,16,17,17,0,50,51,18,34,51,49,18,17,49,51,52,68,85,84,52,19,253,31,1,240,15,224,240,240,240,17,255,13,18,240,31,254,255,15,0,0,17,1,17,240,255,238,254,0,0,1,16,255,255,254,32,35,68,19,240,254,0,15,1,17,33,34,2,32,223,240,238,14,33,67,53,241,186,187,203,30,48,66,37,18,0,0,240,255,0,255,255,15,0,240,15,0,240,255,240,238,255,254,32,240,32,34,34,116,101,117,69,36,17,18,16,240,254,240,255,14,31,0,221,205,254,15,33,3,18,240,239,219,2,254,221,252,2,66,18,37,34,241,221,46,16,53,208,160,254,16,1,0,14,1,255,254,31,0,1,0,237,223,14,17,240,238,33,0,49,34,69,103,36,17,35,51,35,51,16,240,240,239,238,254,47,49,51,17,255,223,255,254,0,34,17,0,20,2,15,237,204,254,34,101,52,242,204,219,220,14,50,52,254,254,15,16,3,240,255,15,47,17,34,2,226,0,255,1,240,221,221,234,191,253,1,240,240,47,33,33,49,68,69,3};
static const int32_t sna_b0[] = {108,47,671,-41,-83,-198,154,331,148,-182,-261,167,-104,50,110,-101,-369,8,188,-55,298,-88,731,83,-252,784,127,-52,285,963,34,120,-42,-1,374,-2,-104,-13,0,-84,-37,98,-227,-87,19,86,0,-69,-109,353,343,-206,-4,-33,-49,-84,8,-12,-194,-26,-50,-18,-60,284,-88,-44,156,2,151,-121,-168,-259,113,-283,72,-31,-16,-75,-134,-18,592,-202,145,-21,-87,-85,-196,11,-580,52,368,-79,-176,-45,164,-13,-37,-181,43,-32,-78,281,154,-16,-30,-43,-26,209,30,407,-10,-37,-125,98,-69,14,-55,467,220,-43,-439,-10,-46,-23,-61,28,-19,-11};
static const uint8_t sna_p1[] = {238,209,222,240,224,224,1,16,1,13,0,30,15,225,47,16,48,33,32,16,0,16,16,240,224,241,16,16,16,17,44,16,240,240,0,31,240,16,31,240,1,31,0,16,30,2,1,32,241,192,226,32,15,2,209,193,15,0,255,223,63,44,0,17,17,254,34,239,16,18,241,255,241,17,15,254,193,31,208,255,32,46,32,48,241,48,240,16,16,0,33,63,32,32,51,240,16,46,15,240,31,32,16,0,30,31,32,240,17,14,16,16,32,31,0,46,16,243,0,34,1,240,32,17,17,34,32,18,17,31,32,240,31,0,15,15,15,3,0,240,16,16,0,0,241,240,255,224,0,240,1,240,225,254,242,240,241,240,224,224,0,224,16,14,48,16,0,0,47,16,31,0,15,15,31,16,241,64,0,17,240,0,0,48,209,241,224,64,1,243,15,16,0,16,1,0,255,31,0,0,30,29,15,15,223,16,238,240,191,190,253,208,15,224,31,16,237,13,254,238,255,193,196,0,33,225,223,223,241,224,224,15,253,222,15,0,240,13,239,224,12,0,30,159,30,10,14,28,30,0,237,30,241,144,17,204,255,0,224,17,225,13,14,209,16,11,31,15,0,255,241,241,192,176,238,207,0,208,0,241,239,15,208,223,224,209,223,240,240,240,240,240,224,176,240,0,208,191,208,0,15,0,14,176,15,224,14,159,208,11,0,221,15,0,16,223,176,174,221,220,0,1,1,14,1,31,225,30,224,16,240,18,33,16,33,14,255,241,240,0,208,240,224,0,16,17,240,1,255,224,224,0,0,31,1,17,15,0,0,240,1,2,0,0,1,241,1,1,0,224,16,242,0,224,0,0,0,223,16,1,240,255,0,255};
static const int32_t sna_b1[] = {-1,-10,-2,7,2,8};
#define SEEDNET_ROUTE_SCALAR_BYTES 32
static inline void seednet_predict_int8(const int8_t *input,int32_t *output){
 int8_t chunk[16];
 for(unsigned c=0;c<6;c++)output[c]=sna_b1[c];
 {
 int16_t table[2][4];
 for(unsigned k=0;k<2;k++){ unsigned width=(192-k*128<128)?192-k*128:128;
  for(unsigned t=0;t<4;t++)table[k][t]=(int16_t)sna_dot4(sna_p0,t*128,input+k*128,width); }
 for(unsigned g=0;g<128;g+=32){ unsigned lanes=(128-g<32)?128-g:32;
  uint32_t index0=((g/32)*2+0)*2+0;
  uint32_t r0=sna_hash(UINT32_C(574671950),index0), signs0=sna_hash(UINT32_C(2270242301),index0);
  uint32_t index1=((g/32)*2+0)*2+1;
  uint32_t r1=sna_hash(UINT32_C(574671950),index1), signs1=sna_hash(UINT32_C(2270242301),index1);
  uint32_t index2=((g/32)*2+1)*2+0;
  uint32_t r2=sna_hash(UINT32_C(574671950),index2), signs2=sna_hash(UINT32_C(2270242301),index2);
  uint32_t index3=((g/32)*2+1)*2+1;
  uint32_t r3=sna_hash(UINT32_C(574671950),index3), signs3=sna_hash(UINT32_C(2270242301),index3);
  for(unsigned a=0;a<lanes;a++){ int32_t acc=sna_b0[g+a];
   { unsigned code=(((r0>>16)|1u)*a+r0)&3u; int32_t d=table[0][code]; acc+=((signs0>>a)&1u)?-d:d; }
   { unsigned code=(((r1>>16)|1u)*a+r1)&3u; int32_t d=table[0][code]; acc+=((signs1>>a)&1u)?-d:d; }
   { unsigned code=(((r2>>16)|1u)*a+r2)&3u; int32_t d=table[1][code]; acc+=((signs2>>a)&1u)?-d:d; }
   { unsigned code=(((r3>>16)|1u)*a+r3)&3u; int32_t d=table[1][code]; acc+=((signs3>>a)&1u)?-d:d; }
   unsigned slot=a%16; chunk[slot]=sna_relu(acc,INT32_C(254261));
   if(slot==15 || a+1==lanes){ unsigned start=g+a-slot, width=slot+1;
    for(unsigned c=0;c<6;c++)output[c]+=sna_dot4(sna_p1,c*128+start,chunk,width); }
  }
 }
 }
}
#endif
