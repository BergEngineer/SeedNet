/* SeedNet group-permutation integer inference; input/output must not alias. */
#ifndef SEEDNET_AFFINE_H
#define SEEDNET_AFFINE_H
#include <stdint.h>
static inline uint32_t sna_hash(uint32_t seed,uint32_t index) { uint32_t r=seed ^ ((index+1u)*UINT32_C(0x9e3779b9)); r^=r>>16; r*=UINT32_C(0x7feb352d); return r^(r>>15); }
static inline int32_t sna_get4(const uint8_t*p,unsigned i) { uint32_t v=(p[i>>1]>>(4*(i&1)))&15u; return (int32_t)(v^8u)-8; }
static inline int8_t sna_relu(int32_t x,int32_t m){ if(x<=0)return 0; int64_t q=((int64_t)x*m+INT64_C(8388608))>>24; return q>127?127:(int8_t)q; }
#define SEEDNET_INPUTS 64
#define SEEDNET_OUTPUTS 10
#define SEEDNET_MODEL_DATA_BYTES 1332
#define SEEDNET_ACTIVATION_BYTES 128
#define SEEDNET_TILE_SCRATCH_BYTES 384
#define SEEDNET_INPUT_SCALE 0.007874015748031496
#define SEEDNET_OUTPUT_SCALE 0.00053042325107394823
#if defined(__ARM_FEATURE_DSP) && defined(__ARMEL__) && (defined(__GNUC__) || defined(__clang__))
static inline int32_t sna_mac4(int32_t d,const int8_t*p,const int8_t*x){ uint32_t w,v,w0,w1,v0,v1; __builtin_memcpy(&w,p,4); __builtin_memcpy(&v,x,4);
 __asm__("sxtb16 %0, %1":"=r"(w0):"r"(w)); __asm__("sxtb16 %0, %1, ror #8":"=r"(w1):"r"(w));
 __asm__("sxtb16 %0, %1":"=r"(v0):"r"(v)); __asm__("sxtb16 %0, %1, ror #8":"=r"(v1):"r"(v));
 __asm__("smlad %0, %1, %2, %3":"=r"(d):"r"(w0),"r"(v0),"r"(d)); __asm__("smlad %0, %1, %2, %3":"=r"(d):"r"(w1),"r"(v1),"r"(d)); return d; }
static inline int32_t sna_mac4_packed(int32_t d,const uint8_t*p,const int8_t*x){ uint32_t u=(uint32_t)p[0]|((uint32_t)p[1]<<8),v,v0,v1;
 uint32_t w0=(u&15u)|((u&0x0f00u)<<8), w1=((u>>4)&15u)|((u&0xf000u)<<4);
 w0|=(w0&0x00080008u)*8190u; w1|=(w1&0x00080008u)*8190u; __builtin_memcpy(&v,x,4);
 __asm__("sxtb16 %0, %1":"=r"(v0):"r"(v)); __asm__("sxtb16 %0, %1, ror #8":"=r"(v1):"r"(v));
 __asm__("smlad %0, %1, %2, %3":"=r"(d):"r"(w0),"r"(v0),"r"(d)); __asm__("smlad %0, %1, %2, %3":"=r"(d):"r"(w1),"r"(v1),"r"(d)); return d; }
#endif
static inline int32_t sna_dot8(const int8_t*p,const int8_t*x,unsigned n){ int32_t d=0; unsigned a=0;
#if defined(__ARM_FEATURE_DSP) && defined(__ARMEL__) && (defined(__GNUC__) || defined(__clang__))
 for(;a+4<=n;a+=4)d=sna_mac4(d,p+a,x+a);
#endif
 for(;a<n;a++) { d+=(int32_t)p[a]*x[a]; } return d; }
static inline int32_t sna_dot4(const uint8_t*p,unsigned base,const int8_t*x,unsigned n){ int32_t d=0; unsigned a=0; if((base&1u)&&n){ d=sna_get4(p,base)*x[0]; a=1; }
#if defined(__ARM_FEATURE_DSP) && defined(__ARMEL__) && (defined(__GNUC__) || defined(__clang__))
 for(;a+4<=n;a+=4)d=sna_mac4_packed(d,p+((base+a)>>1),x+a);
#endif
 for(;a+2<=n;a+=2){ uint32_t u=p[(base+a)>>1]; d+=((int32_t)((u&15u)^8u)-8)*x[a]+((int32_t)((u>>4)^8u)-8)*x[a+1]; }
 for(;a<n;a++) { d+=sna_get4(p,base+a)*x[a]; } return d; }
static const uint8_t sna_p0[] = {18,208,30,65,255,239,254,68,15,255,239,13,14,239,19,15,32,241,241,224,65,15,192,222,112,19,33,2,18,242,223,4,31,17,66,51,32,19,18,51,240,239,16,0,18,12,51,193,2,254,239,47,31,193,44,68,210,44,244,94,240,16,0,33,192,63,208,29,18,225,30,239,238,224,14,63,30,18,65,63,1,15,19,0,47,240,51,225,207,241,239,0,240,14,15,32,62,226,225,32,61,48,240,14,17,48,18,32,241,51,50,79,255,205,79,198,226,252,18,209,206,15,65,243,17,64,14,50,47,37,45,225,33,52,46,177,31,239,51,49,240,192,63,36,255,224,208,15,15,16,239,242,50,195,13,33,241,225,14,49,1,0,190,189,50,70,208,221,240,253,1,238,192,241,255,239,254,16,17,253,255,16,223,30,32,1,32,36,64,65,18,47,240,255,63,15,1,238,32,1,15,222,222,255,0,16,225,206,1,237,62,223,208,27,243,239,14,254,255,255,15,236,31,1,0,30,36,64,177,237,35,51,29,225,47,254,66,2,237,210,50,30,241,12,225,1,225,236,1,31,240,221,241,15,18,254,34,226,17,1,50,4,238,0,2,31,239,79,225,240,16,48,65,19,47,18,0,240,32,18,1,224,240,208,17,1,241,225,241,78,195,46,1,16,255,14,34,14,17,242,15,222,34,14,32,19,34,1,0,35,242,223,243,47,241,227,19,225,30,2,17,53,64,225,62,53,51,240,225,49,31,1,0,222,16,15,253,30,17,238,15,68,208,222,30,17,16,1,14,18,65,2,209,254,208,252,208,238,31,240,253,49,51,227,18,15,21,207,0,221,206,30,237,254,222,62,17,16,60,17,228,206,46,18,193,15,237,28,47,190,238,76,176,95,208,63,0,1,253,81,0,15,221,253,14,1,223,239,224,237,208,224,207,239,239,221,17,35,37,111,50,51,18,33,226,47,238,12,4,19,48,243,242,29,17,14,0,255,31,195,241,17,31,32,33,224,31,85,14,51,65,194,34,3,49,226,45,223,45,146,255,239,237,206,49,17,32,195,35,47,17,226,15,240,46,243,33,51,32,194,240,2,2,253,17,68,3,30,15,209,251,255,18,224,0,240,47,242,31,30,61,4,16,2,44,241,221,226,255,16,32,254};
static const int32_t sna_b0[] = {198,-305,71,94,10,-57,20,108,-41,325,185,59,-5,301,126,-12,419,26,177,89,220,-318,471,-249,188,87,-156,-145,73,127,39,42,61,110,81,352,60,18,423,319,-34,50,134,243,-6,-207,36,-50,-116,43,249,76,-23,-127,-35,-88,-25,166,275,358,114,-66,169,81,34,389,-248,-71,325,43,198,87,-59,-39,4,46,349,78,3,157,0,-70,209,152,269,148,-201,101,-12,41,135,-161,99,127,-74,62,55,71,-75,154,37,23,7,-29,-26,227,-93,209,-114,192,72,158,330,31,-28,62,-84,131,127,27,361,335,79,-27,25,291,125,62};
static const int8_t sna_p1[] = {22,33,8,37,16,-14,18,-45,64,28,-63,-34,-89,-2,74,12,40,-48,12,12,-42,-9,-1,-7,-76,27,15,-43,20,28,58,-56,-22,-14,-21,-2,-94,20,-85,27,-12,-25,24,68,83,-23,112,-50,67,-12,-26,-14,62,-20,6,51,40,45,-3,-11,50,8,-16,-77,-35,-61,-57,-70,-6,17,-1,23,-6,23,44,28,70,-27,-45,-65,35,-6,0,-8,-3,-35,4,13,-29,21,37,7,105,-82,50,11,34,-32,-46,23,-54,68,12,-92,19,57,47,46,12,72,17,-1,-42,33,76,-49,41,-11,-21,-24,-37,-23,-7,51,-42,40,-72,-20,79,49,56,-55,10,-31,-71,-52,-28,53,63,-35,77,2,5,-43,-69,-27,29,64,-57,40,-30,93,104,-20,45,43,-22,68,-29,-74,-56,38,78,37,2,50,48,-33,-40,-80,-23,-71,117,43,29,-76,-54,17,-45,37,-9,-34,-55,-63,-109,68,22,3,77,-13,-26,-6,31,-6,26,26,-43,63,24,-35,-36,-11,-34,28,72,52,33,-102,78,38,105,-13,-37,80,-25,14,-25,-8,-12,-41,-56,55,-45,-29,7,17,-33,-42,-42,57,94,54,-1,77,58,31,127,-9,36,23,29,13,-35,-58,-63,-10,16,-3,26,-28,22,14,-41,-38,-51,-31};
static const int32_t sna_b1[] = {-56,-145,37,197,171,-9,22,77,-141,-92};
static inline void seednet_predict_int8(const int8_t *input,int32_t *output){
 int8_t h0[128];
 {
 int32_t accum[32], dots[64];
 for(unsigned start=0;start<128;start+=32){
  unsigned count=(128-start<32)?128-start:32;
  for(unsigned j=0;j<count;j++)accum[j]=sna_b0[start+j];
  for(unsigned k=0;k<4;k++){ unsigned width=(64-k*16<16)?64-k*16:16;
   for(unsigned t=0;t<64;t++)dots[t]=sna_dot4(sna_p0,t*16,input+k*16,width);
   for(unsigned g=0;g<count;g+=32){ unsigned lanes=(count-g<32)?count-g:32;
    { uint32_t index=(((start+g)/32)*4+k)*1+0;
     uint32_t r=sna_hash(UINT32_C(574671950),index),signs=sna_hash(UINT32_C(2270242301),index);
     unsigned step=(r>>16)|1u, code=r&63u;
     for(unsigned a=0;a<lanes;a++){ int32_t d=dots[code]; accum[g+a]+=(signs&1u)?-d:d; code=(code+step)&63u; signs>>=1; } }
   }
  }
  for(unsigned j=0;j<count;j++){ int32_t acc=accum[j]; h0[start+j]=sna_relu(acc,INT32_C(387401)); }
 }
 }
 {
 int32_t accum[10], dots[16];
 for(unsigned start=0;start<10;start+=10){
  unsigned count=(10-start<10)?10-start:10;
  for(unsigned j=0;j<count;j++)accum[j]=sna_b1[start+j];
  for(unsigned k=0;k<8;k++){ unsigned width=(128-k*16<16)?128-k*16:16;
   for(unsigned t=0;t<16;t++)dots[t]=sna_dot8(sna_p1+(t*16),h0+k*16,width);
   for(unsigned g=0;g<count;g+=32){ unsigned lanes=(count-g<32)?count-g:32;
    { uint32_t index=(((start+g)/32)*8+k)*1+0;
     uint32_t r=sna_hash(UINT32_C(552204816),index),signs=sna_hash(UINT32_C(2247627683),index);
     unsigned step=(r>>16)|1u, code=r&15u;
     for(unsigned a=0;a<lanes;a++){ int32_t d=dots[code]; accum[g+a]+=(signs&1u)?-d:d; code=(code+step)&15u; signs>>=1; } }
   }
  }
  for(unsigned j=0;j<count;j++){ int32_t acc=accum[j]; output[start+j]=acc; }
 }
 }
}
#endif
