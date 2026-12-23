#!/usr/bin/env python3
"""Generate a reproducible ESP32-S3 benchmark against pinned ESP-NN 1.6.0."""
import argparse,hashlib,io,json,re,shutil,tarfile,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ORIGINAL=ROOT/'examples/esp32_benchmark'
URL='https://codeload.github.com/espressif/esp-nn/tar.gz/refs/tags/v1.6.0'
SHA='9ca3bdd1fa2cfa8eba8dfd8b3a8aa386b5f691ff5e29cb229a96d3ea8c4faf55'
SOURCES=['fully_connected/esp_nn_fully_connected_ansi.c','fully_connected/esp_nn_fully_connected_esp32s3.c','fully_connected/esp_nn_fc_fused_s8_esp32s3.c','fully_connected/esp_nn_fully_connected_s8_esp32s3.S','fully_connected/esp_nn_fully_connected_per_ch_s8_esp32s3.S','common/esp_nn_dot_s8_esp32s3.S']
MODELS=['dense9','dense17q4','dense32','dense32q4','seednet_balanced','seednet_fast','seednet_tiny']
def q31(v,m):return max(-127,min(127,(v*m+(1<<30))>>31))
def hash32(seed,index):
 r=(seed^(((index+1)*0x9e3779b9)&0xffffffff));r^=r>>16;r=(r*0x7feb352d)&0xffffffff;return r^(r>>15)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'build/espnn');p.add_argument('--archive',type=Path);a=p.parse_args()
 out=a.out.resolve();sketch=out/'espnn_benchmark';sketch.mkdir(parents=True,exist_ok=True)
 raw=a.archive.read_bytes() if a.archive else urllib.request.urlopen(URL,timeout=120).read()
 if hashlib.sha256(raw).hexdigest()!=SHA:raise RuntimeError('ESP-NN checksum mismatch')
 src=out/'upstream'
 with tarfile.open(fileobj=io.BytesIO(raw)) as t:
  for m in t.getmembers():
   if m.isfile():
    dest=(src/m.name).resolve()
    if not dest.is_relative_to(src.resolve()):raise RuntimeError('unsafe archive member')
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(t.extractfile(m).read())
 esp=src/'esp-nn-1.6.0'
 lib=out/'ESP-NN';ls=lib/'src';ls.mkdir(parents=True,exist_ok=True)
 (lib/'library.properties').write_text('name=ESP-NN\nversion=1.6.0\nauthor=Espressif\nmaintainer=Espressif\nsentence=Official ESP-NN FC subset\nparagraph=Pinned FC implementation\ncategory=Other\narchitectures=esp32\n')
 shutil.copyfile(esp/'LICENSE',lib/'LICENSE')
 for h in (esp/'include').glob('*.h'):shutil.copyfile(h,ls/h.name)
 shutil.copyfile(esp/'src/common/common_functions.h',ls/'common_functions.h')
 for sub in ('common','fully_connected'):
  for h in (esp/'src'/sub).glob('*.h'):
   dest=ls/sub/h.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(h,dest)
 for f in SOURCES:
  dest=ls/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(esp/'src'/f,dest)
 # The unused batch/scratch APIs are discarded by -ffunction-sections and linker GC.
 hdr=(ORIGINAL/'benchmark_data.h').read_text();hdr=hdr.replace('static const int8_t bench_samples','alignas(16) static const int8_t bench_samples')
 # Original trained model data: common final real-valued LSB of 0.125 (chosen before hardware measurement).
 setup={}
 for n in MODELS:
  h=(ORIGINAL/f'{n}_model.h').read_text()
  scale=float(re.search(r'#define SEEDNET_OUTPUT_SCALE (\S+)',h)[1]);mul=round(scale*8*(1<<31));assert 0<mul<2**31
  setup[n]=mul
  h=h.replace('static const int8_t sna_p','alignas(16) static const int8_t sna_p')
  (sketch/f'{n}_model.h').write_text(h)
  m=MODELS.index(n);pat=rf'(static const int32_t reference_{m}\[BENCH_SAMPLES\]\[BENCH_OUTPUTS\] = \{{\n)(.*?)(\n\}};)'
  hdr=re.sub(pat,lambda v:v[1]+re.sub(r'-?\d+',lambda a:str(q31(int(a[0]),mul)),v[2])+v[3],hdr,flags=re.S)
  wrapper=f'#include "{n}_model.h"\n#include "quant.h"\nextern "C" __attribute__((noinline)) void {n}_predict(const int8_t*x,int32_t*y){{seednet_predict_int8(x,y);for(unsigned i=0;i<6;i++)y[i]=sn_q31(y[i],{mul});}}\n'
  (sketch/f'{n}.cpp').write_text(wrapper)
 (sketch/'quant.h').write_text('#pragma once\n#include <stdint.h>\nstatic inline int32_t sn_q31(int32_t v,int32_t m){int64_t r=((int64_t)v*m+((int64_t)1<<30))>>31;return r>127?127:r< -127?-127:(int32_t)r;}\n')
 # Official ESP-NN dense32: fully-connected calls with aligned inputs/weights,
 # exactly matching original hidden Q24->Q31 scaling, and shared final INT8 boundary.
 (sketch/'espnn_dense32.cpp').write_text(f'''#include "dense32_model.h"
#include <esp_nn.h>
#if defined(__XTENSA__)
#define SN_FC esp_nn_fully_connected_s8_esp32s3
#else
#define SN_FC esp_nn_fully_connected_s8_ansi
#endif
extern "C" __attribute__((noinline)) void espnn_dense32_predict(const int8_t*x,int32_t*y){{
 alignas(16) int8_t h[32];int8_t z[6];
 SN_FC(x,0,192,sna_p0,0,sna_b0,h,32,0,0,28597*128,0,127);
 SN_FC(h,0,32,sna_p1,0,sna_b1,z,6,0,0,{setup['dense32']},-127,127);
 for(unsigned c=0;c<6;c++)y[c]=z[c];
}}
''')
 # Platform-specific SeedNet fast: exact dictionary dots use ESP-NN's aligned SIMD
 # dot primitive, materialize 128-byte hidden layer once, and specialize routes
 # at compile time. Routes cost code space (not free compression).
 h=(sketch/'seednet_fast_model.h').read_text()
 code=['#include "seednet_fast_model.h"','#include "quant.h"','#if defined(__XTENSA__)','extern "C" int32_t esp_nn_dot_s8_aligned_esp32s3(const int8_t*,const int8_t*,uint32_t);','#define SN_DOT esp_nn_dot_s8_aligned_esp32s3','#else','#define SN_DOT sna_dot8','#endif','extern "C" __attribute__((noinline)) void fast_simd_predict(const int8_t*x,int32_t*y){',' alignas(16) int8_t hidden[128];',' int32_t table[2][4];',' for(unsigned k=0;k<2;k++)for(unsigned t=0;t<4;t++)table[k][t]=SN_DOT(sna_p0+t*128,x+k*128,k?64:128);']
 for j in range(128):
  g=j//32;a=j%32;expr=f'sna_b0[{j}]'
  for k in range(2):
   for t in range(2):
    ix=(g*2+k)*2+t;r=hash32(574671950,ix);sign=hash32(2270242301,ix);idx=(((r>>16)|1)*a+r)&3
    expr+=('-' if (sign>>a)&1 else '+')+f'table[{k}][{idx}]'
  code.append(f' hidden[{j}]=sna_relu({expr},INT32_C(14136));')
 code += [f' for(unsigned c=0;c<6;c++)y[c]=sn_q31(sna_b1[c]+SN_DOT(sna_p1+c*128,hidden,128),{setup["seednet_fast"]});','}']
 (sketch/'fast_simd.cpp').write_text('\n'.join(code)+'\n')
 # Compact specialization: store four signed tile indices in one 16-bit word
 # per hidden neuron (256 additional bytes), rather than embedding each route
 # in executable instructions.
 routes=[]
 for j in range(128):
  g=j//32;a=j%32;packed=0
  for k in range(2):
   for t in range(2):
    ix=(g*2+k)*2+t;r=hash32(574671950,ix);sign=hash32(2270242301,ix)
    idx=(((r>>16)|1)*a+r)&3;idx+=4*((sign>>a)&1)
    packed|=idx<<(4*(k*2+t))
  routes.append(packed)
 lut=code[:8]+['static const uint16_t routes[128]={'+','.join(map(str,routes))+'};','extern "C" __attribute__((noinline)) void fast_simd_lut_predict(const int8_t*x,int32_t*y){',' alignas(16) int8_t hidden[128];',' int32_t table[2][8];',' for(unsigned k=0;k<2;k++)for(unsigned t=0;t<4;t++){int32_t d=SN_DOT(sna_p0+t*128,x+k*128,k?64:128);table[k][t]=d;table[k][t+4]=-d;}',' for(unsigned j=0;j<128;j++){uint16_t r=routes[j];int32_t acc=sna_b0[j]+table[0][r&7]+table[0][(r>>4)&7]+table[1][(r>>8)&7]+table[1][(r>>12)&7];hidden[j]=sna_relu(acc,INT32_C(14136));}',f' for(unsigned c=0;c<6;c++)y[c]=sn_q31(sna_b1[c]+SN_DOT(sna_p1+c*128,hidden,128),{setup["seednet_fast"]});','}']
 (sketch/'fast_simd_lut.cpp').write_text('\n'.join(lut)+'\n')

 hdr=hdr.replace('typedef void (*PredictFn)', 'extern "C" void espnn_dense32_predict(const int8_t*,int32_t*);\nextern "C" void fast_simd_predict(const int8_t*,int32_t*);\nextern "C" void fast_simd_lut_predict(const int8_t*,int32_t*);\ntypedef void (*PredictFn)')
 hdr=hdr.replace('{"seednet_tiny",seednet_tiny_predict,1184,16,16,32,reference_6},','{"seednet_tiny",seednet_tiny_predict,1188,16,16,32,reference_6},\n{"espnn_dense32",espnn_dense32_predict,6496,32,0,0,reference_2},\n{"fast_simd",fast_simd_predict,1828,128,32,0,reference_5},\n{"fast_simd_lut",fast_simd_lut_predict,2084,128,64,0,reference_5},')
 for n,old in [('dense9',1846),('dense17q4',1779),('dense32',6492),('dense32q4',3324),('seednet_balanced',1568),('seednet_fast',1824)]:
  hdr=hdr.replace(f'{{"{n}",{n}_predict,{old},',f'{{"{n}",{n}_predict,{old+4},')
 (sketch/'benchmark_data.h').write_text(hdr)
 (sketch/'espnn_benchmark.ino').write_text((ORIGINAL/'esp32_benchmark.ino').read_text())
 meta=json.loads((ORIGINAL/'metadata.json').read_text());meta['models']=[{'name':n} for n in MODELS+['espnn_dense32','fast_simd','fast_simd_lut']];meta['output_q31_multipliers']=setup;meta['output_real_lsb']=0.125;meta['esp_nn_version']='1.6.0';meta['esp_nn_sha256']=SHA
 (sketch/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
 shutil.copytree(ls,sketch/'src'/'espnn',dirs_exist_ok=True)
 print(sketch,lib)
if __name__=='__main__':main()
