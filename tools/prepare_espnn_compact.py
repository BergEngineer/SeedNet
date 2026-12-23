#!/usr/bin/env python3
"""Generate compact exact S3 variants on top of the original ESP-NN benchmark."""
import argparse,json,re,subprocess,sys
from pathlib import Path
from prepare_espnn import ROOT,hash32
M=14136
CUT=((127<<24)-(1<<23)+M-1)//M
VARIANTS=['fast_simd32','fast_lut32','fast_pair32','fast_pair32_u4','fast_pair32_u8']
def make(out,archive):
    cmd=[sys.executable,str(ROOT/'tools/prepare_espnn.py'),'--out',str(out)]
    if archive:cmd+=['--archive',str(archive)]
    subprocess.run(cmd,check=True)
    s=out/'espnn_benchmark'
    q=s/'relu32.h'
    # Clamp BEFORE multiplication: exact for nonnegative/negative int32 input.
    # (127*2^24) fits uint32, so no 64-bit multiplication is needed.
    q.write_text(f'''#pragma once
#include <stdint.h>
static inline int8_t sn_relu32(int32_t x){{
    x=x<0?0:x;
    x=x>{CUT}?{CUT}:x;
    return (int8_t)(((uint32_t)x*UINT32_C({M})+UINT32_C(8388608))>>24);
}}
''')
    for src,dst in [('fast_simd','fast_simd32'),('fast_simd_lut','fast_lut32')]:
        code=(s/f'{src}.cpp').read_text().replace('#include "quant.h"','#include "quant.h"\n#include "relu32.h"')
        code=code.replace(f'{src}_predict',f'{dst}_predict').replace('sna_relu(', 'sn_relu32(').replace(',INT32_C(14136))',')')
        (s/f'{dst}.cpp').write_text(code)
    # Canonicalize sums of two signed tiles in each input block. Equal-and-opposite
    # combinations use one zero index; commutativity removes duplicate routes.
    pairs=[[],[]];routes=[]
    for j in range(128):
        g=j//32;a=j%32;indices=[]
        for k in range(2):
            terms=[]
            for t in range(2):
                ix=(g*2+k)*2+t;r=hash32(574671950,ix);sign=hash32(2270242301,ix)
                tile=(((r>>16)|1)*a+r)&3
                terms.append((-1 if (sign>>a)&1 else 1)*(tile+1))
            p=tuple(sorted(terms))
            if p[0]==-p[1]:p=(0,0)
            if p not in pairs[k]:pairs[k].append(p)
            indices.append(pairs[k].index(p))
        routes.append(indices)
    bits=max(1,(len(pairs[0])-1).bit_length());assert bits+(len(pairs[1])-1).bit_length()<=16
    packed=[a|(b<<bits) for a,b in routes]
    h=(s/'fast_simd.cpp').read_text().splitlines();header=h[:8]
    header.insert(2,'#include "relu32.h"')
    code=header+['static const uint16_t routes[128]={'+','.join(map(str,packed))+'};']
    code+=['extern "C" __attribute__((noinline)) void %%NAME%%_predict(const int8_t*x,int32_t*y){',' alignas(16) int8_t hidden[128];',' int32_t table[2][4];',' for(unsigned k=0;k<2;k++)for(unsigned t=0;t<4;t++)table[k][t]=SN_DOT(sna_p0+t*128,x+k*128,k?64:128);']
    def term(k,t):return ('-' if t<0 else '')+f'table[{k}][{abs(t)-1}]' if t else '0'
    for k in range(2):
        code.append(f' int32_t pair{k}[{len(pairs[k])}]={{'+','.join(term(k,a)+'+'+term(k,b) for a,b in pairs[k])+'};')
    code+=[' %%PRAGMA%%',f' for(unsigned j=0;j<128;j++){{uint16_t r=routes[j];int32_t acc=sna_b0[j]+pair0[r&{(1<<bits)-1}]+pair1[r>>{bits}];hidden[j]=sn_relu32(acc);}}']
    meta=json.loads((s/'metadata.json').read_text());m=meta['output_q31_multipliers']['seednet_fast']
    code += [f' for(unsigned c=0;c<6;c++)y[c]=sn_q31(sna_b1[c]+SN_DOT(sna_p1+c*128,hidden,128),{m});','}']
    for name,u in [('fast_pair32',1),('fast_pair32_u4',4),('fast_pair32_u8',8)]:
        (s/f'{name}.cpp').write_text('\n'.join(code).replace('%%NAME%%',name).replace('%%PRAGMA%%',f'#pragma GCC unroll {u}' if u>1 else '')+'\n')
    hdr=(s/'benchmark_data.h').read_text();decl=''.join(f'extern "C" void {n}_predict(const int8_t*,int32_t*);\n' for n in VARIANTS)
    hdr=hdr.replace('typedef void (*PredictFn)',decl+'typedef void (*PredictFn)')
    tablebytes=4*(8+sum(map(len,pairs)))
    for n in VARIANTS:
        data=1828 if n=='fast_simd32' else 2084
        scratch=32 if n=='fast_simd32' else 64 if n=='fast_lut32' else tablebytes
        hdr=hdr.replace('};\n#define BENCH_MODELS',f'{{"{n}",{n}_predict,{data},128,{scratch},0,reference_5}},\n}};\n#define BENCH_MODELS')
    (s/'benchmark_data.h').write_text(hdr)
    meta['models'] += [{'name':n} for n in VARIANTS]
    meta['compact']={'relu32_multiplier':M,'relu32_cutoff':CUT,'pair_counts':list(map(len,pairs)),'pair_table_bytes':tablebytes,'route_bytes':256}
    (s/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta['compact'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'build/espnn_compact');p.add_argument('--archive',type=Path);a=p.parse_args();make(a.out.resolve(),a.archive)
