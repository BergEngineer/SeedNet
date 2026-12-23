"""Permutation-scheduled signed tile dictionaries and packed integer export.

Each group of 32 output neurons shares a deterministic odd affine permutation
and a sign mask for each input tile. This amortizes address generation across
outputs, with no stored routing table. Not a lossless conversion of a v1.1 model.
"""
from pathlib import Path
import numpy as np
from .core import Network

GROUP=32
MASK32=0xffffffff

def mix(seed,index):
    r=seed ^ (((index+1)*0x9e3779b9)&MASK32)
    r ^= r>>16; r=(r*0x7feb352d)&MASK32
    return r^(r>>15)

def affine_mapping(ni,no,buckets,seed,terms=1,block=32):
    if block not in (2,4,8,16,32,64,128) or buckets<block or buckets&(buckets-1):raise ValueError('invalid tile or pool')
    if terms not in (1,2) or not 1<=seed<=MASK32:raise ValueError('invalid seed or terms')
    tiles=(ni+block-1)//block;C=buckets//block
    ids=np.empty((terms,ni*no),np.intp);signs=np.empty((terms,ni*no),np.float32)
    for j in range(no):
        g,lane=divmod(j,GROUP)
        for k in range(tiles):
            width=min(block,ni-k*block);offset=j*ni+k*block
            for t in range(terms):
                index=(g*tiles+k)*terms+t
                r=mix(seed,index);signmask=mix(seed^0xa511e9b3,index)
                base=(((r>>16)|1)*lane+r)&(C-1)
                ids[t,offset:offset+width]=base*block+np.arange(width)
                signs[t,offset:offset+width]=-1 if (signmask>>lane)&1 else 1
    return ids,signs

class AffineNetwork(Network):
    """Network with group-permutation routing for every procedural layer."""
    def __init__(self,dims,buckets=None,terms=1,seed=1,block=32):
        super().__init__(dims,buckets,terms,seed,block,tile=True)
        for l in self.layers:
            if l.buckets:
                l.affine=True
                l.ids,l.signs=affine_mapping(l.ni,l.no,l.buckets,l.seed,l.terms,l.block)

def pack4(q):
    """Two signed symmetric [-7,7] values per byte; even index in low nibble."""
    q=np.asarray(q).ravel()
    if not np.issubdtype(q.dtype,np.integer) or np.any(q < -7) or np.any(q>7):raise ValueError('INT4 requires integer values in [-7,7]')
    q=q.astype(np.int8)
    u=(q.astype(np.int16)&15).astype(np.uint8)
    if len(u)%2:u=np.append(u,np.uint8(0))
    return u[::2]|(u[1::2]<<4)

def scratch_bytes(model,cache_rows):
    return max((4*(min(q.source.no,cache_rows)+q.source.buckets//q.source.block) for q in model.layers if cache_rows and getattr(q.source,'affine',False)),default=0)


def _header(model,cache_rows,arm_dsp):
    lines=['/* SeedNet group-permutation integer inference; input/output must not alias. */','#ifndef SEEDNET_AFFINE_H','#define SEEDNET_AFFINE_H','#include <stdint.h>',
           'static inline uint32_t sna_hash(uint32_t seed,uint32_t index) { uint32_t r=seed ^ ((index+1u)*UINT32_C(0x9e3779b9)); r^=r>>16; r*=UINT32_C(0x7feb352d); return r^(r>>15); }',
           'static inline int32_t sna_get4(const uint8_t*p,unsigned i) { uint32_t v=(p[i>>1]>>(4*(i&1)))&15u; return (int32_t)(v^8u)-8; }',
           f'#define SEEDNET_INPUT_QMAX {model.activation_max}',
           'static inline int8_t sna_relu(int32_t x,int32_t m){ if(x<=0)return 0; int64_t q=((int64_t)x*m+INT64_C(8388608))>>24; return q>SEEDNET_INPUT_QMAX?SEEDNET_INPUT_QMAX:(int8_t)q; }',
           f'#define SEEDNET_INPUTS {model.layers[0].source.ni}',f'#define SEEDNET_OUTPUTS {model.layers[-1].source.no}',
           f'#define SEEDNET_MODEL_DATA_BYTES {model.data_bytes}',f'#define SEEDNET_ACTIVATION_BYTES {model.activation_bytes}',
           f'#define SEEDNET_TILE_SCRATCH_BYTES {scratch_bytes(model,cache_rows)}',
           f'#define SEEDNET_INPUT_SCALE {model.input_scale:.17g}',f'#define SEEDNET_OUTPUT_SCALE {model.output_scale:.17g}']
    feature='defined(__ARM_FEATURE_DSP) && defined(__ARMEL__) && (defined(__GNUC__) || defined(__clang__))'
    if arm_dsp:
        lines += [f'#if {feature}',
            'static inline int32_t sna_mac4(int32_t d,const int8_t*p,const int8_t*x){ uint32_t w,v,w0,w1,v0,v1; __builtin_memcpy(&w,p,4); __builtin_memcpy(&v,x,4);',
            ' __asm__("sxtb16 %0, %1":"=r"(w0):"r"(w)); __asm__("sxtb16 %0, %1, ror #8":"=r"(w1):"r"(w));',
            ' __asm__("sxtb16 %0, %1":"=r"(v0):"r"(v)); __asm__("sxtb16 %0, %1, ror #8":"=r"(v1):"r"(v));',
            ' __asm__("smlad %0, %1, %2, %3":"=r"(d):"r"(w0),"r"(v0),"r"(d)); __asm__("smlad %0, %1, %2, %3":"=r"(d):"r"(w1),"r"(v1),"r"(d)); return d; }',
            'static inline int32_t sna_mac4_packed(int32_t d,const uint8_t*p,const int8_t*x){ uint32_t u=(uint32_t)p[0]|((uint32_t)p[1]<<8),v,v0,v1;',
            ' uint32_t w0=(u&15u)|((u&0x0f00u)<<8), w1=((u>>4)&15u)|((u&0xf000u)<<4);',
            ' w0|=(w0&0x00080008u)*8190u; w1|=(w1&0x00080008u)*8190u; __builtin_memcpy(&v,x,4);',
            ' __asm__("sxtb16 %0, %1":"=r"(v0):"r"(v)); __asm__("sxtb16 %0, %1, ror #8":"=r"(v1):"r"(v));',
            ' __asm__("smlad %0, %1, %2, %3":"=r"(d):"r"(w0),"r"(v0),"r"(d)); __asm__("smlad %0, %1, %2, %3":"=r"(d):"r"(w1),"r"(v1),"r"(d)); return d; }','#endif']
    lines+=['static inline int32_t sna_dot8(const int8_t*p,const int8_t*x,unsigned n){ int32_t d=0; unsigned a=0;']
    if arm_dsp:lines +=[f'#if {feature}',' for(;a+4<=n;a+=4)d=sna_mac4(d,p+a,x+a);','#endif']
    lines+=[' for(;a<n;a++) { d+=(int32_t)p[a]*x[a]; } return d; }',
            'static inline int32_t sna_dot4(const uint8_t*p,unsigned base,const int8_t*x,unsigned n){ int32_t d=0; unsigned a=0; if((base&1u)&&n){ d=sna_get4(p,base)*x[0]; a=1; }']
    if arm_dsp:lines +=[f'#if {feature}',' for(;a+4<=n;a+=4)d=sna_mac4_packed(d,p+((base+a)>>1),x+a);','#endif']
    lines+=[' for(;a+2<=n;a+=2){ uint32_t u=p[(base+a)>>1]; d+=((int32_t)((u&15u)^8u)-8)*x[a]+((int32_t)((u>>4)^8u)-8)*x[a+1]; }', ' for(;a<n;a++) { d+=sna_get4(p,base+a)*x[a]; } return d; }']
    for i,q in enumerate(model.layers):
        data=pack4(q.weights) if q.bits==4 else q.weights
        typ='uint8_t' if q.bits==4 else 'int8_t'
        lines += [f'static const {typ} sna_p{i}[] = {{{",".join(map(str,data))}}};',f'static const int32_t sna_b{i}[] = {{{",".join(map(str,q.bias))}}};']
    return lines

def export_affine(model,path,*,cache_rows=0,arm_dsp=False):
    """Export C99 for affine tiles or dense controls, packed INT4 or INT8 weights.

    cache_rows=0 is direct (low stack); otherwise choose 32/64/... outputs per
    accumulator group. Partial final groups and partial input tiles are valid.
    """
    if not isinstance(cache_rows,int) or cache_rows<0 or (cache_rows and cache_rows%GROUP):raise ValueError('cache_rows must be zero or a multiple of 32')
    if any(q.source.buckets and not getattr(q.source,'affine',False) for q in model.layers):raise ValueError('use legacy exporter for non-affine procedural models')
    lines=_header(model,cache_rows,arm_dsp)
    lines+=['static inline void seednet_predict_int8(const int8_t *input,int32_t *output){']
    for i,q in enumerate(model.layers):
        l=q.source;inp='input' if i==0 else f'h{i-1}';out='output' if q.multiplier is None else f'h{i}'
        if out!='output':lines+=[f' int8_t {out}[{l.no}];']
        relu='acc' if q.multiplier is None else f'sna_relu(acc,INT32_C({q.multiplier}))'
        def dot(base,x,width):return f'sna_dot4(sna_p{i},{base},{x},{width})' if q.bits==4 else f'sna_dot8(sna_p{i}+({base}),{x},{width})'
        if not l.buckets:
            lines+=[f' for(unsigned j=0;j<{l.no};j++){{ int32_t acc=sna_b{i}[j]+{dot(f"j*{l.ni}",inp,str(l.ni))}; {out}[j]={relu}; }}'];continue
        B=l.block;N=(l.ni+B-1)//B;C=l.buckets//B;seed=l.seed;G=GROUP
        if cache_rows:
            R=min(cache_rows,l.no)
            lines+=[' {',f' int32_t accum[{R}], dots[{C}];',f' for(unsigned start=0;start<{l.no};start+={R}){{',f'  unsigned count=({l.no}-start<{R})?{l.no}-start:{R};',f'  for(unsigned j=0;j<count;j++)accum[j]=sna_b{i}[start+j];',
                    f'  for(unsigned k=0;k<{N};k++){{ unsigned width=({l.ni}-k*{B}<{B})?{l.ni}-k*{B}:{B};',f'   for(unsigned t=0;t<{C};t++)dots[t]={dot(f"t*{B}",f"{inp}+k*{B}","width")};',
                    f'   for(unsigned g=0;g<count;g+={G}){{ unsigned lanes=(count-g<{G})?count-g:{G};']
            for t in range(l.terms):
                lines += [f'    {{ uint32_t index=(((start+g)/{G})*{N}+k)*{l.terms}+{t};',f'     uint32_t r=sna_hash(UINT32_C({seed}),index),signs=sna_hash(UINT32_C({seed^0xa511e9b3}),index);',
                          f'     unsigned step=(r>>16)|1u, code=r&{C-1}u;',f'     for(unsigned a=0;a<lanes;a++){{ int32_t d=dots[code]; accum[g+a]+=(signs&1u)?-d:d; code=(code+step)&{C-1}u; signs>>=1; }} }}']
            lines+=['   }','  }',f'  for(unsigned j=0;j<count;j++){{ int32_t acc=accum[j]; {out}[start+j]={relu}; }}',' }',' }']
        else:
            lines += [f' for(unsigned j=0;j<{l.no};j++){{ int32_t acc=sna_b{i}[j];',f'  for(unsigned k=0;k<{N};k++){{ unsigned width=({l.ni}-k*{B}<{B})?{l.ni}-k*{B}:{B};']
            for t in range(l.terms):
                lines +=[f'   {{ uint32_t index=((j/{G})*{N}+k)*{l.terms}+{t};',f'    uint32_t r=sna_hash(UINT32_C({seed}),index),signs=sna_hash(UINT32_C({seed^0xa511e9b3}),index);',
                         f'    unsigned code=(((r>>16)|1u)*(j&31u)+r)&{C-1}u;',f'    int32_t d={dot(f"code*{B}",f"{inp}+k*{B}","width")}; acc+=((signs>>(j&31u))&1u)?-d:d; }}']
            lines+=['  }',f'  {out}[j]={relu};',' }']
    lines+=['}','#endif']
    Path(path).write_text('\n'.join(lines)+'\n')
    return model.data_bytes,model.activation_bytes
