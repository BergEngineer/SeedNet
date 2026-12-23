"""Generate self-contained C99 header. No dynamic allocation, no expanded weight matrix."""
from pathlib import Path
from .core import quantize
def literal(x):return format(float(x),'.9e')+'f'
def export(network,path,quant=False,branchless=False,fast_blocks=False):
    if any(getattr(l,'tile',False) for l in network.layers):
        raise ValueError('tile models require export_integer')
    lines=['/* SeedNet: generated model, C99; input/output must not alias. */','#ifndef SEEDNET_MODEL_H','#define SEEDNET_MODEL_H','#include <stdint.h>',
           'static inline uint32_t sn_next(uint32_t *s) { uint32_t v=*s; v^=v<<13; v^=v>>17; v^=v<<5; return *s=v; }']
    total=0; scratch=sum(l.no for l in network.layers[:-1])*4
    for i,l in enumerate(network.layers):
        if quant:q,scale=quantize(l.p);typ='int8_t';values=','.join(map(str,q));total+=q.nbytes+4
        else:typ='float';values=','.join(map(literal,l.p));total+=l.p.nbytes
        lines.append(f'static const {typ} sn_p{i}[] = {{{values}}};')
        lines.append(f'static const float sn_b{i}[] = {{{",".join(map(literal,l.b))}}};')
        total+=l.b.nbytes
        if quant:lines.append(f'static const float sn_scale{i}={literal(scale)};')
        if l.buckets:total+=4
    lines += [f'#define SEEDNET_INPUTS {network.layers[0].ni}',f'#define SEEDNET_OUTPUTS {network.layers[-1].no}',
              f'#define SEEDNET_MODEL_DATA_BYTES {total}',f'#define SEEDNET_ACTIVATION_BYTES {scratch}',
              'static inline void seednet_predict(const float *input, float *output) {']
    for i,l in enumerate(network.layers):
        inp='input' if i==0 else f'h{i-1}';out='output' if i==len(network.layers)-1 else f'h{i}'
        if out!='output':lines.append(f'  float {out}[{l.no}];')
        aligned=bool(fast_blocks and l.buckets and l.block>1 and l.ni%l.block==0)
        if aligned:
            lines += [f'  uint32_t s{i} = UINT32_C({l.seed});',f'  for (unsigned j=0;j<{l.no};++j) {{',f'    float sum=sn_b{i}[j];',f'    for (unsigned k=0;k<{l.ni};k+={l.block}) {{']
            for term in range(l.terms):lines += [f'      uint32_t r{term}=sn_next(&s{i});']
            lines += [f'      for (unsigned lane=0;lane<{l.block};++lane) {{','        float w=0;']
            for term in range(l.terms):
                bit=f'((r{term}>>(31-lane))&1u)'
                sign=f'z*(float)(1-2*(int){bit})' if branchless else f'{bit}?-z:z'
                lines += [f'        {{ float z=(float)sn_p{i}[(r{term}+lane)&{l.buckets-1}u]; w+={sign}; }}']
            if quant:lines += [f'        w*=sn_scale{i};']
            lines += [f'        sum+=w*{inp}[k+lane];','      }','    }',f'    {out}[j]='+('sum;' if out=='output' else 'sum>0?sum:0;'),'  }']
            continue
        if l.buckets:
            lines.append(f'  uint32_t s{i} = UINT32_C({l.seed});')
            if l.block>1:lines.append(f'  uint32_t r{i}[{l.terms}] = {{0}}; unsigned lane{i}=0;')
        lines += [f'  for (unsigned j=0;j<{l.no};++j) {{',f'    float sum=sn_b{i}[j];',f'    for (unsigned k=0;k<{l.ni};++k) {{']
        if l.buckets:
            lines+=['      float w=0;']
            for term in range(l.terms):
                if l.block==1:
                    lines += [f'      {{ uint32_t r=sn_next(&s{i}); float z=(float)sn_p{i}[r & {l.buckets-1}u];']
                    bit='(r>>31)'
                else:
                    lines += [f'      {{ if(!lane{i}) r{i}[{term}]=sn_next(&s{i}); uint32_t r=r{i}[{term}]; float z=(float)sn_p{i}[(r+lane{i}) & {l.buckets-1}u];']
                    bit=f'((r>>(31-lane{i}))&1u)'
                sign=f'z*(float)(1-2*(int){bit})' if branchless else f'{bit}?-z:z'
                lines += [f'        w+={sign}; }}']
            if l.block>1:lines += [f'      lane{i}=(lane{i}+1u)&{l.block-1}u;']
        else:lines += [f'      float w=(float)sn_p{i}[j*{l.ni}+k];']
        if quant:lines += [f'      w*=sn_scale{i};']
        lines += [f'      sum+=w*{inp}[k];','    }',f'    {out}[j]='+('sum;' if out=='output' else 'sum>0?sum:0;'),'  }']
    lines+=['}','#endif']
    Path(path).write_text('\n'.join(lines)+'\n')
    return total,scratch
