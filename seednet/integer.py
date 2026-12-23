"""Integer-only inference, with symmetric INT8 weights/activations and INT32 logits.

Calibration uses training inputs only. Requantization uses a fixed Q24 multiplier
and a 64-bit intermediate; no floating-point operations run in the C kernel.
Input/output scales are interface metadata, not used by the kernel.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .core import quantize

SHIFT = 24
LIMIT = (1 << 31) - 1

@dataclass
class IntegerLayer:
    source: object
    weights: np.ndarray
    bias: np.ndarray
    multiplier: int | None
    bits: int = 8
    activation_max: int = 127

class IntegerModel:
    def __init__(self, network, calibration, weight_bits=8, activation_bits=8):
        x = np.asarray(calibration, dtype=np.float64)
        if x.ndim != 2 or not len(x) or x.shape[1] != network.layers[0].ni or not np.isfinite(x).all():
            raise ValueError('finite nonempty calibration matrix required')
        if activation_bits not in (6,7,8):raise ValueError("activation_bits must be 6, 7 or 8")
        self.input_width=network.layers[0].ni
        self.activation_bits=activation_bits
        self.activation_max=(1<<(activation_bits-1))-1
        self.input_scale = max(float(np.max(np.abs(x))) / self.activation_max, 1e-12)
        qx = self.quantize_input(x)
        self.layers = []
        sx = self.input_scale
        bits=[weight_bits]*len(network.layers) if isinstance(weight_bits,int) else list(weight_bits)
        if len(bits)!=len(network.layers) or any(b not in (4,8) for b in bits):raise ValueError("one weight precision (4 or 8) per layer")
        for i, l in enumerate(network.layers):
            q, sw = quantize(l.p,bits[i])
            scale = sx * float(sw)
            raw_bias = np.rint(l.b.astype(np.float64) / scale)
            worst = l.ni * (self.activation_max+1) * ((1<<(bits[i]-1))-1) * (l.terms if l.buckets else 1)
            if not np.isfinite(raw_bias).all() or np.max(np.abs(raw_bias)) + worst > LIMIT:
                raise OverflowError('INT32 accumulator cannot be bounded safely')
            b = raw_bias.astype(np.int32)
            w = l.weights(q.astype(np.int32)).astype(np.int32)
            acc = qx.astype(np.int64) @ w.T.astype(np.int64) + b
            multiplier = None
            if i < len(network.layers)-1:
                maximum = max(int(acc.max()), 0)
                # All-zero or inactive calibration channels are valid. With no
                # positive activation to estimate a scale, retain the accumulator's
                # scale rather than dividing by an arbitrary tiny floor.
                next_scale = max(maximum * scale / self.activation_max if maximum else scale, 1e-12)
                multiplier = int(round(scale / next_scale * (1 << SHIFT)))
                if not 0 <= multiplier <= LIMIT:
                    raise OverflowError('requantization multiplier outside int32')
                if multiplier == 0 and maximum > 0:
                    raise OverflowError('requantization multiplier underflow')
                qx = self._relu(acc, multiplier,self.activation_max)
                sx = next_scale
            self.layers.append(IntegerLayer(l, q, b, multiplier,bits[i],self.activation_max))
        self.output_scale = scale

    @staticmethod
    def _relu(x, multiplier, maximum=127):
        return np.clip((np.maximum(x, 0) * multiplier + (1 << (SHIFT-1))) >> SHIFT, 0, maximum).astype(np.int8)

    def quantize_input(self, x):
        x=np.asarray(x)
        if x.ndim not in (1,2) or x.shape[-1]!=self.input_width or not np.issubdtype(x.dtype,np.number) or np.iscomplexobj(x) or not np.isfinite(x).all():raise ValueError("finite real model input vector or matrix required")
        return np.clip(np.rint(x.astype(np.float64)/self.input_scale), -self.activation_max, self.activation_max).astype(np.int8)

    def predict_int(self, x):
        x = np.asarray(x)
        if x.dtype != np.int8 or x.ndim != 2 or x.shape[1] != self.layers[0].source.ni or np.any(x < -self.activation_max) or np.any(x > self.activation_max):
            raise ValueError('INT8 input matrix in calibrated symmetric range required')
        for l in self.layers:
            w = l.source.weights(l.weights.astype(np.int32)).astype(np.int32)
            x = x.astype(np.int64) @ w.T.astype(np.int64) + l.bias
            if l.multiplier is not None:
                x = self._relu(x, l.multiplier,self.activation_max)
        return x.astype(np.int32)

    @property
    def data_bytes(self):
        return sum((l.weights.size*l.bits+7)//8 + l.bias.nbytes + 4*(l.source.buckets is not None) + 4*(l.multiplier is not None) for l in self.layers)

    @property
    def activation_bytes(self):
        return sum(l.source.no for l in self.layers[:-1])


def export_integer(model, path, branchless=False, *, tile_cache=False, unroll=False, arm_dsp=False, tile_specialized=False):
    """Export portable C99. Caller must supply quantized [-127,127] input."""
    if any(getattr(q.source,"affine",False) or q.bits!=8 or q.activation_max!=127 for q in model.layers):raise ValueError("affine, packed, or reduced-range models require export_affine")
    lines = ['/* SeedNet integer inference; input/output must not alias. */',
             '#ifndef SEEDNET_INTEGER_H', '#define SEEDNET_INTEGER_H', '#include <stdint.h>',
             'static inline uint32_t sni_next(uint32_t *s) { uint32_t v=*s; v^=v<<13; v^=v>>17; v^=v<<5; return *s=v; }',
             'static inline uint32_t sni_hash(uint32_t seed,uint32_t index) { uint32_t r=seed ^ ((index+1u)*UINT32_C(0x9e3779b9)); r^=r>>16; r*=UINT32_C(0x7feb352d); return r^(r>>15); }',
             'static inline int8_t sni_relu(int32_t x, int32_t m) { if(x<=0) return 0; int64_t q=((int64_t)x*m+INT64_C(8388608))>>24; return q>127?127:(int8_t)q; }',
             f'#define SEEDNET_INPUTS {model.layers[0].source.ni}',
             f'#define SEEDNET_OUTPUTS {model.layers[-1].source.no}',
             f'#define SEEDNET_MODEL_DATA_BYTES {model.data_bytes}',
             f'#define SEEDNET_ACTIVATION_BYTES {model.activation_bytes}',
             f'#define SEEDNET_TILE_SCRATCH_BYTES {max((4*(q.source.no+q.source.buckets//q.source.block) for q in model.layers if tile_cache and getattr(q.source,"tile",False)),default=0)}',
             f'#define SEEDNET_INPUT_SCALE {model.input_scale:.17g}',
             f'#define SEEDNET_OUTPUT_SCALE {model.output_scale:.17g}']
    if arm_dsp:
        lines += ['#if defined(__ARM_FEATURE_DSP) && defined(__ARMEL__) && (defined(__GNUC__) || defined(__clang__))',
                  '/* Cortex-M DSP: sign-extend alternating bytes to halfwords, then dual MAC. */',
                  'static inline int32_t sni_mac4(int32_t d,const int8_t *p,const int8_t *x) {',
                  '  uint32_t w,v,w0,w1,v0,v1; __builtin_memcpy(&w,p,4); __builtin_memcpy(&v,x,4);',
                  '  __asm__ ("sxtb16 %0, %1" : "=r"(w0) : "r"(w));',
                  '  __asm__ ("sxtb16 %0, %1, ror #8" : "=r"(w1) : "r"(w));',
                  '  __asm__ ("sxtb16 %0, %1" : "=r"(v0) : "r"(v));',
                  '  __asm__ ("sxtb16 %0, %1, ror #8" : "=r"(v1) : "r"(v));',
                  '  __asm__ ("smlad %0, %1, %2, %3" : "=r"(d) : "r"(w0),"r"(v0),"r"(d));',
                  '  __asm__ ("smlad %0, %1, %2, %3" : "=r"(d) : "r"(w1),"r"(v1),"r"(d)); return d; }',
                  '#endif']
    for B in sorted({q.source.block for q in model.layers if getattr(q.source,'tile',False)}):
        lines += [f'static inline int32_t sni_dot{B}(const int8_t *p,const int8_t *x) {{ int32_t d=0;']
        if arm_dsp and B>=4:
            lines += ['#if defined(__ARM_FEATURE_DSP) && defined(__ARMEL__) && (defined(__GNUC__) || defined(__clang__))',f'  for(unsigned a=0;a<{B};a+=4)d=sni_mac4(d,p+a,x+a);','#else']
        lines += [f'  for(unsigned a=0;a<{B};++a)d+=(int32_t)p[a]*x[a];']
        if arm_dsp and B>=4:lines += ['#endif']
        lines += ['  return d; }']
    for i, q in enumerate(model.layers):
        lines += [f'static const int8_t sni_p{i}[] = {{{",".join(map(str,q.weights))}}};',
                  f'static const int32_t sni_b{i}[] = {{{",".join(map(str,q.bias))}}};']
    lines += ['static inline void seednet_predict_int8(const int8_t *input, int32_t *output) {']
    for i,q in enumerate(model.layers):
        l=q.source; inp='input' if i==0 else f'h{i-1}'; out='output' if q.multiplier is None else f'h{i}'
        if out!='output': lines += [f'  int8_t {out}[{l.no}];']
        if getattr(l,'tile',False):
            B=l.block; N=(l.ni+B-1)//B; C=l.buckets//B
            out_expr='acc;' if q.multiplier is None else f'sni_relu(acc,INT32_C({q.multiplier}));'
            if tile_cache:
                lines += ['  {',f'  int32_t accum[{l.no}], dots[{C}];',f'  for (unsigned j=0;j<{l.no};++j) accum[j]=sni_b{i}[j];',
                          f'  for (unsigned k=0;k<{N};++k) {{',f'    unsigned width=({l.ni}-k*{B}<{B})?{l.ni}-k*{B}:{B};',
                          f'    for (unsigned t=0;t<{C};++t) {{ int32_t dot=0;',
                          (f'      if(width=={B}) dot=sni_dot{B}(sni_p{i}+t*{B},{inp}+k*{B}); else for (unsigned a=0;a<width;++a) dot+=(int32_t)sni_p{i}[t*{B}+a]*{inp}[k*{B}+a];' if tile_specialized or arm_dsp else f'      for (unsigned a=0;a<width;++a) dot+=(int32_t)sni_p{i}[t*{B}+a]*{inp}[k*{B}+a];'),
                          '      dots[t]=dot; }',f'    for (unsigned j=0;j<{l.no};++j) {{']
                for t in range(l.terms):
                    lines += [f'      {{ uint32_t r=sni_hash(UINT32_C({l.seed}),((uint32_t)j*{N}+k)*{l.terms}+{t}); int32_t dot=dots[r&{C-1}u]; accum[j]+=(r>>31)?-dot:dot; }}']
                lines += ['    }','  }',f'  for (unsigned j=0;j<{l.no};++j) {{ int32_t acc=accum[j]; {out}[j]={out_expr} }}','  }']
            else:
                lines += [f'  for(unsigned j=0;j<{l.no};++j) {{ int32_t acc=sni_b{i}[j];',f'    for(unsigned k=0;k<{N};++k) {{',f'      unsigned width=({l.ni}-k*{B}<{B})?{l.ni}-k*{B}:{B};']
                for t in range(l.terms):
                    lines += [f'      {{ uint32_t r=sni_hash(UINT32_C({l.seed}),((uint32_t)j*{N}+k)*{l.terms}+{t});',
                              f'        const int8_t *p=sni_p{i}+(r&{C-1}u)*{B}; const int8_t *x={inp}+k*{B}; int32_t dot=0;',
                              (f'        if(width=={B}) dot=sni_dot{B}(p,x); else for(unsigned a=0;a<width;++a) dot+=(int32_t)p[a]*x[a];' if tile_specialized or arm_dsp else '        for(unsigned a=0;a<width;++a) dot+=(int32_t)p[a]*x[a];'),
                              '        acc+=(r>>31)?-dot:dot; }']
                lines += ['    }',f'    {out}[j]={out_expr}','  }']
            continue
        if l.buckets: lines += [f'  uint32_t s{i} = UINT32_C({l.seed});']
        aligned = l.buckets and l.ni % l.block == 0
        if l.buckets and not aligned:
            lines += [f'  uint32_t rs{i}[{l.terms}] = {{0}}; unsigned lane{i}=0;']
        lines += [f'  for (unsigned j=0;j<{l.no};++j) {{', f'    int32_t acc=sni_b{i}[j];']
        if aligned:
            lines += [f'    for (unsigned k=0;k<{l.ni};k+={l.block}) {{']
            for t in range(l.terms): lines += [f'      uint32_t r{t}=sni_next(&s{i});']
            if unroll and l.block in (2,4,8,16):
                for a in range(l.block):
                    lines += ['      { int32_t w=0;']
                    for t in range(l.terms):
                        lines += [f'        {{ int32_t z=sni_p{i}[(r{t}+{a}u)&{l.buckets-1}u]; int32_t sign=(int32_t)((r{t}>>{31-a})&1u); w+=z-2*sign*z; }}']
                    lines += [f'        acc+=w*(int32_t){inp}[k+{a}]; }}']
                lines += ['    }',f'    {out}[j]='+('acc;' if q.multiplier is None else f'sni_relu(acc,INT32_C({q.multiplier}));'),'  }']
                continue
            lines += [f'      for (unsigned lane=0;lane<{l.block};++lane) {{','        int32_t w=0;']
            for t in range(l.terms):
                bit=f'((r{t}>>(31-lane))&1u)'
                sign=f'z*(1-2*(int32_t){bit})' if branchless else f'{bit}?-z:z'
                lines += [f'        {{ int32_t z=sni_p{i}[(r{t}+lane)&{l.buckets-1}u]; w+={sign}; }}']
            lines += [f'        acc+=w*(int32_t){inp}[k+lane];','      }','    }']
        else:
            lines += [f'    for (unsigned k=0;k<{l.ni};++k) {{']
            if l.buckets:
                lines += ['      int32_t w=0;']
                for t in range(l.terms):
                    bit=f'((r>>(31-lane{i}))&1u)'
                    sign=f'z*(1-2*(int32_t){bit})' if branchless else f'{bit}?-z:z'
                    lines += [f'      if(!lane{i}) rs{i}[{t}]=sni_next(&s{i});',f'      {{ uint32_t r=rs{i}[{t}]; int32_t z=sni_p{i}[(r+lane{i})&{l.buckets-1}u]; w+={sign}; }}']
                lines += [f'      lane{i}=(lane{i}+1u)&{l.block-1}u;']
            else: lines += [f'      int32_t w=sni_p{i}[j*{l.ni}+k];']
            lines += [f'      acc+=w*(int32_t){inp}[k];','    }']
        lines += [f'    {out}[j]='+('acc;' if q.multiplier is None else f'sni_relu(acc,INT32_C({q.multiplier}));'),'  }']
    lines+=['}','#endif']
    Path(path).write_text('\n'.join(lines)+'\n')
    return model.data_bytes, model.activation_bytes
