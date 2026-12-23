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

class IntegerModel:
    def __init__(self, network, calibration):
        x = np.asarray(calibration, dtype=np.float64)
        if x.ndim != 2 or not len(x) or x.shape[1] != network.layers[0].ni or not np.isfinite(x).all():
            raise ValueError('finite nonempty calibration matrix required')
        self.input_scale = max(float(np.max(np.abs(x))) / 127, 1e-12)
        qx = self.quantize_input(x)
        self.layers = []
        sx = self.input_scale
        for i, l in enumerate(network.layers):
            q, sw = quantize(l.p)
            scale = sx * float(sw)
            raw_bias = np.rint(l.b.astype(np.float64) / scale)
            worst = l.ni * 128 * 127 * (l.terms if l.buckets else 1)
            if not np.isfinite(raw_bias).all() or np.max(np.abs(raw_bias)) + worst > LIMIT:
                raise OverflowError('INT32 accumulator cannot be bounded safely')
            b = raw_bias.astype(np.int32)
            w = l.weights(q.astype(np.int32)).astype(np.int32)
            acc = qx.astype(np.int64) @ w.T.astype(np.int64) + b
            multiplier = None
            if i < len(network.layers)-1:
                maximum = max(int(acc.max()), 0)
                next_scale = max(maximum * scale / 127, 1e-12)
                multiplier = int(round(scale / next_scale * (1 << SHIFT)))
                if not 0 <= multiplier <= LIMIT:
                    raise OverflowError('requantization multiplier outside int32')
                if multiplier == 0 and maximum > 0:
                    raise OverflowError('requantization multiplier underflow')
                qx = self._relu(acc, multiplier)
                sx = next_scale
            self.layers.append(IntegerLayer(l, q, b, multiplier))
        self.output_scale = scale

    @staticmethod
    def _relu(x, multiplier):
        return np.clip((np.maximum(x, 0) * multiplier + (1 << (SHIFT-1))) >> SHIFT, 0, 127).astype(np.int8)

    def quantize_input(self, x):
        return np.clip(np.rint(np.asarray(x, dtype=np.float64)/self.input_scale), -127, 127).astype(np.int8)

    def predict_int(self, x):
        x = np.asarray(x)
        if x.dtype != np.int8 or x.ndim != 2 or x.shape[1] != self.layers[0].source.ni or np.any(x == -128):
            raise ValueError('INT8 input matrix, symmetric [-127,127] required')
        for l in self.layers:
            w = l.source.weights(l.weights.astype(np.int32)).astype(np.int32)
            x = x.astype(np.int64) @ w.T.astype(np.int64) + l.bias
            if l.multiplier is not None:
                x = self._relu(x, l.multiplier)
        return x.astype(np.int32)

    @property
    def data_bytes(self):
        return sum(l.weights.nbytes + l.bias.nbytes + 4*(l.source.buckets is not None) + 4*(l.multiplier is not None) for l in self.layers)

    @property
    def activation_bytes(self):
        return sum(l.source.no for l in self.layers[:-1])


def export_integer(model, path, branchless=False):
    """Export portable C99. Caller must supply quantized [-127,127] input."""
    lines = ['/* SeedNet integer inference; input/output must not alias. */',
             '#ifndef SEEDNET_INTEGER_H', '#define SEEDNET_INTEGER_H', '#include <stdint.h>',
             'static inline uint32_t sni_next(uint32_t *s) { uint32_t v=*s; v^=v<<13; v^=v>>17; v^=v<<5; return *s=v; }',
             'static inline int8_t sni_relu(int32_t x, int32_t m) { if(x<=0) return 0; int64_t q=((int64_t)x*m+INT64_C(8388608))>>24; return q>127?127:(int8_t)q; }',
             f'#define SEEDNET_INPUTS {model.layers[0].source.ni}',
             f'#define SEEDNET_OUTPUTS {model.layers[-1].source.no}',
             f'#define SEEDNET_MODEL_DATA_BYTES {model.data_bytes}',
             f'#define SEEDNET_ACTIVATION_BYTES {model.activation_bytes}',
             f'#define SEEDNET_INPUT_SCALE {model.input_scale:.17g}',
             f'#define SEEDNET_OUTPUT_SCALE {model.output_scale:.17g}']
    for i, q in enumerate(model.layers):
        lines += [f'static const int8_t sni_p{i}[] = {{{",".join(map(str,q.weights))}}};',
                  f'static const int32_t sni_b{i}[] = {{{",".join(map(str,q.bias))}}};']
    lines += ['static inline void seednet_predict_int8(const int8_t *input, int32_t *output) {']
    for i,q in enumerate(model.layers):
        l=q.source; inp='input' if i==0 else f'h{i-1}'; out='output' if q.multiplier is None else f'h{i}'
        if out!='output': lines += [f'  int8_t {out}[{l.no}];']
        if l.buckets: lines += [f'  uint32_t s{i} = UINT32_C({l.seed});']
        aligned = l.buckets and l.ni % l.block == 0
        if l.buckets and not aligned:
            lines += [f'  uint32_t rs{i}[{l.terms}] = {{0}}; unsigned lane{i}=0;']
        lines += [f'  for (unsigned j=0;j<{l.no};++j) {{', f'    int32_t acc=sni_b{i}[j];']
        if aligned:
            lines += [f'    for (unsigned k=0;k<{l.ni};k+={l.block}) {{']
            for t in range(l.terms): lines += [f'      uint32_t r{t}=sni_next(&s{i});']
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
