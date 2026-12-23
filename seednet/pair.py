"""Exact paired-tile scheduler for INT8 affine hidden + dense output models.

Uses a small, explicit route table and canonical per-input-tile sums. Portable
C99 fallback; opt-in aligned ESP-NN s8 dot primitive on ESP32-S3. This exporter
does not quantize final INT32 logits; callers may independently requantize them.
"""
from pathlib import Path
import numpy as np
from .affine import _header

def _plan(model):
    if len(model.layers)!=2:raise ValueError('pair schedule requires exactly two layers')
    a,b=model.layers;l=a.source
    if not getattr(l,'affine',False) or l.terms!=2 or b.source.buckets or a.bits!=8 or b.bits!=8:
        raise ValueError('pair schedule requires two-term affine INT8 hidden and dense INT8 head')
    if a.multiplier is None or b.multiplier is not None:raise ValueError('invalid hidden/output multipliers')
    block=l.block;tiles=(l.ni+block-1)//block;pool=l.buckets//block
    pairs=[[] for _ in range(tiles)];route=np.empty((l.no,tiles),dtype=np.int64)
    for k in range(tiles):
        for j in range(l.no):
            offset=j*l.ni+k*block
            terms=tuple(sorted((int(l.ids[t,offset])//block+1)*int(l.signs[t,offset]) for t in (0,1)))
            if terms[0]==-terms[1]:terms=(0,0)
            if terms not in pairs[k]:pairs[k].append(terms)
            route[j,k]=pairs[k].index(terms)
    # Store canonical indices, using the smallest naturally addressable integer.
    maxpairs=max(map(len,pairs));bits=8 if maxpairs<=256 else 16 if maxpairs<=65536 else 32
    # Pack two <=16-bit fields into one word where practical. The HAR-shaped fast
    # model has two tiles: single uint16_t route word (same data cost as uint8_t*2).
    pair_bits=max(1,(maxpairs-1).bit_length())
    return a,b,pairs,route,bits,pair_bits

def pair_memory_report(model):
    a,b,pairs,route,bits,_=_plan(model);l=a.source
    routes=int(route.size*bits//8)
    return dict(model_data_bytes=model.data_bytes+routes,route_bytes=routes,
                activation_bytes=l.no,pair_table_bytes=4*sum(map(len,pairs)),
                tile_scratch_bytes=4*(l.buckets//l.block),
                pair_counts=list(map(len,pairs)))

def export_pair(model,path,*,esp32s3=False):
    """Emit C99 with exact logits for valid symmetric calibrated input range."""
    a,b,pairs,route,bits,pair_bits=_plan(model);l=a.source;head=b.source
    mem=pair_memory_report(model);tiles=len(pairs);B=l.block;C=l.buckets//B
    lines=_header(model,0,False)
    lines=[f'#define SEEDNET_MODEL_DATA_BYTES {mem["model_data_bytes"]}' if x.startswith('#define SEEDNET_MODEL_DATA_BYTES ') else
           f'#define SEEDNET_TILE_SCRATCH_BYTES {mem["tile_scratch_bytes"]+mem["pair_table_bytes"]}' if x.startswith('#define SEEDNET_TILE_SCRATCH_BYTES ') else x for x in lines]
    lines+=['#if defined(__GNUC__) || defined(__clang__)','#define SN_PAIR_ALIGN __attribute__((aligned(16)))','#else','#define SN_PAIR_ALIGN','#endif']
    # Alignment applies to weights too; no alignment assumption on caller input.
    lines=[x.replace('static const int8_t sna_p','static SN_PAIR_ALIGN const int8_t sna_p') if x.startswith('static const int8_t sna_p') else x for x in lines]
    # Define alignment macro before weight declarations.
    align_idx=next(i for i,s in enumerate(lines) if s=='#if defined(__GNUC__) || defined(__clang__)')
    macro=lines[align_idx:align_idx+5]; del lines[align_idx:align_idx+5]
    lines[4:4]=macro
    if esp32s3:
        lines+=['#if defined(SEEDNET_ESP32S3_SIMD) && defined(__XTENSA__)',
                '#ifdef __cplusplus','extern "C" {','#endif',
                'int32_t esp_nn_dot_s8_aligned_esp32s3(const int8_t*,const int8_t*,uint32_t);',
                '#ifdef __cplusplus','}','#endif',
                'static inline int32_t sn_pair_dot(const int8_t*w,const int8_t*x,unsigned n){',
                ' if(n>=16 && !(n&15u) && !(((uintptr_t)w|(uintptr_t)x)&15u)) return esp_nn_dot_s8_aligned_esp32s3(w,x,n);',
                ' return sna_dot8(w,x,n);','}',
                '#else','#define sn_pair_dot sna_dot8','#endif']
    else:lines+=['#define sn_pair_dot sna_dot8']
    m=int(a.multiplier);qmax=model.activation_max
    if not m:lines+=['static inline int8_t sn_pair_relu(int32_t x){ (void)x; return 0; }']
    else:
        cut=((qmax<<24)-(1<<23)+m-1)//m
        # The largest product before rounding is at most ((qmax<<24)-half)+m-1.
        assert cut*m+(1<<23)<=0xffffffff
        lines += [f'static inline int8_t sn_pair_relu(int32_t x){{ x=x<0?0:x; x=x>{cut}?{cut}:x;',
                  f' uint32_t q=((uint32_t)x*UINT32_C({m})+UINT32_C(8388608))>>24; return q>{qmax}u?{qmax}:(int8_t)q; }}']
    lines += [f'#define SEEDNET_ROUTE_BYTES {mem["route_bytes"]}',f'#define SEEDNET_PAIR_TABLE_BYTES {mem["pair_table_bytes"]}']
    # Use an indexed route matrix. For the common two-small-tile case, pack
    # both indices into one word to reduce loads at no additional storage.
    pack=tiles==2 and bits==8 and 2*pair_bits<=16
    if pack:
        data=[int(r[0])|(int(r[1])<<pair_bits) for r in route]
        lines += ['static const uint16_t sn_pair_routes[]={'+','.join(map(str,data))+'};']
    else:
        data=route.ravel()
        lines += [f'static const uint{bits}_t sn_pair_routes[]={{'+','.join(map(str,data))+'};']
    lines += ['static inline void seednet_predict_int8(const int8_t*input,int32_t*output){',
              f' SN_PAIR_ALIGN int8_t hidden[{l.no}]; int32_t dots[{C}];']
    def term(t):return ('-' if t<0 else '')+f'dots[{abs(t)-1}]' if t else '0'
    for k,p in enumerate(pairs):
        width=min(B,l.ni-k*B)
        lines += [f' int32_t pairs{k}[{len(p)}];',
                  f' for(unsigned t=0;t<{C};t++)dots[t]=sn_pair_dot(sna_p0+t*{B},input+{k*B},{width});']
        for pos,(ta,tb) in enumerate(p):
            lines += [f' pairs{k}[{pos}]={term(ta)}+({term(tb)});']
    expr='+'.join(f'pairs{k}[sn_pair_routes[j*{tiles}+{k}]]' for k in range(tiles))
    if pack:expr=f'pairs0[sn_pair_routes[j]&{(1<<pair_bits)-1}u]+pairs1[sn_pair_routes[j]>>{pair_bits}]'
    lines += [f' for(unsigned j=0;j<{l.no};j++){{int32_t acc=sna_b0[j]+{expr};hidden[j]=sn_pair_relu(acc);}}',
              f' for(unsigned c=0;c<{head.no};c++)output[c]=sna_b1[c]+sn_pair_dot(sna_p1+c*{head.ni},hidden,{head.ni});',
              '}','#undef SN_PAIR_ALIGN','#endif']
    Path(path).write_text('\n'.join(lines)+'\n')
    return mem['model_data_bytes'],mem['activation_bytes']
