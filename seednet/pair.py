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

def _bias_bits(q):
    """Use the narrowest signed array that represents every bias exactly."""
    low,high=int(q.bias.min()),int(q.bias.max())
    return 8 if -128<=low and high<=127 else 16 if -32768<=low and high<=32767 else 32

def _packed_routes(route, pair_bits, bits):
    # One guard byte permits a bounded two-byte load at the final index.
    size=(route.size*pair_bits+7)//8+1
    if pair_bits>=8 or size>=route.size*bits//8 or route.size*pair_bits>0xffffffff:return None
    data=bytearray(size)
    for i,r in enumerate(route.ravel()):
        bit=i*pair_bits;off=bit//8;shift=bit%8
        value=int(r)<<shift
        data[off]|=value&255
        data[off+1]|=value>>8
    return data

def pair_memory_report(model, *, strategy="table", compact=False):
    a,b,pairs,route,bits,pair_bits=_plan(model);l=a.source
    if strategy not in ("table", "stream", "direct"):
        raise ValueError("pair strategy must be table, stream or direct")
    routes=int(route.size*bits//8) if strategy!="direct" else 0
    packed=_packed_routes(route,pair_bits,bits) if compact and strategy=="table" else None
    if packed is not None: routes=len(packed)
    bias_bits=[_bias_bits(q) if compact else 32 for q in (a,b)]
    bias_savings=sum(q.bias.size*(32-width)//8 for q,width in zip((a,b),bias_bits))
    C=l.buckets//l.block
    pair_bytes=4*(sum(map(len,pairs)) if strategy=="table" else max(map(len,pairs)) if strategy=="stream" else 0)
    tile_bytes=4*C*(sum(any(ta or tb for ta,tb in p) for p in pairs) if strategy=="direct" else 1)
    # stream accumulates in-place; direct routing is compiled into code and
    # therefore not included in data bytes. Measure linked code separately.
    accum_bytes=4*l.no if strategy=="stream" else 0
    return dict(model_data_bytes=model.data_bytes+routes-bias_savings,route_bytes=routes,
                bias_bits=bias_bits,bias_bytes_saved=bias_savings,packed_routes=packed is not None,
                activation_bytes=l.no,pair_table_bytes=pair_bytes,
                tile_scratch_bytes=tile_bytes+accum_bytes,
                accumulator_bytes=accum_bytes,pair_counts=list(map(len,pairs)))

def export_pair(model,path,*,esp32s3=False,strategy="table",unroll=1,batch=False,compact=False,batch_head=False,wide_batch=False):
    """Emit C99 with exact logits for valid symmetric calibrated input range.

    table: cache canonical pairs; stream: accumulate one tile at a time;
    direct: compile routes into instructions (measure code size separately).
    unroll explicitly expands fixed-width loop bodies; no compiler hint required.
    compact losslessly narrows biases and packs table routes when beneficial.
    batch_head reuses input vectors across dense output rows on S3.
    wide_batch additionally enables experimental 128-byte S3 batching.
    batch enables an experimental S3 aligned dictionary-dot primitive only
    when SEEDNET_ESP32S3_BATCH_DOT is defined. The default is unchanged.
    """
    if unroll not in (1,4,8): raise ValueError("unroll must be 1, 4 or 8")
    if (batch or batch_head or wide_batch) and not esp32s3: raise ValueError("S3 batching requires esp32s3=True")
    if wide_batch and not (batch or batch_head): raise ValueError("wide_batch requires batch or batch_head")
    a,b,pairs,route,bits,pair_bits=_plan(model);l=a.source;head=b.source
    mem=pair_memory_report(model,strategy=strategy,compact=compact);tiles=len(pairs);B=l.block;C=l.buckets//B
    lines=_header(model,0,False)
    for i,width in enumerate(mem['bias_bits']):
        if width<32:
            lines=[x.replace(f'static const int32_t sna_b{i}',f'static const int{width}_t sna_b{i}') for x in lines]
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
    if batch:
        from .pair_batch import batch_helper
        lines+=batch_helper(B,wide=wide_batch)
    if batch_head:
        from .pair_batch import batch_helper
        lines+=batch_helper(head.ni,name="sn_head_batch",wide=wide_batch,partial=False)
    m=int(a.multiplier);qmax=model.activation_max
    if not m:lines+=['static inline int8_t sn_pair_relu(int32_t x){ (void)x; return 0; }']
    else:
        cut=((qmax<<24)-(1<<23)+m-1)//m
        # The largest product before rounding is at most ((qmax<<24)-half)+m-1.
        assert cut*m+(1<<23)<=0xffffffff
        lines += [f'static inline int8_t sn_pair_relu(int32_t x){{ x=x<0?0:x; x=x>{cut}?{cut}:x;',
                  f' uint32_t q=((uint32_t)x*UINT32_C({m})+UINT32_C(8388608))>>24; return q>{qmax}u?{qmax}:(int8_t)q; }}']
    lines += [f'#define SEEDNET_ROUTE_BYTES {mem["route_bytes"]}',f'#define SEEDNET_PAIR_TABLE_BYTES {mem["pair_table_bytes"]}']
    # Route storage is not free: direct is a code-size / latency experiment.
    pack=strategy=="table" and tiles==2 and bits==8 and 2*pair_bits<=16
    packed=_packed_routes(route,pair_bits,bits) if mem['packed_routes'] else None
    if packed is not None:
        pack=False
        lines += ['static const uint8_t sn_pair_routes[]={'+','.join(map(str,packed))+'};',
                  f'static inline unsigned sn_route(unsigned i){{ unsigned bit=i*{pair_bits}u, off=bit>>3; uint32_t v=(uint32_t)sn_pair_routes[off]|((uint32_t)sn_pair_routes[off+1]<<8); return (v>>(bit&7u))&{(1<<pair_bits)-1}u; }}']
    elif pack:
        data=[int(r[0])|(int(r[1])<<pair_bits) for r in route]
        lines += ['static const uint16_t sn_pair_routes[]={'+','.join(map(str,data))+'};']
    elif strategy!="direct":
        data=(route.T if strategy=="stream" else route).ravel()
        lines += [f'static const uint{bits}_t sn_pair_routes[]={{'+','.join(map(str,data))+'};']
    lines += ['static inline void seednet_predict_int8(const int8_t*input,int32_t*output){',
              f' SN_PAIR_ALIGN int8_t hidden[{l.no}];']
    def loop(body):
        # Explicit unrolling works under size-optimized MCU builds as well as O3.
        if unroll==1 or l.no<unroll:return [f' for(unsigned j=0;j<{l.no};j++){{{body("j")}}}']
        stop=l.no//unroll*unroll
        out=[f' for(unsigned j=0;j<{stop};j+={unroll}){{']
        out += [f'  {{{body(f"(j+{i})" if i else "j")}}}' for i in range(unroll)]
        out.append(' }')
        if stop<l.no:out.append(f' for(unsigned j={stop};j<{l.no};j++){{{body("j")}}}')
        return out
    def dots(k,target):
        width=min(B,l.ni-k*B)
        if batch:
            return [f' sn_pair_batch(sna_p0,input+{k*B},{target},{C},{width});']
        return [f' for(unsigned t=0;t<{C};t++){target}[t]=sn_pair_dot(sna_p0+t*{B},input+{k*B},{width});']
    def term(t,d="dots"):
        return ('-' if t<0 else '')+f'{d}[{abs(t)-1}]' if t else '0'
    if strategy=="direct":
        lines += [' (void)input; (void)sna_p0;'] # valid when every route cancels
        for k,p in enumerate(pairs):
            if any(ta or tb for ta,tb in p):lines += [f' int32_t d{k}[{C}];']+dots(k,f'd{k}')
        for j in range(l.no):
            expressions=[]
            for k in range(tiles):
                ta,tb=pairs[k][route[j,k]]
                if ta:expressions.append(term(ta,f'd{k}'))
                if tb:expressions.append(term(tb,f'd{k}'))
            expr=''.join(f'+({t})' for t in expressions)
            lines.append(f' hidden[{j}]=sn_pair_relu(sna_b0[{j}]{expr});')
    elif strategy=="stream":
        lines += [f' int32_t dots[{C}], accum[{l.no}], pair[{max(map(len,pairs))}];',
                  f' for(unsigned j=0;j<{l.no};j++)accum[j]=sna_b0[j];']
        for k,p in enumerate(pairs):
            lines += dots(k,'dots')
            for pos,(ta,tb) in enumerate(p):
                lines.append(f' pair[{pos}]={term(ta)}+({term(tb)});')
            lines += loop(lambda j:f'accum[{j}]+=pair[sn_pair_routes[{k*l.no}+{j}]];')
        lines += loop(lambda j:f'hidden[{j}]=sn_pair_relu(accum[{j}]);')
    else:
        lines += [f' int32_t dots[{C}];']
        for k,p in enumerate(pairs):
            lines += [f' int32_t pairs{k}[{len(p)}];']+dots(k,'dots')
            for pos,(ta,tb) in enumerate(p):
                lines.append(f' pairs{k}[{pos}]={term(ta)}+({term(tb)});')
        def body(j):
            expr='+'.join(f'pairs{k}[sn_pair_routes[{j}*{tiles}+{k}]]' for k in range(tiles))
            if packed is not None:expr='+'.join(f'pairs{k}[sn_route({j}*{tiles}+{k})]' for k in range(tiles))
            if pack:expr=f'pairs0[sn_pair_routes[{j}]&{(1<<pair_bits)-1}u]+pairs1[sn_pair_routes[{j}]>>{pair_bits}]'
            return f'int32_t acc=sna_b0[{j}]+{expr};hidden[{j}]=sn_pair_relu(acc);'
        lines += loop(body)
    if batch_head:
        lines += [f' sn_head_batch(sna_p1,hidden,output,{head.no},{head.ni});',
                  f' for(unsigned c=0;c<{head.no};c++)output[c]+=sna_b1[c];']
    else:
        lines += [f' for(unsigned c=0;c<{head.no};c++)output[c]=sna_b1[c]+sn_pair_dot(sna_p1+c*{head.ni},hidden,{head.ni});']
    lines += ['}','#undef SN_PAIR_ALIGN','#endif']
    Path(path).write_text('\n'.join(lines)+'\n')
    return mem['model_data_bytes'],mem['activation_bytes']
