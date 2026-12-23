"""Lookup-table stationary scheduling; exact group routing and fused dense head.

For every input tile calculate every shared dictionary dot once and retain the
small N_tile x K table. Then stream output groups; no M-wide INT32 accum array.
Optionally consume hidden activations in tiny chunks directly into final logits.
"""
from pathlib import Path
import numpy as np
from .affine import _header, GROUP,pack4

def lut_width(layer):
    """Use int16 LUT iff all dictionary tile L1 bounds are provably safe."""
    l=layer.source
    w=layer.weights.astype(np.int64).reshape(-1,l.block)
    return 2 if np.max(np.sum(np.abs(w),axis=1))*layer.activation_max<=32767 else 4

def memory_report(model,fuse_width=0,indexed=False):
    tables=[];routes=[]
    for q in model.layers:
        l=q.source
        if not l.buckets:continue
        n=(l.ni+l.block-1)//l.block; k=l.buckets//l.block
        tables.append(n*k*lut_width(q));routes.append((8 if indexed else 12)*n*l.terms)
    # Route scalars may be registers or stack spills, not an explicit array.
    return dict(lut_bytes=max(tables,default=0),route_scalar_bytes=max(routes,default=0),activation_bytes=min(fuse_width,model.layers[0].source.no) if fuse_width else model.activation_bytes)

def export_stationary(model,path,*,arm_dsp=False,fuse_width=0,indexed=False):
    """LUT-stationary C exporter. Fuse optional 4/8/16/32 hidden chunks with dense head.

    This is exact for any affine tile layer of an integer model; fusion requires
    precisely one affine hidden layer followed by a dense output layer.
    """
    if any(q.source.buckets and not getattr(q.source,'affine',False) for q in model.layers):raise ValueError('stationary scheduler requires affine or dense layers')
    if not any(getattr(q.source,'affine',False) for q in model.layers):raise ValueError('stationary scheduler requires at least one affine layer')
    if fuse_width not in (0,1,4,8,16,32):raise ValueError('fuse_width must be 0, 1, 4, 8, 16, or 32')
    if fuse_width and (len(model.layers)!=2 or not getattr(model.layers[0].source,'affine',False) or model.layers[1].source.buckets or model.layers[1].multiplier is not None):raise ValueError('fuse requires one affine hidden layer and a dense output')
    info=memory_report(model,fuse_width,indexed)
    lines=_header(model,0,arm_dsp)
    if fuse_width==1:
        head=model.layers[1];wt=head.weights.reshape(head.source.no,head.source.ni).T.copy().ravel()
        packed=pack4(wt) if head.bits==4 else wt;typ="uint8_t" if head.bits==4 else "int8_t"
        lines=[f'static const {typ} sna_p1[] = {{{",".join(map(str,packed))}}};' if line.startswith(f'static const {typ} sna_p1[]') else line for line in lines]
    lines=[f'#define SEEDNET_ACTIVATION_BYTES {info["activation_bytes"]}' if l.startswith('#define SEEDNET_ACTIVATION_BYTES ') else f'#define SEEDNET_TILE_SCRATCH_BYTES {info["lut_bytes"]}' if l.startswith('#define SEEDNET_TILE_SCRATCH_BYTES ') else l for l in lines]
    lines+=[f'#define SEEDNET_ROUTE_SCALAR_BYTES {info["route_scalar_bytes"]}', 'static inline void seednet_predict_int8(const int8_t *input,int32_t *output){']
    for i,q in enumerate(model.layers):
        if i and fuse_width:break
        l=q.source;inp='input' if i==0 else f'h{i-1}';out='output' if q.multiplier is None else f'h{i}'
        def dot(qidx,base,x,width):
            return f'sna_dot4(sna_p{qidx},{base},{x},{width})' if model.layers[qidx].bits==4 else f'sna_dot8(sna_p{qidx}+({base}),{x},{width})'
        relu='acc' if q.multiplier is None else f'sna_relu(acc,INT32_C({q.multiplier}))'
        if not l.buckets:
            if out!='output':lines+=[f' int8_t {out}[{l.no}];']
            lines+=[f' for(unsigned j=0;j<{l.no};j++){{ int32_t acc=sna_b{i}[j]+{dot(i,f"j*{l.ni}",inp,str(l.ni))}; {out}[j]={relu}; }}'];continue
        B=l.block;N=(l.ni+B-1)//B;C=l.buckets//B;T=l.terms;seed=l.seed
        if fuse_width:
            F=min(fuse_width,l.no);head=model.layers[1].source;O=head.no
            if fuse_width!=1:lines += [f' int8_t chunk[{F}];']
            lines += [f' for(unsigned c=0;c<{O};c++)output[c]=sna_b1[c];']
        elif out!='output':lines+=[f' int8_t {out}[{l.no}];']
        # Compile-time table size. No routing table is stored in the model.
        typ='int16_t' if lut_width(q)==2 else 'int32_t'
        lines += [' {',f' {typ} table[{N}][{C}];',f' for(unsigned k=0;k<{N};k++){{ unsigned width=({l.ni}-k*{B}<{B})?{l.ni}-k*{B}:{B};',f'  for(unsigned t=0;t<{C};t++)table[k][t]=({typ}){dot(i,f"t*{B}",f"{inp}+k*{B}","width")}; }}',f' for(unsigned g=0;g<{l.no};g+={GROUP}){{ unsigned lanes=({l.no}-g<{GROUP})?{l.no}-g:{GROUP};']
        # Specialize the small route set. For large tile counts use dense route arrays to cap code size.
        routes=N*T
        if routes<=8:
            for k in range(N):
                for t in range(T):
                    r=k*T+t
                    lines += [f'  uint32_t index{r}=((g/{GROUP})*{N}+{k})*{T}+{t};',f'  uint32_t r{r}=sna_hash(UINT32_C({seed}),index{r}), signs{r}=sna_hash(UINT32_C({seed^0xa511e9b3}),index{r});']
                    if not indexed:lines += [f'  unsigned step{r}=(r{r}>>16)|1u, code{r}=r{r}&{C-1}u;']
            lines += [f'  for(unsigned a=0;a<lanes;a++){{ int32_t acc=sna_b{i}[g+a];']
            for k in range(N):
                for t in range(T):
                    r=k*T+t
                    if indexed:lines += [f'   {{ unsigned code=(((r{r}>>16)|1u)*a+r{r})&{C-1}u; int32_t d=table[{k}][code]; acc+=((signs{r}>>a)&1u)?-d:d; }}']
                    else:lines += [f'   {{ int32_t d=table[{k}][code{r}]; acc+=(signs{r}&1u)?-d:d; code{r}=(code{r}+step{r})&{C-1}u; signs{r}>>=1; }}']
        elif indexed:
            lines += [f'  uint32_t signs[{routes}], router[{routes}];',f'  for(unsigned r=0;r<{routes};r++){{ uint32_t ix=(g/{GROUP})*{routes}+r; router[r]=sna_hash(UINT32_C({seed}),ix); signs[r]=sna_hash(UINT32_C({seed^0xa511e9b3}),ix); }}',f'  for(unsigned a=0;a<lanes;a++){{ int32_t acc=sna_b{i}[g+a];',f'   for(unsigned r=0;r<{routes};r++){{ unsigned code=(((router[r]>>16)|1u)*a+router[r])&{C-1}u; int32_t d=table[r/{T}][code]; acc+=((signs[r]>>a)&1u)?-d:d; }}']
        else:
            lines += [f'  uint32_t signs[{routes}], step[{routes}], code[{routes}];',f'  for(unsigned r=0;r<{routes};r++){{ uint32_t ix=(g/{GROUP})*{routes}+r,v=sna_hash(UINT32_C({seed}),ix); signs[r]=sna_hash(UINT32_C({seed^0xa511e9b3}),ix); step[r]=(v>>16)|1u; code[r]=v&{C-1}u; }}',f'  for(unsigned a=0;a<lanes;a++){{ int32_t acc=sna_b{i}[g+a];',f'   for(unsigned r=0;r<{routes};r++){{ int32_t d=table[r/{T}][code[r]]; acc+=(signs[r]&1u)?-d:d; code[r]=(code[r]+step[r])&{C-1}u; signs[r]>>=1; }}']
        if fuse_width==1:
            lines += [f'   int32_t hval={relu};']
            if O<=16:
                for c in range(O):
                    w=f'sna_get4(sna_p1,(g+a)*{O}+{c})' if model.layers[1].bits==4 else f'(int32_t)sna_p1[(g+a)*{O}+{c}]'
                    lines += [f'   output[{c}]+=hval*{w};']
            else:
                w=f'sna_get4(sna_p1,(g+a)*{O}+c)' if model.layers[1].bits==4 else f'(int32_t)sna_p1[(g+a)*{O}+c]'
                lines += [f'   for(unsigned c=0;c<{O};c++)output[c]+=hval*{w};']
        elif fuse_width:
            # Group width is divisible by every legal F; final partial group uses actual size.
            lines += [f'   unsigned slot=a%{fuse_width}; chunk[slot]={relu};',f'   if(slot=={fuse_width-1} || a+1==lanes){{ unsigned start=g+a-slot, width=slot+1;',f'    for(unsigned c=0;c<{O};c++)output[c]+={dot(1,f"c*{l.no}+start","chunk","width")}; }}']
        else:lines += [f'   {out}[g+a]={relu};']
        lines += ['  }',' }',' }']
    lines += ['}','#endif']
    Path(path).write_text('\n'.join(lines)+'\n')
    return model.data_bytes,info['activation_bytes']
