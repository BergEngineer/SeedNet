"""Small dense and procedurally weight-shared networks; NumPy training only."""
import numpy as np
from numbers import Integral, Real

def mapping(n, buckets, seed, terms=1, block=1):
    if buckets < 1 or buckets & (buckets-1):
        raise ValueError("buckets must be a power of two")
    if seed < 1 or seed > 0xffffffff or terms not in (1,2):
        raise ValueError("nonzero uint32 seed and 1 or 2 terms required")
    if block not in (1,2,4,8,16):
        raise ValueError("block must be 1, 2, 4, 8 or 16")
    state=seed
    block_state=[0]*terms
    ids=np.empty((terms,n), dtype=np.intp)
    signs=np.empty((terms,n), dtype=np.float32)
    for i in range(n):
        for k in range(terms):
            offset=i%block
            if offset==0:
                state ^= (state << 13) & 0xffffffff
                state ^= state >> 17
                state ^= (state << 5) & 0xffffffff
                block_state[k]=state
            r=block_state[k]
            ids[k,i]=(r+offset)&(buckets-1)
            signs[k,i]=-1 if (r>>(31-offset))&1 else 1
    return ids, signs

def tile_mapping(ni, no, buckets, seed, terms=1, block=4):
    """Signed aligned tiles; counter hash gives random-access addressing.

    Handle a short final tile without padding the feature vector. The hash index
    is row-major tile index (and term); byte addresses never wrap within a tile.
    """
    if block not in (2,4,8,16,32,64,128) or buckets < block or buckets & (buckets-1):
        raise ValueError("tile block must be power-of-two and divide pool")
    if seed < 1 or seed > 0xffffffff or terms not in (1,2):
        raise ValueError("nonzero uint32 seed and 1 or 2 terms required")
    blocks=(ni+block-1)//block
    ids=np.empty((terms,no*ni),dtype=np.intp)
    signs=np.empty((terms,no*ni),dtype=np.float32)
    for j in range(no):
        for k in range(blocks):
            width=min(block,ni-k*block)
            offset=j*ni+k*block
            for t in range(terms):
                index=(j*blocks+k)*terms+t
                r=(seed ^ (((index+1)*0x9e3779b9)&0xffffffff))
                r ^= r>>16; r=(r*0x7feb352d)&0xffffffff; r^=r>>15
                base=(r & (buckets//block-1))*block
                ids[t,offset:offset+width]=base+np.arange(width)
                signs[t,offset:offset+width]=-1 if r>>31 else 1
    return ids, signs

class Layer:
    def __init__(self, ni, no, rng, buckets=None, seed=1, terms=1, block=1, tile=False):
        self.ni,self.no,self.buckets,self.seed,self.terms,self.block=ni,no,buckets,seed,terms,block
        self.tile=bool(tile and buckets is not None)
        n=ni*no if buckets is None else buckets
        self.p=(rng.standard_normal(n)*np.sqrt(2/ni/(terms if buckets else 1))).astype(np.float32)
        self.b=np.zeros(no,np.float32)
        self.ids,self.signs=(tile_mapping(ni,no,buckets,seed,terms,block) if self.tile else mapping(ni*no,buckets,seed,terms,block)) if buckets else (None,None)
    def weights(self,p=None):
        p=self.p if p is None else p
        w=p if self.ids is None else np.sum(p[self.ids]*self.signs,axis=0)
        return w.reshape(self.no,self.ni)
    def grad(self,dw):
        g=dw.ravel()
        if self.ids is None:return g
        return sum(np.bincount(i,weights=s*g,minlength=self.buckets) for i,s in zip(self.ids,self.signs)).astype(np.float32)

class Network:
    def __init__(self,dims,buckets=None,terms=1,seed=1,block=1,tile=False):
        dims=list(dims)
        if len(dims)<2 or any(isinstance(v,(bool,np.bool_)) or not isinstance(v,Integral) or v<1 for v in dims):raise ValueError("dimensions must be positive integers")
        if not isinstance(seed,Integral) or seed<0:raise ValueError("seed must be a nonnegative integer")
        if terms not in (1,2):raise ValueError("terms must be 1 or 2")
        if buckets is not None:
            buckets=list(buckets)
            if len(buckets)!=len(dims)-1:raise ValueError("one bucket count per layer")
            if any(v is not None and (isinstance(v,(bool,np.bool_)) or not isinstance(v,Integral) or v<1 or v&(v-1)) for v in buckets):raise ValueError("each pool must be None or a positive power of two")
        dims=list(map(int,dims));buckets=None if buckets is None else [None if v is None else int(v) for v in buckets]
        rng=np.random.default_rng(seed)
        self.layers=[Layer(a,b,rng,None if buckets is None else buckets[i], int(rng.integers(1,2**32,dtype=np.uint64)),terms if buckets else 1,block if buckets else 1,tile) for i,(a,b) in enumerate(zip(dims,dims[1:]))]
    def predict(self,x,quant=False):
        x=np.asarray(x)
        if x.ndim not in (1,2) or x.shape[-1]!=self.layers[0].ni or not np.issubdtype(x.dtype,np.number) or np.iscomplexobj(x) or not np.isfinite(x).all():
            raise ValueError("finite real input vector or matrix with model input width required")
        for i,l in enumerate(self.layers):
            p=l.p
            if quant:
                q,scale=quantize(p)
                p=q.astype(np.float32)*scale
            x=x@l.weights(p).T+l.b
            if i<len(self.layers)-1:x=np.maximum(x,0)
        return x
    def train(self,x,y,epochs=80,batch=64,lr=.003,seed=1,qat_bits=None):
        """Adam training; optional weight-quantization-aware STE fine tuning."""
        x=np.asarray(x);y=np.asarray(y)
        if x.ndim!=2 or len(x)==0 or x.shape[1]!=self.layers[0].ni or not np.issubdtype(x.dtype,np.number) or np.iscomplexobj(x) or not np.isfinite(x).all():raise ValueError("finite nonempty training matrix with model input width required")
        if y.shape!=(len(x),) or not np.issubdtype(y.dtype,np.integer) or np.any(y<0) or np.any(y>=self.layers[-1].no):raise ValueError("training labels must be integer class IDs in model output range")
        if not isinstance(epochs,Integral) or epochs<0 or not isinstance(batch,Integral) or batch<1 or not isinstance(lr,Real) or not np.isfinite(lr) or lr<=0:raise ValueError("valid epochs, batch size and positive finite learning rate required")
        bits=None if qat_bits is None else ([qat_bits]*len(self.layers) if isinstance(qat_bits,int) else list(qat_bits))
        if bits is not None and (len(bits)!=len(self.layers) or any(b not in (4,8) for b in bits)):raise ValueError("qat_bits must specify 4/8 per layer")
        rng=np.random.default_rng(seed)
        params=[v for l in self.layers for v in (l.p,l.b)]
        m=[np.zeros_like(p) for p in params];v=[np.zeros_like(p) for p in params];t=0
        for epoch in range(epochs):
            order=rng.permutation(len(x))
            for start in range(0,len(x),batch):
                idx=order[start:start+batch];acts=[x[idx]];weights=[]
                for i,l in enumerate(self.layers):
                    p=l.p
                    if bits is not None:
                        q,s=quantize(p,bits[i]);p=q.astype(np.float32)*s
                    w=l.weights(p);weights.append(w);z=acts[-1]@w.T+l.b
                    acts.append(np.maximum(z,0) if i<len(self.layers)-1 else z)
                logits=acts[-1];delta=np.exp(logits-logits.max(axis=1,keepdims=True));delta/=delta.sum(axis=1,keepdims=True)
                delta[np.arange(len(idx)),y[idx]]-=1;delta/=len(idx)
                gs=[]
                for i in reversed(range(len(self.layers))):
                    l=self.layers[i];gs[0:0]=[l.grad(delta.T@acts[i]),delta.sum(axis=0)]
                    if i:delta=(delta@weights[i])*(acts[i]>0)
                t+=1
                for j,(p,g) in enumerate(zip(params,gs)):
                    m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
                    p-=lr*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
        return self

def quantize(p,bits=8):
    if bits not in (4,8):raise ValueError("weight bits must be 4 or 8")
    p=np.asarray(p)
    if not p.size or not np.issubdtype(p.dtype,np.number) or np.iscomplexobj(p) or not np.isfinite(p).all():raise ValueError("quantization requires finite nonempty real weights")
    maximum=(1<<(bits-1))-1
    # Compute the absolute maximum in float64 to avoid integer-minimum overflow.
    scale=np.float32(max(float(np.max(np.abs(p.astype(np.float64))))/maximum,1e-12))
    if not np.isfinite(scale):raise OverflowError("weight quantization scale exceeds float32")
    return np.clip(np.rint(p/scale),-maximum,maximum).astype(np.int8),scale
