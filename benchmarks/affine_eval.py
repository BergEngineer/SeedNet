"""Third data set and matched packed dense controls for group scheduling."""
import argparse,csv,json,tempfile,platform,subprocess
from pathlib import Path
import numpy as np
from seednet import Network,AffineNetwork,IntegerModel,export_affine
from seednet.affine import scratch_bytes
from benchmarks.integer_eval import native_integer,fashion
from benchmarks.tile_eval import data as old_data
MNIST_URL='https://storage.googleapis.com/cvdf-datasets/mnist/'
MNIST_FILES={'train-images-idx3-ubyte.gz':'f68b3c2dcbeaaa9fbdd348bbdeb94873','train-labels-idx1-ubyte.gz':'d53e105ee54ea40749a09fcbcd1e9432','t10k-images-idx3-ubyte.gz':'9fb629c4189551a2d022fa330f9573f3','t10k-labels-idx1-ubyte.gz':'ec29112dd5afa0611ce80d1b7f02629c'}
# Model, hidden width, pools, tile width, representation, precision variants.
CONFIGS=[('dense13',13,None,32,'dense',[8,4]),('dense21',21,None,32,'dense',[4]),('dense26',26,None,32,'dense',[4]),('dense32',32,None,32,'dense',[8,4]),('tile32',128,[1024,None],32,'tile',[8]),('affine16',128,[1024,None],16,'affine',[8]),('affine32',128,[1024,None],32,'affine',[8,4,[4,8]]),('affine32small',128,[512,None],32,'affine',[8,4]),('affine64',128,[1024,None],64,'affine',[8,4,[4,8]]),('affine128',128,[1024,None],128,'affine',[8,4,[4,8]]),('affine64_2',128,[1024,None],64,'affine2',[8]),('affine128_2',128,[1024,None],128,'affine2',[8])]

def data(ds,cache):
    if ds=='mnist':return fashion(cache,12000,url=MNIST_URL,files=MNIST_FILES)
    return old_data(ds,cache)

def precision_name(bits):return str(bits) if isinstance(bits,int) else '-'.join(map(str,bits))

def network(config,inputs,seed):
    name,h,b,block,kind,bits=config
    if kind.startswith('affine'):return AffineNetwork([inputs,h,10],b,2 if kind=='affine2' else 1,seed,block)
    return Network([inputs,h,10],b,1,seed,block,tile=kind=='tile')

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['fashion','mnist'],required=True);p.add_argument('--cache');p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--out');p.add_argument('--case');a=p.parse_args()
    xtr,xte,ytr,yte=data(a.dataset,a.cache or '.data/'+a.dataset);rows=[];out=Path(a.out or f'benchmarks/affine_{a.dataset}.csv')
    for config in CONFIGS:
        name,h,b,block,kind,precisions=config
        if a.case and a.case!=name:continue
        if not a.case and name in ('affine64','affine128','affine64_2','affine128_2'):continue
        for seed in a.seeds:
            net=network(config,xtr.shape[1],seed).train(xtr,ytr,epochs=20,batch=128,seed=seed)
            for bits in precisions:
                model=IntegerModel(net,xtr[:2048],bits);x=model.quantize_input(xte)
                modes=[('direct',0),('cache32',32),('cache64',64),('cache128',128)] if kind.startswith('affine') else ([('direct',0),('cache128',128)] if kind=='tile' else [('direct',0)])
                for mode,cache in modes:
                    with tempfile.TemporaryDirectory() as work:
                        if kind=='tile':pred,size,activation,lat=native_integer(model,x,work,False,tile_cache=bool(cache));extra=4*(h+b[0]//block) if cache else 0
                        else:pred,size,activation,lat=native_integer(model,x,work,False,exporter=export_affine,cache_rows=cache);extra=scratch_bytes(model,cache)
                    r=dict(dataset=a.dataset,model=name,bits=precision_name(bits),seed=seed,kernel=mode,model_bytes=size,activation_bytes=activation,scratch_bytes=extra,accuracy_pct=float((pred.argmax(1)==yte).mean()*100),latency_us=lat)
                    rows.append(r);print(r,flush=True)
                    with out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=r);w.writeheader();w.writerows(rows)
    out.with_suffix('.json').write_text(json.dumps(dict(dataset=a.dataset,train=len(xtr),test=len(xte),epochs=20,seeds=a.seeds,platform=platform.platform(),numpy=np.__version__,compiler=subprocess.check_output(['cc','--version'],text=True).splitlines()[0],protocol='12k training subset; 14x14 average pooled images; 10k official test items; exact integer parity for all C kernels'),indent=2)+'\n')
if __name__=='__main__':main()
