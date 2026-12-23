"""Paired exact-kernel and tile-codebook comparison; same splits as v1.0."""
import argparse,csv,json,tempfile,platform,subprocess
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from seednet import Network,IntegerModel
from benchmarks.integer_eval import fashion,native_integer

CASES={
 'digits':[('v10',128,[1024,256],4,False),('tile4',128,[1024,256],4,True),('tile8',128,[1024,256],8,True),('tile16',128,[1024,256],16,True),('tile32',128,[1024,256],32,True)],
 'fashion':[('v10',128,[1024,None],4,False),('tile4',128,[1024,None],4,True),('tile8',128,[1024,None],8,True),('tile16',128,[1024,None],16,True),('tile32',128,[1024,None],32,True)]
}

def data(ds,cache):
    if ds=='digits':
        x,y=load_digits(return_X_y=True);return train_test_split((x/16).astype(np.float32),y.astype(int),test_size=.25,stratify=y,random_state=42)
    return fashion(cache,12000)

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=CASES,required=True);p.add_argument('--cache',default='.data/fashion');p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--out');p.add_argument('--case');a=p.parse_args()
    xtr,xte,ytr,yte=data(a.dataset,a.cache);epochs=80 if a.dataset=='digits' else 20
    rows=[];out=Path(a.out or f'benchmarks/tile_{a.dataset}_v11.csv')
    for name,h,b,block,tile in CASES[a.dataset]:
        if a.case and a.case!=name:continue
        for seed in a.seeds:
            net=Network([xtr.shape[1],h,10],b,1,seed,block,tile=tile).train(xtr,ytr,epochs=epochs,batch=128,seed=seed)
            model=IntegerModel(net,xtr[:2048]);x=model.quantize_input(xte)
            modes=[('direct',{}) ,('cache',{'tile_cache':True})] if tile else [('v10',{}),('unrolled',{'unroll':True})]
            for mode,options in modes:
                with tempfile.TemporaryDirectory() as work:pred,size,activation,lat=native_integer(model,x,work,False,**options)
                cache=max((4*(l.source.no+l.source.buckets//l.source.block) for l in model.layers if tile and getattr(l.source,'tile',False)),default=0) if mode=='cache' else 0
                r=dict(dataset=a.dataset,model=name,block=block,seed=seed,kernel=mode,model_bytes=size,activation_bytes=activation,tile_scratch_bytes=cache,accuracy_pct=float((pred.argmax(1)==yte).mean()*100),latency_us=lat)
                rows.append(r);print(r,flush=True)
                with out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=r);w.writeheader();w.writerows(rows)
    out.with_suffix('.json').write_text(json.dumps(dict(dataset=a.dataset,train=len(xtr),test=len(xte),epochs=epochs,seeds=a.seeds,platform=platform.platform(),numpy=np.__version__,compiler=subprocess.check_output(['cc','--version'],text=True).splitlines()[0],protocol='same train/calibration/test split as v1.0; C exact integer parity for every case'),indent=2)+'\n')
if __name__=='__main__':main()
