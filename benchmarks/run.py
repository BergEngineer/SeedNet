"""Reproduce the fixed comparison: python -m benchmarks.run."""
import argparse, csv, ctypes as ct, json, os, platform, subprocess, tempfile, time
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from seednet import Network, export
CONFIGS=[
 ('dense128',128,None,1),('dense10',10,None,1),('dense11',11,None,1),('dense14',14,None,1),('dense40',40,None,1),
 ('seed1_640',128,[512,128],1),('seed2_640',128,[512,128],2),
 ('seed1_320',128,[256,64],1),('seed2_320',128,[256,64],2)]
def native(net,quant,x,folder,branchless=False,fast_blocks=False):
    folder=Path(folder);header=folder/'model.h';size,scratch=export(net,header,quant,branchless,fast_blocks)
    (folder/'runner.c').write_text('''#include "model.h"
#include <time.h>
void predict(const float*x,float*y){seednet_predict(x,y);}
double bench(const float*x,unsigned n,unsigned repeat,float*y){
  struct timespec a,b;
  volatile float sink=0;
  clock_gettime(CLOCK_MONOTONIC,&a);
  for(unsigned r=0;r<repeat;r++) for(unsigned i=0;i<n;i++){
    seednet_predict(x+i*SEEDNET_INPUTS,y);
    sink+=y[(i+r)%SEEDNET_OUTPUTS];
  }
  clock_gettime(CLOCK_MONOTONIC,&b);
  return ((b.tv_sec-a.tv_sec)*1e9+(b.tv_nsec-a.tv_nsec))/(n*repeat);
}
''')
    lib=folder/'model.so'
    subprocess.run(['cc','-std=c99','-D_POSIX_C_SOURCE=200809L','-O3','-ffp-contract=off','-fPIC','-shared',str(folder/'runner.c'),'-o',str(lib)],check=True)
    obj=ct.CDLL(str(lib.resolve()))
    arr=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    obj.predict.argtypes=[arr,arr];obj.predict.restype=None
    obj.bench.argtypes=[arr,ct.c_uint,ct.c_uint,arr];obj.bench.restype=ct.c_double
    out=np.empty((len(x),net.layers[-1].no),np.float32)
    for i in range(len(x)):obj.predict(x[i],out[i])
    ref=net.predict(x,quant)
    np.testing.assert_allclose(out,ref,rtol=3e-4,atol=5e-4)
    error=float(np.max(np.abs(out-ref)))
    lat=np.median([obj.bench(x,len(x),12,out[0]) for _ in range(5)])/1000
    return size,scratch,float(lat),error
def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=80);p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--out',default='benchmarks/results.csv');args=p.parse_args()
    X,Y=load_digits(return_X_y=True);X=(X/16).astype(np.float32);Y=Y.astype(int)
    xtr,xte,ytr,yte=train_test_split(X,Y,test_size=.25,stratify=Y,random_state=42)
    xte=np.ascontiguousarray(xte);rows=[]
    for name,h,b,k in CONFIGS:
        for seed in args.seeds:
            net=Network([64,h,10],b,k,seed);net.train(xtr,ytr,epochs=args.epochs,seed=seed)
            for quant in [False,True]:
                # Unique shared library path for every model, avoiding loader caching.
                with tempfile.TemporaryDirectory() as work:
                    size,scratch,lat,err=native(net,quant,xte,work)
                acc=float(np.mean(net.predict(xte,quant).argmax(1)==yte))*100
                # bench() reuses first output row; accuracy is computed on Python logits,
                # all C predictions checked against Python before timing.
                row=dict(model=name,precision='int8-weight' if quant else 'fp32',seed=seed,accuracy_pct=acc,model_data_bytes=size,activation_bytes=scratch,connections=64*h+h*10,latency_us=lat,max_logit_error=err)
                rows.append(row);print(row,flush=True)
    with open(args.out,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    Path(args.out).with_suffix('.json').write_text(json.dumps(dict(platform=platform.platform(),processor=platform.processor(),python=platform.python_version(),numpy=np.__version__,compiler=subprocess.check_output(['cc','--version'],text=True).splitlines()[0],epochs=args.epochs,seeds=args.seeds,train=len(xtr),test=len(xte),split_seed=42),indent=2)+'\n')
if __name__=='__main__':main()
