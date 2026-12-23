"""Reproducible, fair integer inference comparison on digits and Fashion-MNIST."""
import argparse, csv, ctypes as ct, gzip, hashlib, json, platform, subprocess, tempfile, urllib.request
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from seednet import Network, IntegerModel, export_integer

FASHION_URL='https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/'
FILES={ 'train-images-idx3-ubyte.gz':'8d4fb7e6c68d591d4c3dfef9ec88bf0d', 'train-labels-idx1-ubyte.gz':'25c81989df183df01b3e8a0aad5dffbe', 't10k-images-idx3-ubyte.gz':'bef4ecab320f06d8554ea6380940ec79', 't10k-labels-idx1-ubyte.gz':'bb300cfdad3c16e7a12a480ee83cd310' }
# Official checksums from https://github.com/zalandoresearch/fashion-mnist

def fashion(cache, train_size, *, url=FASHION_URL, files=FILES):
    cache=Path(cache); cache.mkdir(parents=True,exist_ok=True)
    for name,digest in files.items():
        path=cache/name
        if not path.exists():
            with urllib.request.urlopen(url+name,timeout=120) as response:
                data=response.read()
            if hashlib.md5(data).hexdigest()!=digest:raise ValueError('checksum mismatch: '+name)
            path.write_bytes(data)
        elif hashlib.md5(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('checksum mismatch: '+name)
    def read(prefix):
        with gzip.open(cache/(prefix+'-images-idx3-ubyte.gz'),'rb') as f:raw=f.read()
        with gzip.open(cache/(prefix+'-labels-idx1-ubyte.gz'),'rb') as f:labels=f.read()
        magic,n,h,w=np.frombuffer(raw[:16],dtype='>u4');lm,ln=np.frombuffer(labels[:8],dtype='>u4')
        if (magic,lm,h,w,n)!=(2051,2049,28,28,ln):raise ValueError('invalid IDX')
        x=np.frombuffer(raw[16:],dtype=np.uint8).reshape(n,14,2,14,2).mean(axis=(2,4),dtype=np.float32).reshape(n,196)/255
        y=np.frombuffer(labels[8:],dtype=np.uint8).astype(int)
        return x,y
    xtr,ytr=read('train'); xte,yte=read('t10k')
    if train_size<len(xtr):xtr,_,ytr,_=train_test_split(xtr,ytr,train_size=train_size,random_state=42,stratify=ytr)
    return xtr,xte,ytr,yte

def native_integer(model,x,folder,branchless=True,exporter=None,**options):
    folder=Path(folder); size,scratch=(export_integer(model,folder/'model.h',branchless=branchless,**options) if exporter is None else exporter(model,folder/'model.h',**options))
    (folder/'runner.c').write_text('''#include "model.h"
#include <time.h>
void predict(const int8_t*x,int32_t*y){seednet_predict_int8(x,y);}
double bench(const int8_t*x,unsigned n,unsigned repeat,int32_t*y){
  struct timespec a,b; volatile uint32_t sink=0;
  clock_gettime(CLOCK_MONOTONIC,&a);
  for(unsigned r=0;r<repeat;r++) for(unsigned i=0;i<n;i++){
    seednet_predict_int8(x+i*SEEDNET_INPUTS,y); sink+=(uint32_t)y[(i+r)%SEEDNET_OUTPUTS];
  }
  clock_gettime(CLOCK_MONOTONIC,&b);
  return ((b.tv_sec-a.tv_sec)*1e9+(b.tv_nsec-a.tv_nsec))/(n*repeat);
}''')
    lib=folder/'model.so'; subprocess.run(['cc','-std=c99','-D_POSIX_C_SOURCE=200809L','-O3','-fPIC','-shared',str(folder/'runner.c'),'-o',str(lib)],check=True)
    obj=ct.CDLL(str(lib.resolve())); ia=np.ctypeslib.ndpointer(dtype=np.int8,flags='C_CONTIGUOUS'); oa=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    obj.predict.argtypes=[ia,oa]; obj.predict.restype=None; obj.bench.argtypes=[ia,ct.c_uint,ct.c_uint,oa]; obj.bench.restype=ct.c_double
    x=np.ascontiguousarray(x,dtype=np.int8); out=np.empty((len(x),model.layers[-1].source.no),np.int32)
    for i in range(len(x)):obj.predict(x[i],out[i])
    np.testing.assert_array_equal(out,model.predict_int(x))
    subset=np.ascontiguousarray(x[:min(450,len(x))]); scratch_out=out[0].copy()
    lat=np.median([obj.bench(subset,len(subset),8,scratch_out) for _ in range(5)])/1000
    return out, size,scratch,float(lat)

CONFIGS={
 'digits':[('dense128',128,None),('dense8',8,None),('dense14',14,None),('dense22',22,None),('dense29',29,None),('dense40',40,None),('seed4_320',128,[256,64]),('seed4_640',128,[512,128]),('seed4_1280',128,[1024,256]),('hybrid4',128,[512,None])],
 'fashion':[('dense128',128,None),('dense8',8,None),('dense13',13,None),('dense14',14,None),('dense16',16,None),('dense32',32,None),('seed4_1152',128,[1024,128]),('seed4_2304',128,[2048,256]),('hybrid4',128,[1024,None])]
}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=CONFIGS,required=True);p.add_argument('--cache',default='.data/fashion');p.add_argument('--train-size',type=int,default=12000);p.add_argument('--epochs',type=int,default=30);p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--out');p.add_argument('--model');args=p.parse_args()
    if args.dataset=='digits':
        X,Y=load_digits(return_X_y=True);xtr,xte,ytr,yte=train_test_split((X/16).astype(np.float32),Y.astype(int),test_size=.25,stratify=Y,random_state=42)
    else:xtr,xte,ytr,yte=fashion(args.cache,args.train_size)
    outpath=Path(args.out or f'benchmarks/integer_{args.dataset}.csv'); rows=[]
    calibration=xtr[:min(len(xtr),2048)]
    for name,h,b in CONFIGS[args.dataset]:
        if args.model and name!=args.model:continue
        for seed in args.seeds:
            net=Network([xtr.shape[1],h,10],b,1,seed,4);net.train(xtr,ytr,epochs=args.epochs,batch=128,seed=seed)
            iq=IntegerModel(net,calibration);x=iq.quantize_input(xte)
            with tempfile.TemporaryDirectory() as d:pred,size,scratch,lat=native_integer(iq,x,d)
            old_lat=lat
            if b is not None:
                with tempfile.TemporaryDirectory() as d:old_pred,_,_,old_lat=native_integer(iq,x,d,branchless=False)
                np.testing.assert_array_equal(pred,old_pred)
            row=dict(dataset=args.dataset,model=name,seed=seed,model_data_bytes=size,activation_bytes=scratch,accuracy_fp32_pct=float((net.predict(xte).argmax(1)==yte).mean()*100),accuracy_integer_pct=float((pred.argmax(1)==yte).mean()*100),latency_branchless_us=lat,latency_us=old_lat,train=len(xtr),test=len(xte))
            rows.append(row); print(row,flush=True)
            with outpath.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerows(rows)
    outpath.with_suffix('.json').write_text(json.dumps(dict(dataset=args.dataset,train=len(xtr),test=len(xte),epochs=args.epochs,train_subset_seed=42,calibration=len(calibration),batch=128,seeds=args.seeds,platform=platform.platform(),numpy=np.__version__,compiler=subprocess.check_output(['cc','--version'],text=True).splitlines()[0], timing='C branch kernel default; alternate branchless column; median five batches of up to 450 inputs'),indent=2)+'\n')
if __name__=='__main__':main()
