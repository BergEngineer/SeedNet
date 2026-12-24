"""Lossless compact Pair profiles and stronger dense controls on fixed holdouts.

Raw INT32 logits are checked against the exact Python reference for every
sample. Timing uses the same additional final INT8 quantizer for all profiles.
Host measurements are not silicon timing or linked firmware footprints.
"""
import argparse,csv,ctypes as ct,json,platform,subprocess,tempfile
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from seednet import AffineNetwork,Network,IntegerModel,export_affine,export_pair,pair_memory_report
from benchmarks.integer_eval import native_integer,fashion
from benchmarks.har_eval import load

PAIR_OPTIONS={
    'pair':{},
    'pair_compact':{'compact':True},
    'pair_head':{'batch_head':True,'wide_batch':True},
    'pair_fast':{'batch':True,'batch_head':True,'wide_batch':True},
    'pair_fast_compact':{'batch':True,'batch_head':True,'wide_batch':True,'compact':True},
    'pair_direct_compact':{'strategy':'direct','compact':True,'batch':True,'batch_head':True,'wide_batch':True},
}
def dense_bytes(ni,h,o,bits):
    return (ni*h*bits+7)//8+(h*o*bits+7)//8+4*(h+o)+8
def near_width(ni,o,bits,budget):
    if dense_bytes(ni,1,o,bits)>budget:raise ValueError('budget too small for one dense neuron')
    h=1
    while dense_bytes(ni,h+1,o,bits)<=budget:h+=1
    return h
def train(x,y,seed,hidden,pool=None,block=32,bits=8):
    dims=[x.shape[1],hidden,len(np.unique(y))]
    n=AffineNetwork(dims,[pool,None],2,seed,block) if pool else Network(dims,seed=seed)
    n.train(x,y,epochs=40,batch=128,seed=seed)
    n.train(x,y,epochs=8,batch=128,lr=.001,seed=seed,qat_bits=bits)
    return IntegerModel(n,x[:2048],bits)
def dense_profiles(ni,o,budget):
    return [('dense32',32,8),('dense_near',near_width(ni,o,8,budget),8),
            ('dense4_near',near_width(ni,o,4,budget),4),('dense4_32',32,4)]
def datasets(names):
    for ds in names:
        if ds=='har':yield ds,load('.data/har')[:4],(128,128,512)
        elif ds=='digits':
            xx,yy=load_digits(return_X_y=True)
            yield ds,train_test_split((xx/16).astype(np.float32),yy,random_state=42,stratify=yy,test_size=.25),(64,32,256)
        else:yield ds,fashion('.data/fashion',6000),(64,32,512)
def q31(z,mul):
    return np.clip((z.astype(np.int64)*mul+(1<<30))>>31,-127,127).astype(np.int32)
def measure(model,inputs,labels,path,options,pair):
    d=Path(path);d.mkdir()
    exporter=export_pair if pair else export_affine
    opts=dict(esp32s3=True,**options) if pair else {}
    raw,_,_,_=native_integer(model,inputs,d,exporter=exporter,**opts)
    mul=round(model.output_scale*8*(1<<31));assert 0<mul<2**31
    src=d/'measure.c'
    src.write_text('#include "model.h"\n#include <time.h>\n'
      'static inline void predict8(const int8_t*x,int32_t*y){seednet_predict_int8(x,y);'
      f'for(unsigned j=0;j<SEEDNET_OUTPUTS;j++){{int64_t a=((int64_t)y[j]*{mul}+INT64_C(1073741824))>>31;y[j]=a>127?127:a<-127?-127:(int32_t)a;}}}}\n'
      'void predict(const int8_t*x,int32_t*y){predict8(x,y);}\n'
      'double bench(const int8_t*x,unsigned n,unsigned repeat,int32_t*y){struct timespec a,b;volatile uint32_t sink=0;'
      'clock_gettime(CLOCK_MONOTONIC,&a);for(unsigned r=0;r<repeat;r++)for(unsigned i=0;i<n;i++){'
      'predict8(x+i*SEEDNET_INPUTS,y);sink+=(uint32_t)y[(i+r)%SEEDNET_OUTPUTS];}'
      'clock_gettime(CLOCK_MONOTONIC,&b);return ((b.tv_sec-a.tv_sec)*1e9+(b.tv_nsec-a.tv_nsec))/(n*repeat);}\n')
    flags=['cc','-std=c99','-D_POSIX_C_SOURCE=200809L','-O3']
    subprocess.run(flags+['-fPIC','-shared',str(src),'-o',str(d/'measure.so')],check=True)
    lib=ct.CDLL(str((d/'measure.so').resolve()))
    ia=np.ctypeslib.ndpointer(dtype=np.int8,flags='C_CONTIGUOUS');oa=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    lib.predict.argtypes=[ia,oa];lib.predict.restype=None
    lib.bench.argtypes=[ia,ct.c_uint,ct.c_uint,oa];lib.bench.restype=ct.c_double
    expected=q31(raw,mul);actual=np.empty_like(expected)
    for i,x in enumerate(inputs):lib.predict(x,actual[i])
    np.testing.assert_array_equal(actual,expected)
    # Independent size-optimized portable callable object, excluding timer/harness.
    (d/'footprint.c').write_text(src.read_text().split('double bench')[0])
    subprocess.run(['cc','-std=c99','-Os','-ffunction-sections','-fdata-sections','-c',str(d/'footprint.c'),'-o',str(d/'footprint.o')],check=True)
    sections=subprocess.check_output(['size','-A',str(d/'footprint.o')],text=True).splitlines()
    section=lambda prefix:sum(int(s.split()[1]) for s in sections if s.startswith(prefix))
    m=pair_memory_report(model,strategy=options.get('strategy','table'),compact=options.get('compact',False)) if pair else None
    data=m['model_data_bytes']+4 if pair else model.data_bytes+4
    row=dict(samples=len(inputs),exact_raw=len(inputs),exact_int8=len(inputs),accuracy_pct=float((actual.argmax(1)==labels).mean()*100),
      model_data_bytes=data,activation_bytes=m['activation_bytes'] if pair else model.activation_bytes,
      tile_array_bytes=m['pair_table_bytes']+m['tile_scratch_bytes'] if pair else 0,
      route_bytes=m['route_bytes'] if pair else 0,bias_bytes_saved=m['bias_bytes_saved'] if pair else 0,
      host_object_text_bytes=section('.text'),host_object_rodata_bytes=section('.rodata'),host_object_data_bytes=section('.data'))
    return lib,row

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--datasets',nargs='+',choices=['har','digits','fashion'],default=['har','digits','fashion']);p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--out',type=Path,default=Path('benchmarks/performance_lab.csv'));a=p.parse_args()
    rows=[]
    for ds,(x,xt,y,yt),(h,b,pool) in datasets(a.datasets):
        for seed in a.seeds:
            m=train(x,y,seed,h,pool,b);budget=pair_memory_report(m,compact=True)['model_data_bytes']+4
            profiles=[(n,m,opts,h,8,True) for n,opts in PAIR_OPTIONS.items()]
            profiles += [(n,train(x,y,seed,w,bits=bits),{},w,bits,False) for n,w,bits in dense_profiles(x.shape[1],len(np.unique(y)),budget)]
            with tempfile.TemporaryDirectory() as work:
                arts=[]
                for name,model,opts,width,bits,pair in profiles:
                    inputs=np.ascontiguousarray(model.quantize_input(xt))
                    lib,row=measure(model,inputs,yt,Path(work)/name,opts,pair)
                    sample=inputs[:min(450,len(inputs))];scratch=np.empty(len(np.unique(y)),np.int32)
                    row=dict(dataset=ds,seed=seed,variant=name,hidden=width,weight_bits=bits,budget_bytes=budget,**row)
                    arts.append((lib,row,sample,scratch,[]))
                rng=np.random.default_rng(seed)
                for _ in range(7):
                    for i in rng.permutation(len(arts)):
                        lib,row,xx,scratch,times=arts[i];times.append(lib.bench(xx,len(xx),128,scratch)/1000)
                for _,row,_,_,times in arts:
                    row['host_median_us']=float(np.median(times));row['host_min_us']=min(times);row['host_max_us']=max(times)
                    rows.append(row);print(row,flush=True)
            a.out.parent.mkdir(parents=True,exist_ok=True)
            with a.out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerows(rows)
    a.out.with_suffix('.json').write_text(json.dumps(dict(datasets=a.datasets,seeds=a.seeds,profiles=PAIR_OPTIONS,
        exact_raw=sum(r['exact_raw'] for r in rows),exact_int8=sum(r['exact_int8'] for r in rows),
        compiler=subprocess.check_output(['cc','--version'],text=True).splitlines()[0],platform=platform.platform(),numpy=np.__version__,
        protocol='Same weights for all Pair profiles. Fixed official HAR subject-disjoint / Digits split / Fashion 6000 training subset. Dense comparators retrained with 40+8 epochs; near widths derived exclusively from compact Pair byte budget, not test accuracy. Full raw INT32 and final INT8 parity; seven interleaved timing rounds of 128 repeats, at most 450 inputs. Host portable O3 kernel plus Q31 output; Os object excludes timing harness. INT4 is packed portable C, not a vendor-optimized INT8 kernel. No physical timing or energy claim.'),indent=2)+'\n')
if __name__=='__main__':main()
