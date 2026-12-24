"""Compare exact schedules on identical trained models, full holdouts and host C.

No on-target timings. The optional batched S3 path is compiled separately;
this script tests its portable fallback. No retraining per candidate.
"""
import argparse,csv,ctypes as ct,json,os,platform,subprocess,tempfile
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from seednet import AffineNetwork,IntegerModel,export_pair,pair_memory_report
from benchmarks.integer_eval import native_integer,fashion
from benchmarks.har_eval import load
VARIANTS={'table':{},'table_u8':{'unroll':8},'stream_u4':{'strategy':'stream','unroll':4},'direct':{'strategy':'direct'},'batch_u8':{'batch':True,'unroll':8}}
def footprint(folder):
    p=Path(folder);source=p/'footprint.c';source.write_text('#include "model.h"\nvoid predict(const int8_t*x,int32_t*y){seednet_predict_int8(x,y);}\n')
    subprocess.run(['cc','-std=c99','-O3','-ffunction-sections','-fdata-sections','-c',str(source),'-o',str(p/'footprint.o')],check=True)
    sections=subprocess.check_output(['size','-A',str(p/'footprint.o')],text=True).splitlines()
    return sum(int(s.split()[1]) for s in sections if s.startswith('.text')),sum(int(s.split()[1]) for s in sections if s.startswith('.rodata'))
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--datasets',nargs='+',choices=['har','digits','fashion'],default=['har','digits','fashion']);p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--out',type=Path,default=Path('benchmarks/pair_schedule.csv'));a=p.parse_args()
 rows=[];total=0
 for ds in a.datasets:
  if ds=='har':x,xt,y,yt=load('.data/har')[:4];h,b,pool=128,128,512
  elif ds=='digits':
   xx,yy=load_digits(return_X_y=True);x,xt,y,yt=train_test_split((xx/16).astype(np.float32),yy,random_state=42,stratify=yy,test_size=.25);h,b,pool=64,32,256
  else:x,xt,y,yt=fashion('.data/fashion',6000);h,b,pool=64,32,512
  for seed in a.seeds:
   m=AffineNetwork([x.shape[1],h,len(np.unique(y))],[pool,None],2,seed,b);m.train(x,y,epochs=40,batch=128,seed=seed);m.train(x,y,epochs=8,batch=128,lr=.001,seed=seed,qat_bits=8)
   q=IntegerModel(m,x[:2048],8);inp=q.quantize_input(xt);ref=q.predict_int(inp)
   with tempfile.TemporaryDirectory() as work:
    artifacts=[]
    sample=np.ascontiguousarray(inp[:min(450,len(inp))]);scratch=np.empty(q.layers[-1].source.no,np.int32)
    ia=np.ctypeslib.ndpointer(dtype=np.int8,flags='C_CONTIGUOUS');oa=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    for name,options in VARIANTS.items():
     opts=dict(esp32s3=True,**options);strategy=opts.get('strategy','table');d=Path(work)/name;d.mkdir()
     out,_,_,_=native_integer(q,inp,d,exporter=export_pair,**opts);text,rodata=footprint(d)
     np.testing.assert_array_equal(out,ref);mem=pair_memory_report(q,strategy=strategy);total+=len(inp)
     lib=ct.CDLL(str(d/'model.so'));lib.bench.argtypes=[ia,ct.c_uint,ct.c_uint,oa];lib.bench.restype=ct.c_double
     row=dict(dataset=ds,seed=seed,variant=name,samples=len(inp),exact=len(inp),host_median_us=None,model_data_bytes=mem['model_data_bytes']+4,activation_bytes=mem['activation_bytes'],working_arrays_bytes=mem['pair_table_bytes']+mem['tile_scratch_bytes'],route_bytes=mem['route_bytes'],host_object_text_bytes=text,host_object_rodata_bytes=rodata)
     artifacts.append((lib,row,[]))
    rng=np.random.default_rng(seed)
    for _ in range(9):
     for i in rng.permutation(len(artifacts)):
      lib,row,timings=artifacts[i];timings.append(lib.bench(sample,len(sample),128,scratch)/1000)
    for lib,row,timings in artifacts:
     row['host_median_us']=float(np.median(timings));rows.append(row);print(row,flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerows(rows)
 a.out.with_suffix('.json').write_text(json.dumps(dict(exact_sample_comparisons=total,platform=platform.platform(),compiler=subprocess.check_output(['cc','--version'],text=True).splitlines()[0],seeds=a.seeds,datasets=a.datasets,variants=VARIANTS,protocol='Same trained and quantized model for each variant, full holdout logits exact; nine randomized interleaved host timing batches of 128 repeats on up to 450 inputs. Host .text/.rodata reported for a standalone O3 object, not full binary. Batch SIMD path is not executed on host.'),indent=2)+'\n')
if __name__=='__main__':main()
