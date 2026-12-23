"""Evaluate the archived ESP-NN/SeedNet models on every official UCI HAR test window.

No retraining or test-derived calibration. Uses generated firmware model C++ with
ESP-NN's ANSI host control and SIMD host fallback, not physical hardware timing.
"""
import argparse,csv,json,re,subprocess,tempfile
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from benchmarks.har_eval import load,SHA256
DRIVER=r'''
#include "benchmark_data.h"
#include <cstdio>
#include <cstdint>
int main(int argc,char**argv){
 if(argc!=3)return 1;
 FILE*in=std::fopen(argv[1],"rb");FILE*out=std::fopen(argv[2],"wb");
 if(!in||!out)return 2;
 alignas(16) int8_t x[BENCH_INPUTS];
 while(std::fread(x,1,sizeof(x),in)==sizeof(x)){
  for(const auto&m:bench_models){int32_t y[BENCH_OUTPUTS];m.fn(x,y);
    if(std::fwrite(y,sizeof(int32_t),BENCH_OUTPUTS,out)!=BENCH_OUTPUTS)return 3;
  }
 }
 if(!std::feof(in))return 4;
 std::fclose(in);std::fclose(out);return 0;
}
'''
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sketch',type=Path,required=True);p.add_argument('--cache',default='.data/har');p.add_argument('--out',type=Path,default=Path('benchmarks/espnn_full_holdout.csv'));p.add_argument('--sanitize',action='store_true');a=p.parse_args()
 s=a.sketch.resolve();l=s/'src/espnn';meta=json.loads((s/'metadata.json').read_text());names=[m['name'] for m in meta['models']]
 _,xt,_,yt,_,st=load(a.cache)
 h=(s/'benchmark_data.h').read_text()
 scales={float(re.search(r'#define SEEDNET_INPUT_SCALE (\S+)',f.read_text())[1]) for f in s.glob('*_model.h')}
 assert len(scales)==1
 q=np.clip(np.rint(xt.astype(np.float64)/scales.pop()),-127,127).astype(np.int8)
 indices=np.asarray(meta['test_indices'])
 samples=np.asarray([[int(x) for x in line.strip('{},').split(',')] for line in re.search(r'bench_samples\[BENCH_SAMPLES\]\[BENCH_INPUTS\] = \{\n(.*?)\n\};',h,re.S)[1].splitlines()],dtype=np.int8)
 np.testing.assert_array_equal(q[indices],samples)
 with tempfile.TemporaryDirectory() as d:
  d=Path(d);(d/'main.cpp').write_text(DRIVER);(d/'input.bin').write_bytes(q.tobytes())
  flags=['-O2','-ffunction-sections','-fdata-sections']+(['-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer','-no-pie'] if a.sanitize else [])
  subprocess.run(['cc',*flags,'-I'+str(l),'-c',str(l/'fully_connected/esp_nn_fully_connected_ansi.c'),'-o',str(d/'ansi.o')],check=True)
  subprocess.run(['g++','-std=c++11',*flags,'-Wl,--gc-sections','-I'+str(l),'-I'+str(s),*map(str,s.glob('*.cpp')),str(d/'main.cpp'),str(d/'ansi.o'),'-o',str(d/'driver')],check=True)
  subprocess.run([str(d/'driver'),str(d/'input.bin'),str(d/'out.bin')],check=True)
  logits=np.fromfile(d/'out.bin',dtype='<i4').reshape(len(yt),len(names),6)
 for i,name in enumerate(names):
  m=re.search(r'\{"'+re.escape(name)+r'",\w+,[^\n]*?,reference_(\d+)\}',h)
  idx=m[1];r=re.search(r'static const int32_t reference_'+idx+r'\[BENCH_SAMPLES\]\[BENCH_OUTPUTS\] = \{\n(.*?)\n\};',h,re.S)[1]
  ref=np.array([[int(v) for v in x.strip('{},').split(',')] for x in r.splitlines()],dtype=np.int32)
  np.testing.assert_array_equal(logits[indices,i],ref)
 base=names.index('seednet_fast');dense=names.index('dense32');rows=[]
 for i,name in enumerate(names):
  pred=logits[:,i].argmax(1);eq=np.all(logits[:,i]==logits[:,base],axis=1).sum();ed=np.all(logits[:,i]==logits[:,dense],axis=1).sum()
  if name.startswith('fast_'):assert eq==len(yt),name
  if name=='espnn_dense32':assert ed==len(yt),name
  rows.append(dict(model=name,seed=meta['seed'],full_holdout_samples=len(yt),correct=int((pred==yt).sum()),accuracy_pct=float((pred==yt).mean()*100),balanced_accuracy_pct=float(balanced_accuracy_score(yt,pred)*100),subset_exact=192,exact_vs_fast=int(eq),exact_vs_dense32=int(ed)))
 a.out.parent.mkdir(parents=True,exist_ok=True)
 with a.out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 a.out.with_suffix('.json').write_text(json.dumps({'dataset_sha256':SHA256,'test_subjects':sorted(set(map(int,st))),'quantization':'fixed firmware Q31 multipliers and 0.125 output LSB; no retraining','host_sanitized':a.sanitize,'note':'No physical timing; official ANSI host path and scalar fallback for SIMD'},indent=2)+'\n')
 print(*rows,sep='\n')
if __name__=='__main__':main()
