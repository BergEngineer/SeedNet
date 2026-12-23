"""Generate a reproducible ESP32/Arduino benchmark with identical fixed inputs."""
import argparse,json
from pathlib import Path
import numpy as np
from seednet import export_affine,export_stationary
from seednet.stationary import memory_report
from benchmarks.har_eval import CONFIGS,CHANNELS,load,train

# Same training and held-out split as v1.3. Baselines include near-budget dense INT8/INT4.
MODELS=[('dense9','dense9',8,None),('dense17q4','dense17q4',4,None),('dense32','dense32',8,None),('dense32q4','dense32q4',4,None),('seednet_balanced','affine128small_2',[4,8],4),('seednet_fast','affine128small_2',8,32),('seednet_tiny','affine128small_2',4,16)]

def main():
 p=argparse.ArgumentParser();p.add_argument('--cache',default='.data/har');p.add_argument('--out',default='examples/esp32_benchmark');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 x,xt,y,yt,s,st=load(a.cache)
 # 32 deterministic, evenly spaced samples per class, not selected by model output.
 indices=np.sort(np.concatenate([np.flatnonzero(yt==k)[np.linspace(0,np.sum(yt==k)-1,32,dtype=int)] for k in range(6)]))
 if len(set(map(int,indices)))!=192:raise ValueError('test subset lacks class coverage')
 labels=yt[indices];qref=None;meta=[];ref=[]
 declarations=['#ifndef SEEDNET_BOARD_DATA_H','#define SEEDNET_BOARD_DATA_H','#include <stdint.h>','#include <stddef.h>','#define BENCH_INPUTS 192','#define BENCH_OUTPUTS 6','#define BENCH_SAMPLES 192']
 for name,case,bits,fuse in MODELS:
  c=next(c for c in CONFIGS if c[0]==case);c=(*c[:-1],bits);m=train(c,x,y,11);q=m.quantize_input(xt)
  if qref is None:qref=q[indices].copy()
  else:np.testing.assert_array_equal(qref,q[indices])
  pred=m.predict_int(q);selected=pred[indices];ref.append(selected)
  h=out/(name+'_model.h')
  if fuse is None:export_affine(m,h,arm_dsp=False);scratch=0;act=m.activation_bytes;route=0
  else:export_stationary(m,h,fuse_width=fuse,indexed=True,arm_dsp=False);report=memory_report(m,fuse,True);scratch=report['lut_bytes'];act=report['activation_bytes'];route=report['route_scalar_bytes']
  (out/(name+'.cpp')).write_text(f'#include "{name}_model.h"\nextern "C" __attribute__((noinline)) void {name}_predict(const int8_t*x,int32_t*y){{seednet_predict_int8(x,y);}}\n')
  declarations.append(f'extern "C" void {name}_predict(const int8_t*,int32_t*);')
  row=dict(name=name,seed=11,bits=bits,params_bytes=m.data_bytes,activation_bytes=act,tile_array_bytes=scratch,route_scalar_bytes=route,full_holdout_accuracy_pct=float((pred.argmax(1)==yt).mean()*100),subset_accuracy_pct=float((selected.argmax(1)==labels).mean()*100));meta.append(row);print(row,flush=True)
 declarations += ['/* Fixed, transformed UCI HAR test windows (DOI 10.24432/C54S4K), CC BY 4.0; see README. */','static const int8_t bench_samples[BENCH_SAMPLES][BENCH_INPUTS] = {']
 declarations+=['{'+','.join(map(str,row))+'},' for row in qref];declarations+=['};','static const uint8_t bench_labels[BENCH_SAMPLES]={'+','.join(map(str,labels))+'};']
 for i,m in enumerate(meta):
  declarations += [f'static const int32_t reference_{i}[BENCH_SAMPLES][BENCH_OUTPUTS] = {{']
  declarations += ['{'+','.join(map(str,row))+'},' for row in ref[i]];declarations+=['};']
 declarations+=['typedef void (*PredictFn)(const int8_t*,int32_t*);','struct BenchModel {const char* name; PredictFn fn; unsigned params,activation,table,route; const int32_t (*ref)[BENCH_OUTPUTS];};','static const BenchModel bench_models[]={']
 for i,m in enumerate(meta):declarations.append('{"'+m['name']+'",'+m['name']+'_predict,'+str(m['params_bytes'])+','+str(m['activation_bytes'])+','+str(m['tile_array_bytes'])+','+str(m['route_scalar_bytes'])+',reference_'+str(i)+'},')
 declarations+=['};','#define BENCH_MODELS (sizeof(bench_models)/sizeof(bench_models[0]))','#endif']
 (out/'benchmark_data.h').write_text('\n'.join(declarations)+'\n')
 (out/'metadata.json').write_text(json.dumps(dict(dataset='UCI HAR, DOI 10.24432/C54S4K, CC BY 4.0',seed=11,train=len(x),test=len(xt),test_subjects=sorted(set(map(int,st))),test_indices=indices.tolist(),channels=CHANNELS,subset='32 evenly spaced fixed windows per class, sorted by original test index',models=meta),indent=2)+'\n')
if __name__=='__main__':main()
