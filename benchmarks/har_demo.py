"""Export the subject-disjoint UCI HAR tiny profile and ten fixed test windows."""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from seednet import export_stationary
from seednet.stationary import memory_report
from benchmarks.har_eval import CONFIGS,CHANNELS,SHA256,load,train

def main():
 p=argparse.ArgumentParser();p.add_argument('--cache',default='.data/har');p.add_argument('--out',default='examples/arduino_har');p.add_argument('--profile',choices=['balanced','fast','tiny'],default='balanced');a=p.parse_args()
 x,xt,y,yt,s,st=load(a.cache);base=next(c for c in CONFIGS if c[0]=='affine128small_2');bits={'balanced':[4,8],'fast':8,'tiny':4}[a.profile];config=(*base[:-1],bits);model=train(config,x,y,11)
 folder=Path(a.out);folder.mkdir(parents=True,exist_ok=True)
 fuse=4 if a.profile=='balanced' else 16
 export_stationary(model,folder/'brain.h',fuse_width=fuse,indexed=True,arm_dsp=True)
 qx=model.quantize_input(xt);pred=model.predict_int(qx).argmax(1);ref=pred[:10]
 lines=['/* First ten fixed test windows from UCI HAR, DOI 10.24432/C54S4K, CC BY 4.0.', ' * Reyes-Ortiz et al. (2013); transformed by mean pooling, clipping and quantization. */','#ifndef SEEDNET_SAMPLES_H','#define SEEDNET_SAMPLES_H','#include <stdint.h>','#define SAMPLE_COUNT 10','static const int8_t samples[10][192] = {']
 for row in qx[:10]:lines.append('  {'+','.join(map(str,row))+'},')
 lines+=['};','static const uint8_t expected[10] = {'+','.join(map(str,yt[:10]))+'};','static const uint8_t reference[10] = {'+','.join(map(str,ref))+'};','#endif'];(folder/'samples.h').write_text('\n'.join(lines)+'\n')
 info=dict(dataset='UCI HAR, https://doi.org/10.24432/C54S4K, CC BY 4.0',archive_sha256=SHA256,seed=11,dimensions=[192,128,6],pools=[512,None],block=128,terms=2,bits=bits,profile=a.profile,base_epochs=40,qat_epochs=8,train=len(x),test=len(xt),test_accuracy_pct=float(np.mean(pred==yt)*100),balanced_accuracy_pct=float(balanced_accuracy_score(yt,pred)*100),model_bytes=model.data_bytes,input_scale=model.input_scale,activation_max=model.activation_max,output_scale=model.output_scale,channels=CHANNELS,**memory_report(model,fuse,True))
 (folder/'model_info.json').write_text(json.dumps(info,indent=2)+'\n');print(info,flush=True)
if __name__=='__main__':main()
