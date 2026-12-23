"""Export the trained Fashion-MNIST mixed-precision candidates without dataset bytes."""
import argparse,json
from pathlib import Path
import numpy as np
from seednet import AffineNetwork,IntegerModel,export_affine
from benchmarks.affine_eval import data
from seednet.affine import scratch_bytes

def main():
 p=argparse.ArgumentParser();p.add_argument('--cache',default='.data/fashion');p.add_argument('--out',default='examples/fashion_model');a=p.parse_args()
 xtr,xte,ytr,yte=data('fashion',a.cache);root=Path(a.out)
 for block,terms,bits in ((32,1,[4,8]),(64,1,[4,8]),(128,2,[8,8])):
  net=AffineNetwork([196,128,10],[1024,None],terms,11,block).train(xtr,ytr,epochs=20,batch=128,seed=11)
  net.train(xtr,ytr,epochs=8,batch=128,lr=.001,seed=11,qat_bits=bits);m=IntegerModel(net,xtr[:2048],bits);folder=root/(f'block{block}' if terms==1 else f'block{block}_2terms');folder.mkdir(parents=True,exist_ok=True)
  export_affine(m,folder/'brain.h',cache_rows=128,arm_dsp=True)
  pred=m.predict_int(m.quantize_input(xte));report=dict(dataset='Fashion-MNIST, 14x14 average pooled',seed=11,dimensions=[196,128,10],pools=[1024,None],block=block,terms=terms,weight_bits=bits,qat_epochs=8,train=12000,test=10000,accuracy_pct=float((pred.argmax(1)==yte).mean()*100),model_data_bytes=m.data_bytes,activation_bytes=m.activation_bytes,cache_array_bytes=scratch_bytes(m,128),input_scale=m.input_scale,output_scale=m.output_scale)
  (folder/'model_info.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
if __name__=='__main__':main()
