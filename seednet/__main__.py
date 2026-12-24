"""Train and export a first model or a custom NPZ classification dataset."""
import argparse,json
from pathlib import Path
import numpy as np
from . import Network,AffineNetwork,IntegerModel,export_integer,export_affine,export_stationary
from .affine import scratch_bytes
from .stationary import memory_report
from .pair import export_pair,pair_memory_report

def load(a):
    if a.npz:
        with np.load(a.npz,allow_pickle=False) as d:
            x=np.asarray(d['x_train'],np.float32);y=np.asarray(d['y_train'])
            if ('x_test' in d)!=('y_test' in d):raise ValueError('x_test and y_test must be supplied together')
            if 'x_test' in d:xt=np.asarray(d['x_test'],np.float32);yt=np.asarray(d['y_test'])
            else:xt=yt=None
    else:
        from sklearn.datasets import load_digits
        x,y=load_digits(return_X_y=True);x=(x/16).astype(np.float32);xt=yt=None
    if not np.isfinite(a.divisor) or a.divisor<=0:raise ValueError('input divisor must be finite and positive')
    x=x/a.divisor
    if xt is not None:xt=xt/a.divisor
    if xt is None:
        from sklearn.model_selection import train_test_split
        x,xt,y,yt=train_test_split(x,y,test_size=.25,stratify=y,random_state=42)
    if x.ndim!=2 or xt.ndim!=2 or x.shape[1]!=xt.shape[1] or not x.shape[1] or not len(x) or not len(xt):raise ValueError('features must be nonempty 2D matrices of equal width')
    if not np.isfinite(x).all() or not np.isfinite(xt).all():raise ValueError('features must be finite')
    if y.shape!=(len(x),) or yt.shape!=(len(xt),) or not np.issubdtype(y.dtype,np.integer) or not np.issubdtype(yt.dtype,np.integer):raise ValueError('labels must be 1D integer arrays')
    labels=np.unique(y);classes=len(labels)
    if classes<2 or not np.array_equal(labels,np.arange(classes)) or np.any(yt<0) or np.any(yt>=classes):raise ValueError('use contiguous class IDs 0..C-1, all represented in training')
    return x,xt,y.astype(int),yt.astype(int),classes

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--npz',help='optional x_train/y_train/x_test/y_test .npz; default scikit-learn digits');p.add_argument('--divisor',type=float,default=1,help='divide custom inputs by this positive value, e.g. 255');p.add_argument('--model',choices=['affine','tile','dense'],default='affine');p.add_argument('--hidden',type=int,default=128);p.add_argument('--pools',default='1024,256',help='two counts, or dense for a dense layer');p.add_argument('--block',type=int,default=16);p.add_argument('--terms',type=int,choices=[1,2],default=1,help='number of procedural tile draws from same pool');p.add_argument('--bits',default='8',help='8, 4, or two comma-separated layer precisions');p.add_argument('--activation-bits',type=int,choices=[6,7,8],default=8);p.add_argument('--schedule',choices=['default','stationary','pair'],default='default');p.add_argument('--pair-strategy',choices=['table','stream','direct'],default='table',help='pair schedule: table, bounded tile stream, or compiled routes');p.add_argument('--pair-unroll',type=int,choices=[1,4,8],default=1);p.add_argument('--pair-compact',action='store_true',help='exact narrow biases and packed table routes');p.add_argument('--pair-batch',action='store_true',help='optional S3 dictionary batching');p.add_argument('--pair-batch-head',action='store_true',help='optional S3 output-head batching');p.add_argument('--pair-wide-batch',action='store_true',help='experimental S3 128-byte row batching');p.add_argument('--fuse-width',type=int,choices=[0,1,4,8,16,32],default=0);p.add_argument('--indexed',action='store_true');p.add_argument('--cache-rows',type=int,default=0,help='affine: 0 or multiple of 32; tile: 0 or hidden width');p.add_argument('--arm-dsp',action='store_true');p.add_argument('--epochs',type=int,default=80);p.add_argument('--qat-epochs',type=int,default=0);p.add_argument('--seed',type=int,default=11);p.add_argument('--out',default='build/seednet');a=p.parse_args(argv)
    if a.hidden<1 or a.epochs<1 or a.qat_epochs<0 or a.seed<0: p.error('invalid training parameters')
    try:
        x,xt,y,yt,classes=load(a)
        bits=[int(s) for s in a.bits.split(',')];bits=bits*2 if len(bits)==1 else bits
        if len(bits)!=2 or any(b not in (4,8) for b in bits):raise ValueError('bits must specify 4 or 8 per layer')
        pools=None if a.model=='dense' else [None if s.strip().lower()=='dense' else int(s) for s in a.pools.split(',')]
        if a.schedule=='stationary' and (a.model!='affine' or a.cache_rows):raise ValueError('stationary schedule requires affine model and cache_rows=0')
        if a.schedule=='pair' and (a.model!='affine' or a.cache_rows or a.terms!=2 or bits!=[8,8] or a.arm_dsp):raise ValueError('pair schedule requires two-term affine INT8 model, cache_rows=0 and no ARM DSP flag')
        if a.schedule!='pair' and (a.pair_strategy!='table' or a.pair_unroll!=1 or a.pair_compact or a.pair_batch or a.pair_batch_head or a.pair_wide_batch):raise ValueError('pair options require pair schedule')
        if a.schedule!='stationary' and (a.fuse_width or a.indexed):raise ValueError('fuse-width/indexed require stationary schedule')
        if a.model=='tile' and a.activation_bits!=8:raise ValueError('legacy tile requires 8-bit activations')
        if a.model=='tile' and bits!=[8,8]:raise ValueError('legacy tile exporter supports only INT8; choose affine for INT4')
        if a.model=='tile' and a.cache_rows not in (0,a.hidden):raise ValueError('legacy tile cache uses entire hidden width; choose cache 0 or hidden width')
        if a.model=='dense' and a.cache_rows:raise ValueError('dense models have no tile cache')
        net=(AffineNetwork([x.shape[1],a.hidden,classes],pools,a.terms,a.seed,a.block) if a.model=='affine' else Network([x.shape[1],a.hidden,classes],pools,a.terms,a.seed,a.block,tile=a.model=='tile'))
        net.train(x,y,epochs=a.epochs,batch=128,seed=a.seed)
        if a.qat_epochs:net.train(x,y,epochs=a.qat_epochs,batch=128,lr=.001,seed=a.seed,qat_bits=bits)
        model=IntegerModel(net,x[:2048],bits,activation_bits=a.activation_bits);qx=model.quantize_input(xt);pred=model.predict_int(qx).argmax(1)
        folder=Path(a.out);folder.mkdir(parents=True,exist_ok=True)
        if a.schedule=='pair':
            export_pair(model,folder/'brain.h',esp32s3=True,strategy=a.pair_strategy,unroll=a.pair_unroll,compact=a.pair_compact,batch=a.pair_batch,batch_head=a.pair_batch_head,wide_batch=a.pair_wide_batch);info=pair_memory_report(model,strategy=a.pair_strategy,compact=a.pair_compact);scratch=info['tile_scratch_bytes']+info['pair_table_bytes'];activation=info['activation_bytes'];route_bytes=0
        elif a.schedule=='stationary':
            export_stationary(model,folder/'brain.h',arm_dsp=a.arm_dsp,fuse_width=a.fuse_width,indexed=a.indexed);info=memory_report(model,a.fuse_width,a.indexed);scratch=info['lut_bytes'];activation=info['activation_bytes'];route_bytes=info['route_scalar_bytes']
        elif a.model=='tile':
            export_integer(model,folder/'brain.h',tile_cache=bool(a.cache_rows),arm_dsp=a.arm_dsp)
            scratch=max((4*(q.source.no+q.source.buckets//q.source.block) for q in model.layers if a.cache_rows and q.source.tile),default=0);activation=model.activation_bytes;route_bytes=0
        else:
            export_affine(model,folder/'brain.h',cache_rows=a.cache_rows,arm_dsp=a.arm_dsp);scratch=scratch_bytes(model,a.cache_rows);activation=model.activation_bytes;route_bytes=0
        report=dict(model=a.model,dimensions=[int(x.shape[1]),a.hidden,classes],bits=bits,activation_bits=a.activation_bits,input_qmax=model.activation_max,schedule=a.schedule,pair_strategy=a.pair_strategy,pair_unroll=a.pair_unroll,fuse_width=a.fuse_width,indexed=a.indexed,pools=pools,terms=a.terms,block=a.block,seed=a.seed,epochs=a.epochs,qat_epochs=a.qat_epochs,train_count=len(x),test_count=len(xt),input_divisor=a.divisor,input_scale=model.input_scale,output_scale=model.output_scale,heldout_accuracy_pct=float(np.mean(pred==yt)*100),model_data_bytes=(info["model_data_bytes"] if a.schedule=="pair" else model.data_bytes),activation_bytes=activation,cache_array_bytes=scratch,route_scalar_bytes=route_bytes)
        if a.schedule=='pair':
            report['stored_route_bytes']=info['route_bytes']
            report['routes_in_code']=a.pair_strategy=='direct'
            report.update(pair_compact=a.pair_compact,pair_batch=a.pair_batch,pair_batch_head=a.pair_batch_head,pair_wide_batch=a.pair_wide_batch,packed_routes=info['packed_routes'],bias_bits=info['bias_bits'],bias_bytes_saved=info['bias_bytes_saved'])
        (folder/'model_info.json').write_text(json.dumps(report,indent=2)+'\n')
        # A small exact-reference smoke test for the first 10 held-out items.
        n=min(len(qx),10);ref=model.predict_int(qx[:n]);ninputs=x.shape[1]
        lines=['#include <stdint.h>','#include <stdio.h>','#include "brain.h"',f'static const int8_t samples[{n}][{ninputs}]={{']
        lines+=['{'+','.join(map(str,row))+'},' for row in qx[:n]];lines+=['};',f'static const int32_t reference[{n}][{classes}]={{']
        lines+=['{'+','.join(map(str,row))+'},' for row in ref];lines+=['};','int main(void){',f'  for(unsigned i=0;i<{n};i++){{ int32_t out[SEEDNET_OUTPUTS]; seednet_predict_int8(samples[i],out); for(unsigned j=0;j<SEEDNET_OUTPUTS;j++)if(out[j]!=reference[i][j])return 1; }}',f'  puts("PASS: {n} samples, exact integer logits"); return 0; }}']
        (folder/'smoke.c').write_text('\n'.join(lines)+'\n')
        print(json.dumps(report,indent=2));print(f'Generated {folder}/brain.h, model_info.json, smoke.c')
    except (ValueError,KeyError,OverflowError) as e:p.error(str(e))
if __name__=='__main__':main()
