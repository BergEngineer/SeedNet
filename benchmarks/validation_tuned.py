"""Choose compact architecture using validation data only; then assess locked test."""
import argparse,csv,json,tempfile
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from seednet import Network,AffineNetwork,IntegerModel,export_affine,export_pair,pair_memory_report
from benchmarks.integer_eval import native_integer,fashion
def train(x,y,ni,o,h,pool,block,seed):
 n=Network([ni,h,o],seed=seed) if not pool else AffineNetwork([ni,h,o],[pool,None],2,seed,block)
 n.train(x,y,epochs=40,batch=128,seed=seed);n.train(x,y,epochs=8,batch=128,lr=.001,seed=seed,qat_bits=8)
 return IntegerModel(n,x[:2048],8)
def assess(m,x,y,pair=False):
 q=m.quantize_input(x)
 with tempfile.TemporaryDirectory() as d:p,_,_,_=native_integer(m,q,d,exporter=export_pair if pair else export_affine,**({'esp32s3':True} if pair else {}))
 mul=round(m.output_scale*8*(1<<31));assert 0<mul<2**31
 z=np.clip((p.astype(np.int64)*mul+(1<<30))>>31,-127,127).astype(np.int32)
 return float((z.argmax(1)==y).mean()*100),(pair_memory_report(m)['model_data_bytes'] if pair else m.data_bytes)+4,len(y)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',choices=['digits','fashion'],required=True);p.add_argument('--cache',default='.data/fashion');p.add_argument('--out',type=Path);a=p.parse_args()
 if a.dataset=='digits':
  xx,yy=load_digits(return_X_y=True);x,xt,y,yt=train_test_split((xx/16).astype(np.float32),yy,random_state=42,stratify=yy,test_size=.25)
  candidates=[(h,b,p) for h in (32,64,96) for b,p in ((4,64),(8,128),(16,256),(32,256),(64,512))]
 else:
  x,xt,y,yt=fashion(a.cache,6000)
  candidates=[(h,b,p) for h in (64,128) for b,p in ((8,256),(16,512),(32,512),(64,1024),(128,1024))]
 ni=x.shape[1];o=len(np.unique(y))
 tr,va,ty,vy=train_test_split(x,y,test_size=.2,stratify=y,random_state=9341)
 rows=[]
 b=train(tr,ty,ni,o,32,None,1,11);baseline,baseb,_=assess(b,va,vy)
 print('baseline validation',baseline,baseb,flush=True)
 for h,block,pool in candidates:
  m=train(tr,ty,ni,o,h,pool,block,11);acc,data,_=assess(m,va,vy,True)
  row=dict(hidden=h,block=block,pool=pool,val_accuracy_pct=acc,model_data_bytes=data)
  rows.append(row);print(row,flush=True)
 feasible=[r for r in rows if r['model_data_bytes']<baseb and r['val_accuracy_pct']>=baseline-1.]
 selected=min(feasible,key=lambda r:(r['model_data_bytes'],-r['val_accuracy_pct'])) if feasible else max([r for r in rows if r['model_data_bytes']<baseb],key=lambda r:(r['val_accuracy_pct'],-r['model_data_bytes']))
 print('selected',selected,flush=True)
 test=[]
 for seed in (11,22,33):
  for name,is_pair in [('dense32',False),('selected_pair',True)]:
   m=train(x,y,ni,o,selected['hidden'] if is_pair else 32,selected['pool'] if is_pair else None,selected['block'] if is_pair else 1,seed)
   acc,data,n=assess(m,xt,yt,is_pair)
   row=dict(model=name,seed=seed,accuracy_int8_pct=acc,model_data_bytes=data,test_samples=n,exact_native=n)
   test.append(row);print(row,flush=True)
 out=a.out or Path(f'benchmarks/validation_tuned_{a.dataset}.json')
 out.write_text(json.dumps({'dataset':a.dataset,'train_samples':len(x),'validation_samples':len(va),'selection_seed':11,'selection_split_seed':9341,'criterion':'Select smallest candidate within 1 percentage point of dense32 validation accuracy and lower data bytes; if none choose highest validation accuracy among smaller candidates. No test-set selection.','baseline_validation_accuracy':baseline,'baseline_data_bytes':baseb,'candidates':rows,'selected':selected,'test':test,'note':'Model bytes include explicit route table and 4-byte INT8 output multiplier. Host C parity, not physical timing.'},indent=2)+'\n')
if __name__=='__main__':main()
