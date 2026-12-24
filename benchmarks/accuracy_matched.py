"""Select dense baselines on training validation only, then evaluate locked test.

Architecture search is predeclared. HAR validation splits by subject. The target
is at most one percentage point below the compact Pair validation accuracy;
a validation match does not imply a match on the independent test set.
"""
import argparse,json,tempfile
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupShuffleSplit,train_test_split
from benchmarks.performance_lab import datasets,train,dense_bytes,q31
from benchmarks.har_eval import load
from benchmarks.integer_eval import native_integer
from seednet import export_affine,export_pair,pair_memory_report
WIDTHS=(4,8,12,16,24,32,48,64)
SEEDS=(11,22,33)
def score(model,x,y):
    q=model.quantize_input(x);z=model.predict_int(q)
    mul=round(model.output_scale*8*(1<<31));assert 0<mul<2**31
    return float((q31(z,mul).argmax(1)==y).mean()*100)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--datasets',nargs='+',choices=['har','digits','fashion'],default=['har','digits','fashion']);p.add_argument('--out',type=Path,default=Path('benchmarks/accuracy_matched.json'));a=p.parse_args()
    report={'selection_seed':11,'split_seed':9341,'width_grid':WIDTHS,'seeds':SEEDS,'tolerance_pp':1.0,
      'criterion':'For INT8 and INT4 independently choose the smallest model within 1 pp of Pair validation accuracy (or higher). If none, choose highest validation accuracy, explicitly mark target missed. Retrain on full training split with 3 seeds before evaluating locked test. HAR train/validation subject-disjoint; digits/fashion stratified. No test-based selection.',
      'datasets':{}}
    for ds,(x,xt,y,yt),(h,b,pool) in datasets(a.datasets):
        ix=np.arange(len(y))
        if ds=='har':
            groups=load('.data/har')[4];tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=9341).split(ix,y,groups))
            assert not set(groups[tr])&set(groups[va])
        else:tr,va=train_test_split(ix,test_size=.2,stratify=y,random_state=9341)
        pair=train(x[tr],y[tr],11,h,pool,b);target=score(pair,x[va],y[va])
        candidates=[];chosen={}
        for bits in (8,4):
            group=[]
            for width in WIDTHS:
                model=train(x[tr],y[tr],11,width,bits=bits)
                row=dict(bits=bits,hidden=width,model_data_bytes=dense_bytes(x.shape[1],width,len(np.unique(y)),bits),validation_accuracy_pct=score(model,x[va],y[va]))
                group.append(row);candidates.append(row);print(ds,row,flush=True)
            feasible=[r for r in group if r['validation_accuracy_pct']>=target-1.]
            pick=min(feasible,key=lambda r:(r['model_data_bytes'],-r['validation_accuracy_pct'])) if feasible else max(group,key=lambda r:(r['validation_accuracy_pct'],-r['model_data_bytes']))
            chosen[str(bits)]=dict(pick,validation_target_met=bool(feasible))
        test=[]
        for seed in SEEDS:
            for name,bits,width in [('pair_compact',8,h),('dense8_selected',8,chosen['8']['hidden']),('dense4_selected',4,chosen['4']['hidden'])]:
                is_pair=name=='pair_compact'
                m=train(x,y,seed,width,pool if is_pair else None,b,bits)
                q=m.quantize_input(xt)
                with tempfile.TemporaryDirectory() as d:
                    pred,_,_,_=native_integer(m,q,d,exporter=export_pair if is_pair else export_affine,**({'compact':True} if is_pair else {}))
                data=(pair_memory_report(m,compact=True)['model_data_bytes'] if is_pair else m.data_bytes)+4
                mul=round(m.output_scale*8*(1<<31));assert 0<mul<2**31
                r=dict(variant=name,seed=seed,hidden=width,bits=bits,model_data_bytes=data,full_test_accuracy_pct=float((q31(pred,mul).argmax(1)==yt).mean()*100),exact_raw=len(yt))
                test.append(r);print(ds,r,flush=True)
        report['datasets'][ds]=dict(train_samples=len(tr),validation_samples=len(va),full_train_samples=len(x),test_samples=len(yt),pair_validation_accuracy_pct=target,candidates=candidates,selected=chosen,test=test)
        if ds=='har':report['datasets'][ds].update(train_subjects=sorted(set(map(int,groups[tr]))),validation_subjects=sorted(set(map(int,groups[va]))))
        a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
