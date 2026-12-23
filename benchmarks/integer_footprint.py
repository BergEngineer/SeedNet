"""Compile selected, trained integer models for Cortex-M0/M4, measure ELF sections.
Requires Zig (`zig cc`), GNU size, nm; does not execute on a physical board.
"""
import argparse,csv,json,os,subprocess,tempfile
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from seednet import Network,IntegerModel,export_integer
from benchmarks.integer_eval import fashion,CONFIGS

def main():
    p=argparse.ArgumentParser();p.add_argument('--zig',default='zig');p.add_argument('--cache',default='.data/fashion');p.add_argument('--out',default='benchmarks/integer_footprint.csv');a=p.parse_args()
    X,Y=load_digits(return_X_y=True);dX,_,dY,_=train_test_split((X/16).astype(np.float32),Y.astype(int),test_size=.25,stratify=Y,random_state=42)
    fX,_,fY,_=fashion(a.cache,12000)
    cases=[('digits',dX,dY,80,['dense128','dense22','dense40','seed4_1280']),('fashion',fX,fY,20,['dense128','dense8','dense13','dense16','seed4_1152','hybrid4'])]
    rows=[]
    for ds,x,y,epochs,selected in cases:
        for name,h,b in CONFIGS[ds]:
            if name not in selected:continue
            model=IntegerModel(Network([x.shape[1],h,10],b,1,11,4).train(x,y,epochs=epochs,batch=128,seed=11),x[:2048])
            with tempfile.TemporaryDirectory() as work:
                folder=Path(work);export_integer(model,folder/'brain.h',branchless=False)
                (folder/'model.c').write_text('#include "brain.h"\nvoid predict(const int8_t*x,int32_t*y){seednet_predict_int8(x,y);}\n')
                for cpu in ['cortex_m0','cortex_m4']:
                    obj=folder/(cpu+'.o')
                    subprocess.run([a.zig,'cc','-target','thumb-freestanding-eabi','-mcpu='+cpu,'-std=c99','-Os','-ffreestanding','-fstack-usage','-c',str(folder/'model.c'),'-o',str(obj)],check=True)
                    raw=subprocess.check_output(['size','-A',str(obj)],text=True)
                    sizes={t[0]:int(t[1]) for line in raw.splitlines() if len(t:=line.split())==3 and t[0].startswith('.') and t[1].isdigit()}
                    undefined=subprocess.check_output(['nm','-u',str(obj)],text=True).strip().replace('\n','; ')
                    su=obj.with_suffix('.su');stack=su.read_text().strip().replace('\n','; ') if su.exists() else 'not reported'
                    row=dict(dataset=ds,model=name,cpu=cpu,model_data_bytes=model.data_bytes,activation_bytes=model.activation_bytes,text_bytes=sizes.get('.text',0),rodata_bytes=sizes.get('.rodata',0),data_bytes=sizes.get('.data',0),bss_bytes=sizes.get('.bss',0),exidx_bytes=sizes.get('.ARM.exidx',0),stack_report=stack.replace(str(folder)+'/', ''),undefined_symbols=undefined)
                    print(row,flush=True);rows.append(row)
    with open(a.out,'w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    Path(a.out).with_suffix('.json').write_text(json.dumps(dict(zig=subprocess.check_output([a.zig,'version'],text=True).strip(),target='thumb-freestanding-eabi',optimization='-Os',seed=11,meaning='relocatable ARM objects; not linked firmware or physical board measurements'),indent=2)+'\n')
if __name__=='__main__':main()
