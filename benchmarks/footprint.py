"""Measure standalone x86-64 object sections and GCC stack estimate for one seed.
Not the size of a linked firmware or measured stack high-water mark."""
import csv, subprocess,tempfile
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from seednet import Network,export
from benchmarks.run import CONFIGS
def main():
    X,Y=load_digits(return_X_y=True);X=(X/16).astype(np.float32)
    xtr,_,ytr,_=train_test_split(X,Y,test_size=.25,stratify=Y,random_state=42);rows=[]
    for name,h,b,k in CONFIGS:
        net=Network([64,h,10],b,k,11).train(xtr,ytr,epochs=80,seed=11)
        for q in [False,True]:
            with tempfile.TemporaryDirectory() as work:
                p=Path(work); size,scratch=export(net,p/'model.h',q)
                (p/'predict.c').write_text('#include "model.h"\nvoid predict(const float*x,float*y){seednet_predict(x,y);}\n')
                subprocess.run(['cc','-std=c99','-Os','-fstack-usage','-fno-asynchronous-unwind-tables','-c','predict.c','-o','predict.o'],cwd=p,check=True)
                lines=subprocess.check_output(['size','-A','predict.o'],cwd=p,text=True).splitlines()
                sections={}
                for line in lines:
                    words=line.split()
                    if len(words)==3 and words[0].startswith('.') and words[1].isdigit():sections[words[0]]=int(words[1])
                su=(p/'predict.su').read_text().strip().splitlines();stack=max(int(l.split('\t')[1]) for l in su)
                row=dict(model=name,precision='int8-weight' if q else 'fp32',seed=11,model_data_bytes=size,activation_bytes=scratch,text_bytes=sum(v for n,v in sections.items() if n.startswith('.text')),rodata_bytes=sum(v for n,v in sections.items() if n.startswith('.rodata')),stack_estimate_bytes=stack)
                rows.append(row);print(row,flush=True)
    with open('benchmarks/footprint.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
if __name__=='__main__':main()
