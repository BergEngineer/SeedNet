"""Small end-to-end Python API example: train digits and export exact C99."""
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from seednet import AffineNetwork,IntegerModel,export_pair,pair_memory_report
def main():
 x,y=load_digits(return_X_y=True)
 x,xt,y,yt=train_test_split((x/16).astype(np.float32),y,test_size=.25,stratify=y,random_state=42)
 net=AffineNetwork([64,64,10],[256,None],terms=2,seed=11,block=32)
 net.train(x,y,epochs=20,batch=128,seed=11)
 model=IntegerModel(net,x[:2048],weight_bits=8)
 accuracy=(model.predict_int(model.quantize_input(xt)).argmax(1)==yt).mean()
 out=Path('build/python-pair');out.mkdir(parents=True,exist_ok=True)
 export_pair(model,out/'brain.h',esp32s3=True)
 print(f'Held-out INT32-logit classification accuracy: {accuracy:.2%}')
 print(pair_memory_report(model))
 print(f'Generated {out/"brain.h"}')
if __name__=='__main__':main()
