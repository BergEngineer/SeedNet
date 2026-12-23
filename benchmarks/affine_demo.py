"""Generate a reproducible INT4/INT8 affine model and ten fixed held-out digits."""
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from seednet import AffineNetwork,IntegerModel,export_affine

def main():
 X,Y=load_digits(return_X_y=True)
 xtr,xte,ytr,yte=train_test_split((X/16).astype(np.float32),Y.astype(int),test_size=.25,stratify=Y,random_state=42)
 net=AffineNetwork([64,128,10],[1024,256],1,11,16).train(xtr,ytr,epochs=80,batch=128,seed=11)
 net.train(xtr,ytr,epochs=8,batch=128,lr=.001,seed=11,qat_bits=[4,8])
 m=IntegerModel(net,xtr,[4,8]);p=Path('examples/arduino_affine');p.mkdir(parents=True,exist_ok=True)
 export_affine(m,p/'brain.h',cache_rows=32,arm_dsp=True)
 x=m.quantize_input(xte[:10]);prediction=m.predict_int(x).argmax(1)
 lines=['/* First ten fixed test digits. */','#ifndef SEEDNET_SAMPLES_H','#define SEEDNET_SAMPLES_H','#include <stdint.h>','#define SAMPLE_COUNT 10','static const int8_t samples[10][64] = {']
 for row in x:lines.append('  {'+','.join(map(str,row))+'},')
 lines+=['};','static const uint8_t expected[10] = {'+','.join(map(str,yte[:10]))+'};','static const uint8_t reference[10] = {'+','.join(map(str,prediction))+'};','#endif']
 (p/'samples.h').write_text('\n'.join(lines)+'\n')
 print('Full test accuracy:',float((m.predict_int(m.quantize_input(xte)).argmax(1)==yte).mean()*100),'model bytes:',m.data_bytes,'demo:',prediction.tolist())
if __name__=='__main__':main()
