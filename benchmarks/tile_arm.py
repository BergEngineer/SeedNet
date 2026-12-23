"""Compare v1.0 versus signed tile kernels on real emulated Cortex-M4 code."""
import argparse,csv,json,tempfile,subprocess
from pathlib import Path
import numpy as np
from seednet import Network,IntegerModel,export_integer
from benchmarks.tile_eval import CASES,data
from benchmarks.arm_emulation import ThumbRunner

LAYOUT='ENTRY(predict)\nSECTIONS { . = 0x10000; .text : { *(.text*) } .rodata : { *(.rodata*) } .data : { *(.data*) } .bss : { *(.bss*) } /DISCARD/ : { *(.ARM.exidx*) *(.ARM.extab*) *(.comment*) } }\n'

def main():
    p=argparse.ArgumentParser();p.add_argument('--zig',default='zig');p.add_argument('--cache',default='.data/fashion');p.add_argument('--out',default='benchmarks/tile_arm_v11.csv');a=p.parse_args();rows=[]
    for ds in ('digits','fashion'):
        xtr,xte,ytr,yte=data(ds,a.cache);epochs=80 if ds=='digits' else 20
        xt=xte if ds=='digits' else xte[:256]
        for name,h,b,block,tile in CASES[ds]:
            if name=='tile4':continue
            model=IntegerModel(Network([xtr.shape[1],h,10],b,1,11,block,tile=tile).train(xtr,ytr,epochs=epochs,batch=128,seed=11),xtr[:2048])
            inputs=model.quantize_input(xt);ref=model.predict_int(inputs)
            for mode in (('direct','cache','direct_dsp','cache_dsp') if tile and block>=16 else (('direct','cache') if tile else ('v10',))):
                with tempfile.TemporaryDirectory() as work:
                    folder=Path(work);export_integer(model,folder/'brain.h',tile_cache=mode.startswith('cache'),arm_dsp=mode.endswith('_dsp'),tile_specialized=True)
                    (folder/'model.c').write_text('#include "brain.h"\nvoid predict(const int8_t*x,int32_t*y){seednet_predict_int8(x,y);}\n');(folder/'layout.ld').write_text(LAYOUT)
                    elf=folder/'model.elf'
                    subprocess.run([a.zig,'cc','-target','thumb-freestanding-eabi','-mcpu=cortex_m4','-Os','-ffreestanding','-fno-unwind-tables','-fno-asynchronous-unwind-tables','-nostdlib','-Wl,-e,predict','-Wl,-T,'+str(folder/'layout.ld'),str(folder/'model.c'),'-o',str(elf)],check=True)
                    runner=ThumbRunner(elf);counter=ThumbRunner(elf);instructions,stack,out=counter.count(inputs[0],len(ref[0]));np.testing.assert_array_equal(out,ref[0]);assert instructions>0
                    for i,v in enumerate(inputs):np.testing.assert_array_equal(runner.predict(v,len(ref[i])),ref[i])
                    row=dict(dataset=ds,model=name,kernel=mode,seed=11,samples_exact=len(inputs),instructions=instructions,stack_bytes=stack,text_bytes=runner.sizes.get('.text',0),rodata_bytes=runner.sizes.get('.rodata',0),model_bytes=model.data_bytes)
                    rows.append(row);print(row,flush=True)
    with open(a.out,'w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    Path(a.out).with_suffix('.json').write_text(json.dumps(dict(zig=subprocess.check_output([a.zig,'version'],text=True).strip(),cpu='cortex_m4',unicorn='2.1.4',seed=11,meaning='real linked Thumb code in functional emulation; instructions and kernel stack on first input; exact logits across all 450 Digits and first 256 Fashion test items per kernel; not physical timing or energy'),indent=2)+'\n')
if __name__=='__main__':main()
