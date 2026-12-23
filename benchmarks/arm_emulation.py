"""Execute real compiled Cortex-M4 Thumb code with Unicorn, not a physical MCU.
Optional deps: zig 0.17.1, unicorn 2.1.4, pyelftools 0.33.
"""
import argparse,csv,json,subprocess,tempfile
from pathlib import Path
import numpy as np
from elftools.elf.elffile import ELFFile
from unicorn import Uc, UC_ARCH_ARM, UC_MODE_THUMB, UC_MODE_MCLASS, UC_HOOK_CODE
from unicorn.arm_const import UC_ARM_REG_R0,UC_ARM_REG_R1,UC_ARM_REG_SP,UC_ARM_REG_LR,UC_ARM_REG_PC
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from seednet import Network,IntegerModel,export_integer
from benchmarks.integer_eval import fashion,CONFIGS

FLASH=0x10000; RAM=0x20000000; STACK=RAM+0x10000; RETURN=FLASH+0x1f000

class ThumbRunner:
    def __init__(self, path):
        self.uc=Uc(UC_ARCH_ARM,UC_MODE_THUMB|UC_MODE_MCLASS)
        self.uc.mem_map(FLASH,0x20000);self.uc.mem_map(RAM,0x10000)
        with open(path,'rb') as f:
            elf=ELFFile(f);self.entry=elf.header['e_entry'];self.sizes={s.name:s['sh_size'] for s in elf.iter_sections()}
            for seg in elf.iter_segments():
                if seg['p_type']=='PT_LOAD':
                    address=seg['p_vaddr'];data=seg.data()
                    if address<FLASH or address+len(data)>RETURN:raise ValueError('unexpected image placement')
                    self.uc.mem_write(address,data)
    def predict(self,x,n):
        self.uc.mem_write(RAM,x.tobytes());self.uc.mem_write(RAM+0x1000,b'\0'*(4*n))
        for reg,val in ((UC_ARM_REG_R0,RAM),(UC_ARM_REG_R1,RAM+0x1000),(UC_ARM_REG_SP,STACK-8),(UC_ARM_REG_LR,RETURN|1)):
            self.uc.reg_write(reg,val)
        self.uc.emu_start(self.entry,RETURN,count=2_000_000)
        if self.uc.reg_read(UC_ARM_REG_PC)!=RETURN:raise RuntimeError('kernel did not return')
        return np.frombuffer(bytes(self.uc.mem_read(RAM+0x1000,4*n)),dtype='<i4')
    def count(self,x,n):
        instructions=0;min_sp=STACK-8
        def hook(u,address,size,user):
            nonlocal instructions,min_sp
            instructions+=1;min_sp=min(min_sp,u.reg_read(UC_ARM_REG_SP))
        h=self.uc.hook_add(UC_HOOK_CODE,hook)
        try:out=self.predict(x,n)
        finally:self.uc.hook_del(h)
        return instructions,STACK-8-min_sp,out

def main():
    p=argparse.ArgumentParser();p.add_argument('--zig',default='zig');p.add_argument('--cache',default='.data/fashion');p.add_argument('--out',default='benchmarks/arm_emulation.csv');a=p.parse_args()
    X,Y=load_digits(return_X_y=True);dX,dT,dY,_=train_test_split((X/16).astype(np.float32),Y.astype(int),test_size=.25,stratify=Y,random_state=42)
    fX,fT,fY,_=fashion(a.cache,12000)
    cases=[('digits',dX,dT,dY,80,['dense128','dense22','seed4_1280']),('fashion',fX,fT[:256],fY,20,['dense128','dense13','dense32','seed4_1152','hybrid4'])]
    rows=[]
    for ds,x,xt,y,epochs,selected in cases:
        for name,h,b in CONFIGS[ds]:
            if name not in selected:continue
            model=IntegerModel(Network([x.shape[1],h,10],b,1,11,4).train(x,y,epochs=epochs,batch=128,seed=11),x[:2048])
            with tempfile.TemporaryDirectory() as work:
                folder=Path(work);export_integer(model,folder/'brain.h',branchless=False)
                (folder/'model.c').write_text('#include "brain.h"\nvoid predict(const int8_t*x,int32_t*y){seednet_predict_int8(x,y);}\n')
                (folder/'layout.ld').write_text('ENTRY(predict)\nSECTIONS { . = 0x10000; .text : { *(.text*) } .rodata : { *(.rodata*) } .data : { *(.data*) } .bss : { *(.bss*) } /DISCARD/ : { *(.ARM.exidx*) *(.ARM.extab*) *(.comment*) } }\n')
                elf=folder/'model.elf'
                subprocess.run([a.zig,'cc','-target','thumb-freestanding-eabi','-mcpu=cortex_m4','-Os','-ffreestanding','-fno-unwind-tables','-fno-asynchronous-unwind-tables','-nostdlib','-Wl,-e,predict','-Wl,-T,'+str(folder/'layout.ld'),str(folder/'model.c'),'-o',str(elf)],check=True)
                runner=ThumbRunner(elf);inputs=model.quantize_input(xt);ref=model.predict_int(inputs)
                counts=[];stacks=[]
                for i in range(1):
                    measured=ThumbRunner(elf)  # fresh translation cache for instruction hook
                    n,stack,out=measured.count(inputs[i],len(ref[i]));np.testing.assert_array_equal(out,ref[i]);counts.append(n);stacks.append(stack)
                if min(counts)<=0 or min(stacks)<=0:raise RuntimeError("instruction/stack observation failed")
                for i,v in enumerate(inputs):np.testing.assert_array_equal(runner.predict(v,len(ref[i])),ref[i])
                row=dict(dataset=ds,model=name,logits_exact=len(inputs),instructions_first_sample=counts[0],stack_high_water_bytes=max(stacks),text_bytes=runner.sizes.get('.text',0),rodata_bytes=runner.sizes.get('.rodata',0),activation_bytes=model.activation_bytes)
                rows.append(row);print(row,flush=True)
    with open(a.out,'w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    Path(a.out).with_suffix('.json').write_text(json.dumps(dict(zig=subprocess.check_output([a.zig,'version'],text=True).strip(),cpu='cortex_m4',unicorn='2.1.4',seed=11,samples='all 450 digits, first 256 Fashion-MNIST official test images; instruction and stack observations on the first input of each model',meaning='executed linked Thumb ELF in functional emulator; not cycle-accurate, not physical hardware; stack excludes caller, interrupts, I/O buffers'),indent=2)+'\n')
if __name__=='__main__':main()
