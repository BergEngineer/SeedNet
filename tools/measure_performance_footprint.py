"""Measure standalone ESP32-S3 benchmark app footprints with one active profile.

All builds use the same SDK, harness and test subset per dataset. Unreferenced
kernels/data are eliminated by linker GC; the app still includes the SDK and
fixed test/reference data, not a production firmware image.
"""
import argparse,csv,re,shutil,subprocess
from pathlib import Path
DEFAULT=[f'{ds}_11_{k}' for ds in ('har','digits','fashion') for k in ('pair','pair_compact','pair_direct_compact','espnn32')]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--cli',default='arduino-cli');p.add_argument('--config',type=Path);p.add_argument('--xtensa-bin',type=Path,required=True);p.add_argument('--profiles',nargs='+',default=DEFAULT);a=p.parse_args()
 r=a.out.resolve();r.mkdir(parents=True,exist_ok=True)
 s=r/'multitask_benchmark';shutil.copytree(a.source.resolve(),s,dirs_exist_ok=True);b=r/'compiled';i=b/'sketch/src/espnn'
 flag=f'-DCONFIG_NN_OPTIMIZED=1 -DCONFIG_IDF_TARGET_ESP32S3=1 -I{i}'
 cpp=flag+' -DSEEDNET_ESP32S3_SIMD=1 -DSEEDNET_ESP32S3_BATCH_DOT=1'
 cli=[a.cli]+(['--config-file',str(a.config)] if a.config else [])+['compile','--fqbn','esp32:esp32:esp32s3','--build-path',str(b),'--build-property','compiler.c.extra_flags='+flag,'--build-property','compiler.cpp.extra_flags='+cpp,str(s)]
 tools=a.xtensa_bin.resolve();header=(s/'benchmark_data.h').read_text()
 rows=[]
 for name in a.profiles:
    d=r/name;d.mkdir(exist_ok=True)
    entry=next(x for x in header.splitlines() if x.startswith('{"'+name+'",'))
    h=re.sub(r'(static const BenchModel bench_models\[\]=\{\n).*?(\n\};\n#define BENCH_MODELS)',lambda m:m[1]+entry+m[2],header,flags=re.S)
    if h==header:raise ValueError('failed to isolate single profile')
    (s/'benchmark_data.h').write_text(h)
    with (d/'compile.log').open('w') as f:subprocess.run(cli,stdout=f,stderr=subprocess.STDOUT,check=True)
    elf=b/'multitask_benchmark.ino.elf';app=b/'multitask_benchmark.ino.bin'
    size=subprocess.check_output([str(tools/'xtensa-esp32s3-elf-size'),'-A',str(elf)],text=True)
    sections={m[1]:int(m[2]) for m in re.finditer(r'^(\.[^\s]+)\s+(\d+)\s+\d+\s*$',size,re.M)}
    nm=subprocess.check_output([str(tools/'xtensa-esp32s3-elf-nm'),'-S','--size-sort',str(elf)],text=True)
    matches=[m for m in nm.splitlines() if re.search(r'\b(?:har|digits|fashion)_\d+_\w+_predict$',m)]
    assert len(matches)==1 and matches[0].endswith(name+'_predict'),matches
    row=dict(model=name,app_bin_bytes=app.stat().st_size,predict_symbol_bytes=int(matches[0].split()[1],16),flash_text_bytes=sections.get('.flash.text',0),flash_rodata_bytes=sections.get('.flash.rodata',0),iram_text_bytes=sections.get('.iram0.text',0),dram_data_bytes=sections.get('.dram0.data',0),dram_bss_bytes=sections.get('.dram0.bss',0))
    rows.append(row);print(row,flush=True)
    with (r/'footprint.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerows(rows)
 (s/'benchmark_data.h').write_text(header)
if __name__=='__main__':main()
