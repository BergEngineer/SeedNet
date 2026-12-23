import argparse,subprocess,re,csv,shutil
from pathlib import Path
p=argparse.ArgumentParser(description="Compile one-model ESP32-S3 sketch per profile; compare total app binaries and ELF sections.")
p.add_argument('--source',type=Path,required=True,help='Generated espnn_benchmark sketch directory from prepare_espnn_compact.py')
p.add_argument('--out',type=Path,required=True)
p.add_argument('--cli',default='arduino-cli')
p.add_argument('--config',type=Path)
p.add_argument('--xtensa-bin',type=Path,required=True,help='Directory holding xtensa-esp32s3-elf-nm and size')
a=p.parse_args()
r=a.out.resolve();r.mkdir(parents=True,exist_ok=True)
s=r/'espnn_benchmark';shutil.copytree(a.source.resolve(),s,dirs_exist_ok=True);b=r/'compiled';i=b/'sketch/src/espnn'
flag=f'-DCONFIG_NN_OPTIMIZED=1 -DCONFIG_IDF_TARGET_ESP32S3=1 -I{i}'
cli=[a.cli]+(['--config-file',str(a.config)] if a.config else [])+['compile','--fqbn','esp32:esp32:esp32s3','--build-path',str(b),'--build-property','compiler.c.extra_flags='+flag,'--build-property','compiler.cpp.extra_flags='+flag,str(s)]
tools=a.xtensa_bin.resolve()
header=(s/'benchmark_data.h').read_text()
names=['espnn_dense32','fast_simd','fast_simd_lut','fast_simd32','fast_lut32','fast_pair32','fast_pair32_u4','fast_pair32_u8']
rows=[]
for name in names:
    p=r/name;p.mkdir(exist_ok=True)
    entry=next(x for x in header.splitlines() if x.startswith('{"'+name+'",'))
    h=re.sub(r'(static const BenchModel bench_models\[\]=\{\n).*?(\n\};\n#define BENCH_MODELS)',lambda m:m[1]+entry+m[2],header,flags=re.S)
    (s/'benchmark_data.h').write_text(h)
    with (p/'compile.log').open('w') as f:subprocess.run(cli,stdout=f,stderr=subprocess.STDOUT,check=True)
    elf=b/'espnn_benchmark.ino.elf';app=b/'espnn_benchmark.ino.bin'
    size=subprocess.check_output([str(tools/'xtensa-esp32s3-elf-size'),'-A',str(elf)],text=True)
    sections={m[1]:int(m[2]) for m in re.finditer(r'^(\.[^\s]+)\s+(\d+)\s+\d+\s*$',size,re.M)}
    nm=subprocess.check_output([str(tools/'xtensa-esp32s3-elf-nm'),'-S','--size-sort',str(elf)],text=True)
    matches=[m for m in nm.splitlines() if re.search(r'\b(?:espnn_dense32|fast_simd|fast_simd_lut|fast_simd32|fast_lut32|fast_pair32|fast_pair32_u4|fast_pair32_u8)_predict$',m)]
    assert len(matches)==1 and matches[0].endswith(name+'_predict'),matches
    row={'model':name,'app_bin_bytes':app.stat().st_size,'predict_symbol_bytes':int(matches[0].split()[1],16),'flash_text_bytes':sections.get('.flash.text',0),'flash_rodata_bytes':sections.get('.flash.rodata',0),'iram_text_bytes':sections.get('.iram0.text',0),'dram_data_bytes':sections.get('.dram0.data',0),'dram_bss_bytes':sections.get('.dram0.bss',0)}
    (p/'sections.txt').write_text(size);(p/'symbols.txt').write_text(nm);rows.append(row);print(row,flush=True)
    with (r/'footprint.csv').open('w') as f:wr=csv.DictWriter(f,fieldnames=row);wr.writeheader();wr.writerows(rows)
(s/'benchmark_data.h').write_text(header)
