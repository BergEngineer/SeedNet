#!/usr/bin/env python3
"""Summarize actual S3 relocatable kernel object sections (not linked flash)."""
import argparse,csv,json,subprocess
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build',type=Path,required=True);p.add_argument('--metadata',type=Path,required=True);p.add_argument('--size',default='xtensa-esp32s3-elf-size');p.add_argument('--out',type=Path,default=Path('benchmarks/pair_schedule_s3_objects.csv'));a=p.parse_args()
 rows=[]
 for m in json.loads(a.metadata.read_text())['models']:
  obj=a.build/'sketch'/(m['name']+'.cpp.o');result=subprocess.check_output([a.size,'-A',str(obj)],text=True);sections={}
  for line in result.splitlines():
   cols=line.split()
   if len(cols)==3 and cols[0].startswith('.') and cols[1].isdigit():sections[cols[0]]=int(cols[1])
  sum_prefix=lambda prefix:sum(n for s,n in sections.items() if s==prefix or s.startswith(prefix+'.'))
  row=dict(model=m['name'],params=m['params'],text_bytes=sum_prefix('.text'),literal_bytes=sum_prefix('.literal'),rodata_bytes=sum_prefix('.rodata'),data_bytes=sum_prefix('.data'),bss_bytes=sum_prefix('.bss'))
  rows.append(row)
 with a.out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print('Recorded',len(rows),'relocatable object footprints')
if __name__=='__main__':main()
