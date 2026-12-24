#!/usr/bin/env python3
"""Flash and collect SeedNet's precompiled ESP32 benchmark (Linux x86_64)."""
import argparse, datetime, hashlib, json, os, platform, re, sys, subprocess
from pathlib import Path
from run_esp32 import choose_port, collect, run
ROOT=Path(__file__).resolve().parents[1]
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port')
    parser.add_argument('--serial',choices=['auto','uart','usb'],default='auto')
    parser.add_argument('--monitor-only',action='store_true')
    parser.add_argument('--timeout',type=int,default=180)
    args=parser.parse_args()
    port=choose_port(args.port)
    if not os.access(port,os.R_OK|os.W_OK):
        raise RuntimeError(f'No read/write access to {port}; check dialout membership.')
    result_dir=ROOT/'results'/datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    firmware=ROOT/'firmware';manifest=json.loads((firmware/'manifest.json').read_text())
    metadata=firmware/'metadata.json'
    if metadata.exists() and manifest.get('metadata_sha256'):
        if hashlib.sha256(metadata.read_bytes()).hexdigest()!=manifest['metadata_sha256']:raise RuntimeError('Benchmark metadata checksum mismatch')
    metadata=metadata if metadata.exists() else None
    if args.monitor_only:
        collect(port,result_dir,args.timeout,metadata);return
    if platform.system()!='Linux' or platform.machine() not in ('x86_64','AMD64'):
        raise RuntimeError('This offline package includes the Linux x86_64 esptool binary.')
    tool=ROOT/'vendor'/'esptool'
    def verify(path,expected):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise RuntimeError(f'Checksum failed: {path.name}')
    verify(tool,manifest['esptool_sha256']);tool.chmod(0o755)
    info=run([tool,'--chip','auto','--port',port,'chip-id'],capture=True,check=False)
    print(info.stdout,flush=True)
    if info.returncode:raise RuntimeError('Chip detection failed; close serial monitors, check USB cable and BOOT/RESET mode.')
    match=re.search(r'Chip (?:is|type:)\s*(ESP32(?:-[A-Z0-9]+)?)',info.stdout,re.I)
    if not match:match=re.search(r'Detecting chip type\.\.\.\s*(ESP32(?:-[A-Z0-9]+)?)',info.stdout,re.I)
    if not match:raise RuntimeError('Chip detection could not identify the model. No flash written.')
    raw=match.group(1).upper()
    if raw in ('ESP32-S3','ESP32-C3'):
        chip=raw.lower().replace('-','')
    elif raw=='ESP32' or re.match(r'ESP32-(D0WD|D0W|D0|S0WD|PICO|U4WD|D2WD)',raw):
        chip='esp32'
    else:raise RuntimeError(f'{raw} is not supported by this binary package. No flash written.')
    serial=args.serial if args.serial!='auto' else ('usb' if os.path.realpath(port).startswith('/dev/ttyACM') else 'uart')
    variant=chip if chip=='esp32' else f'{chip}_{serial}'
    if variant not in manifest['variants']:raise RuntimeError(f'No {variant} firmware in this package; check --serial and device type.')
    board=manifest['variants'][variant]
    segments=[]
    for segment in board['segments']:
        file=firmware/segment['file'];verify(file,segment['sha256'])
        segments.extend([segment['address'],file])
    print(f'Chip: {raw}; firmware: {variant}; port: {port}')
    print('This replaces the bootloader, partition table, and benchmark application. Back up existing firmware/data first. No erase-all.')
    if input('Type YES to authorize upload: ').strip()!='YES':
        print('Stopped before writing flash.');return
    run([tool,'--chip',chip,'--port',port,'--baud','460800','--before','default-reset','--after','hard-reset','write-flash','-z','--flash-mode','keep','--flash-freq','keep','--flash-size','keep']+segments)
    result_dir.mkdir(parents=True,exist_ok=True)
    (result_dir/'toolchain.txt').write_text(f'variant={variant}\nchip={raw}\narduino_esp32=3.3.5\nport={port}\n'+info.stdout)
    collect(port,result_dir,args.timeout,metadata)
if __name__=='__main__':
    try:main()
    except (RuntimeError,subprocess.CalledProcessError,OSError,ValueError,KeyError) as e:
        print('ERROR:',e,file=sys.stderr);sys.exit(1)
