#!/usr/bin/env python3
"""Compile, optionally flash, and capture the physical ESP32 benchmark on Linux.
No sudo, no erase-all. The firmware replaces the existing application only after confirmation.
"""
import argparse,csv,datetime,glob,hashlib,io,json,os,platform,re,select,shutil,subprocess,sys,tarfile,termios,time,tty,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SKETCH=ROOT/'examples'/'esp32_benchmark'
CLI_VERSION='1.3.1';CLI_SHA256='376428d7d45be640c00812a71612e1742edc2f5f9ee3742a2d6da7870e079588'
INDEX='https://espressif.github.io/arduino-esp32/package_esp32_index.json'
CORE_VERSION='3.3.5'

def run(cmd,check=True,capture=False):
 print('+',' '.join(map(str,cmd)),flush=True)
 return subprocess.run([str(x) for x in cmd],check=check,text=True,stdout=subprocess.PIPE if capture else None,stderr=subprocess.STDOUT if capture else None)

def get_cli(cache):
 existing=shutil.which('arduino-cli')
 if existing:return Path(existing)
 cli=cache/'bin'/'arduino-cli'
 if cli.exists():return cli
 if platform.system()!='Linux' or platform.machine() not in ('x86_64','AMD64'):
  raise RuntimeError('Automatic CLI download supports Linux x86_64; install arduino-cli for your system and retry.')
 print('Downloading pinned Arduino CLI...',flush=True)
 url=f'https://downloads.arduino.cc/arduino-cli/arduino-cli_{CLI_VERSION}_Linux_64bit.tar.gz'
 with urllib.request.urlopen(url,timeout=120) as r:data=r.read()
 if hashlib.sha256(data).hexdigest()!=CLI_SHA256:raise RuntimeError('Arduino CLI checksum mismatch; stopping')
 cli.parent.mkdir(parents=True,exist_ok=True)
 with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as t:
  member=next(m for m in t.getmembers() if Path(m.name).name=='arduino-cli' and m.isfile())
  cli.write_bytes(t.extractfile(member).read());cli.chmod(0o755)
 return cli

def ports():
 links=sorted(glob.glob('/dev/serial/by-id/*'));mapping={os.path.realpath(p):p for p in links}
 for p in sorted(glob.glob('/dev/ttyUSB*')+glob.glob('/dev/ttyACM*')):mapping.setdefault(os.path.realpath(p),p)
 return list(mapping.values())

def choose_port(p):
 if p:
  if not Path(p).exists():raise RuntimeError(f'Serial port {p} does not exist')
  return p
 candidates=ports()
 if len(candidates)==1:return candidates[0]
 if not candidates:raise RuntimeError('No USB serial device detected. Connect ESP32 with a data cable; check lsusb and /dev/ttyUSB* /dev/ttyACM*.')
 print('Detected serial ports:')
 for i,v in enumerate(candidates,1):print(f' {i}. {v}')
 if not sys.stdin.isatty():raise RuntimeError('Multiple ports: pass --port /dev/ttyUSB0 explicitly')
 choice=int(input('ESP32 port number: '));return candidates[choice-1] if 1<=choice<=len(candidates) else (_ for _ in ()).throw(RuntimeError('invalid port'))

def detect_board(data,port):
 base=data/'packages/esp32/tools/esptool_py'
 tools=sorted([p for p in base.glob('*/**/esptool') if p.is_file() and os.access(p,os.X_OK)],key=lambda p:str(p))
 if not tools:raise RuntimeError('Cannot find bundled esptool, pass --fqbn for the exact board (e.g. esp32:esp32:esp32).')
 tool=tools[-1];result=run([tool,'--chip','auto','--port',port,'chip-id'],check=False,capture=True)
 if result.returncode and ('no such command' in result.stdout.lower() or 'invalid choice' in result.stdout.lower()):result=run([tool,'--chip','auto','--port',port,'chip_id'],check=False,capture=True)
 print(result.stdout,flush=True)
 if result.returncode:raise RuntimeError('Chip detection failed; make sure Serial Monitor is closed, check permissions or use BOOT/RESET; pass known --fqbn if needed.')
 match=re.search(r'Chip (?:is|type:)\s*(ESP32(?:-[A-Z0-9]+)?)',result.stdout,re.I)
 if not match:match=re.search(r'Detecting chip type\.\.\.\s*(ESP32(?:-[A-Z0-9]+)?)',result.stdout,re.I)
 if not match:raise RuntimeError('Could not parse ESP32 model; pass --fqbn explicitly.')
 chip=match.group(1).upper();ids={'ESP32-S2':'esp32s2','ESP32-S3':'esp32s3','ESP32-C3':'esp32c3','ESP32-C6':'esp32c6','ESP32-H2':'esp32h2','ESP32-C2':'esp32c2','ESP32-C5':'esp32c5','ESP32-P4':'esp32p4','ESP32-C61':'esp32c61'}
 if chip in ids:board=ids[chip]
 elif chip=='ESP32' or re.match(r'ESP32-(D0WD|D0W|D0|S0WD|PICO|U4WD|D2WD)',chip):board='esp32'
 else:raise RuntimeError(f'Unrecognized chip {chip}. Pass exact --fqbn.')
 fqbn='esp32:esp32:'+board
 if os.path.realpath(port).startswith('/dev/ttyACM') and board in ('esp32s2','esp32s3','esp32c3','esp32c6'):
  fqbn+=':CDCOnBoot=cdc' + (',USBMode=hwcdc' if board=='esp32s3' else '')
 return fqbn

def collect(port,folder,timeout,metadata=None):
 folder.mkdir(parents=True,exist_ok=True);rawpath=folder/'serial.txt'
 # Reopening USB serial after flashing can reset the board; firmware repeats and also accepts S.
 deadline=time.monotonic()+timeout;fd=None
 while time.monotonic()<deadline:
  try:fd=os.open(port,os.O_RDWR|os.O_NOCTTY|os.O_NONBLOCK);break
  except FileNotFoundError:time.sleep(.5)
 if fd is None:raise RuntimeError(f'Port {port} did not return after upload')
 try:
  tty.setraw(fd);a=termios.tcgetattr(fd);a[4]=termios.B115200;a[5]=termios.B115200;a[2]|=termios.CLOCAL|termios.CREAD;termios.tcsetattr(fd,termios.TCSANOW,a)
  time.sleep(1);os.write(fd,b'S\n');buf=b'';capture=False;block=[]
  with rawpath.open('w') as raw:
   while time.monotonic()<deadline:
    if not select.select([fd],[],[],.5)[0]:continue
    try:chunk=os.read(fd,4096)
    except BlockingIOError:continue
    if not chunk:time.sleep(.1);continue
    buf+=chunk
    while b'\n' in buf:
     line,buf=buf.split(b'\n',1);s=line.decode(errors='replace').strip();print(s,flush=True);raw.write(s+'\n');raw.flush()
     if s=='SEEDNET_BEGIN':capture=True;block=[]
     elif capture and s.startswith('SEEDNET_END,'):
      meta=next((v for v in block if v.startswith('META,')),None);header=next((i for i,v in enumerate(block) if v.startswith('model,param_bytes,')),None)
      if header is None or meta is None:raise RuntimeError('incomplete firmware output')
      lines=[v for v in block[header:] if not v.startswith('ERROR,')];data=list(csv.DictReader(lines))
      expected=json.loads((metadata or (SKETCH/'metadata.json')).read_text())['models'];names=[m['name'] for m in expected]
      if [r.get('model') for r in data]!=names:raise RuntimeError('missing benchmark profiles; see serial.txt')
      for index,row in enumerate(data):row['index']=index
      with (folder/'results.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=['index']+[k for k in data[0] if k!='index']);w.writeheader();w.writerows(data)
      (folder/'metadata.txt').write_text(meta+'\n'+s+'\n')
      for r,m in zip(data,expected):
       if int(r['exact'])!=int(r['samples']):raise RuntimeError('C reference parity failed on device; results saved for debugging')
       if int(r['samples'])<=0 or not 0<=int(r['correct'])<=int(r['samples']):raise RuntimeError('Invalid sample counts; results saved for debugging')
       if not 0<int(r['min_ns'])<=int(r['median_ns'])<=int(r['max_ns']):raise RuntimeError('Invalid timing order; results saved for debugging')
       if 'params' in m and int(r['param_bytes'])!=m['params']:raise RuntimeError('Model bytes differ from metadata; results saved for debugging')
       if 'subset_samples' in m and int(r['samples'])!=m['subset_samples']:raise RuntimeError('Sample counts differ from metadata; results saved for debugging')
       if 'subset_accuracy_pct' in m and int(r['correct'])!=round(m['subset_accuracy_pct']*int(r['samples'])/100):raise RuntimeError('Accuracy differs from metadata; results saved for debugging')
      print(f'PASS: all logits exactly matched. Send {folder}/results.csv and metadata.txt to the researcher.');return
     elif capture:block.append(s)
  raise RuntimeError('Timed out waiting for benchmark. Open Serial Monitor 115200 baud and type S; serial.txt contains partial output.')
 finally:os.close(fd)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port');p.add_argument('--fqbn');p.add_argument('--compile-only',action='store_true');p.add_argument('--monitor-only',action='store_true');p.add_argument('--yes',action='store_true',help='explicitly authorize replacing existing application');p.add_argument('--timeout',type=int,default=150);p.add_argument('--metadata',type=Path,help='expected benchmark metadata for monitor-only mode');p.add_argument('--cache',type=Path,default=Path.home()/'.cache/seednet-esp32');a=p.parse_args()
 if a.compile_only and a.monitor_only:p.error('choose one mode')
 folder=ROOT/'build'/'esp32-results'/datetime.datetime.now().strftime('%Y%m%d-%H%M%S');a.cache.mkdir(parents=True,exist_ok=True)
 if a.monitor_only:collect(choose_port(a.port),folder,a.timeout,a.metadata);return
 cli=get_cli(a.cache)
 # Reuse an existing Arduino ESP32 platform if available. Otherwise isolate the install.
 standard=Path.home()/'.arduino15';installed=standard/'packages/esp32/hardware/esp32';reuse=installed.is_dir() and any(installed.iterdir())
 data=standard if reuse else a.cache/'data';cfg=a.cache/'arduino-cli.yaml';cfg.write_text(json.dumps({'board_manager':{'additional_urls':[INDEX]},'network':{'connection_timeout':'1200s'},'directories':{'data':str(data),'downloads':str(a.cache/'downloads'),'user':str(a.cache/'sketchbook')}}))
 prefix=[cli,'--config-file',cfg]
 if not reuse and not ((data/'packages/esp32/hardware/esp32'/CORE_VERSION).is_dir()):
  print('Installing pinned Espressif Arduino core (large tools; may take several minutes)...',flush=True)
  run(prefix+['core','update-index'])
  install=prefix+['core','install',f'esp32:esp32@{CORE_VERSION}']
  try:run(install)
  except subprocess.CalledProcessError:
   print('Core install failed; retrying with the existing download cache...',flush=True)
   run(install)
 port=choose_port(a.port) if not a.compile_only else None
 if port and not os.access(port,os.R_OK|os.W_OK):raise RuntimeError(f'No read/write permission on {port}. On Ubuntu you may need membership of dialout, then log out/in. No sudo is performed by this script.')
 fqbn=a.fqbn or (detect_board(data,port) if port else 'esp32:esp32:esp32');folder.mkdir(parents=True,exist_ok=True)
 (folder/'toolchain.txt').write_text(f'fqbn={fqbn}\nport={port}\n'+run(prefix+['version'],capture=True).stdout+run(prefix+['core','list'],capture=True).stdout)
 result=run(prefix+['compile','--fqbn',fqbn,'--build-path',folder/'build',SKETCH],capture=True,check=False);print(result.stdout,flush=True);(folder/'compile.txt').write_text(result.stdout)
 if result.returncode:raise RuntimeError(f'Compile failed; see {folder}/compile.txt')
 if a.compile_only:print('Compiled successfully. No board flashed.');return
 print(f'About to replace the application on {port} ({fqbn}); no erase-all. Back up prior firmware if needed.')
 if not a.yes and input('Type YES to authorize upload: ').strip()!='YES':print('Stopped before upload.');return
 run(prefix+['upload','--fqbn',fqbn,'--port',port,'--input-dir',folder/'build',SKETCH]);collect(port,folder,a.timeout)
if __name__=='__main__':
 try:main()
 except (RuntimeError,subprocess.CalledProcessError,OSError,ValueError) as e:print('ERROR:',e,file=sys.stderr);sys.exit(1)
