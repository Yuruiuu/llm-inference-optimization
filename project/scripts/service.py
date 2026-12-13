import argparse, datetime, json, os, pathlib, signal, socket, subprocess, sys, urllib.request
ROOT=pathlib.Path(__file__).resolve().parents[1]
cfg=json.loads((ROOT/'configs/baseline.json').read_text())
pidfile=ROOT/'logs/server.pid'
def current():
 if not pidfile.exists(): return None
 pid=int(pidfile.read_text())
 try: cmd=pathlib.Path(f'/proc/{pid}/cmdline').read_bytes()
 except FileNotFoundError: return None
 if b'vllm.entrypoints.openai.api_server' not in cmd or b'course-baseline' not in cmd: raise RuntimeError('PID identity mismatch; refusing action')
 return pid
p=argparse.ArgumentParser(); p.add_argument('action',choices=['start','stop','status']); action=p.parse_args().action
if action=='status':
 print('PID:',current())
 try:
  with urllib.request.urlopen(f"http://{cfg['host']}:{cfg['port']}/health",timeout=3) as r: print('HEALTH:',r.status)
 except Exception as e: print('NOT READY:',e); sys.exit(1)
elif action=='stop':
 pid=current()
 if pid:
  if os.getpgid(pid)!=pid: raise RuntimeError('Unexpected process group')
  os.killpg(pid,signal.SIGTERM); print('Sent SIGTERM to project service group',pid)
 else: print('Service is not running')
else:
 if current(): raise SystemExit('Service already running')
 if not (ROOT/cfg['model']/'model.safetensors.index.json').is_file(): raise SystemExit('Run scripts/fetch_model.py first')
 (ROOT/'logs').mkdir(exist_ok=True)
 with socket.socket() as s:
  s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
  s.bind((cfg['host'],cfg['port']))
 cmd=[str(ROOT/'.venv/bin/python'),'-m','vllm.entrypoints.openai.api_server']
 for k,v in cfg.items():
  if k=='model': v=str(ROOT/v)
  cmd.extend(['--'+k.replace('_','-'),str(v)])
 env=os.environ.copy()
 env.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',HF_HOME=str(ROOT/'cache/huggingface'),VLLM_CACHE_ROOT=str(ROOT/'cache/vllm'),TORCHINDUCTOR_CACHE_DIR=str(ROOT/'cache/torchinductor'),TRITON_CACHE_DIR=str(ROOT/'cache/triton'),DO_NOT_TRACK='1',VLLM_NO_USAGE_STATS='1')
 stamp=datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
 log=ROOT/f'logs/server-{stamp}.log'
 with log.open('w') as output:
  proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
 pidfile.write_text(str(proc.pid)+'\n')
 (ROOT/'logs/server.log').unlink(missing_ok=True)
 (ROOT/'logs/server.log').symlink_to(log.name)
 (ROOT/'environment/launch.json').write_text(json.dumps({'time':stamp,'pid':proc.pid,'command':cmd,'config':cfg,'log':str(log)},indent=2))
 print('Started PID',proc.pid,'log',log)
