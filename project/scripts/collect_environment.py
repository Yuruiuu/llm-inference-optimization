import datetime, hashlib, importlib.metadata, json, pathlib, platform, subprocess
root=pathlib.Path(__file__).resolve().parents[1]
def run(cmd):
 p=subprocess.run(cmd,capture_output=True,text=True)
 return {'command':cmd,'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
data={'captured_at':datetime.datetime.now().astimezone().isoformat(),'platform':platform.platform(),'python':platform.python_version(),'packages':{p:importlib.metadata.version(p) for p in ['vllm','torch','transformers','tokenizers','huggingface-hub']},'system':[run(c) for c in [['nvidia-smi'],['nvidia-smi','-q'],['lscpu'],['free','-h'],['df','-h',str(root)],['uname','-a']]]}
import torch
data['torch']={'version':torch.__version__,'cuda_runtime':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'gpu':torch.cuda.get_device_name(0),'capability':torch.cuda.get_device_capability(0)}
(root/'environment/runtime.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
p=subprocess.run([str(root/'.venv/bin/python'),'-m','pip','freeze'],capture_output=True,text=True,check=True)
(root/'requirements.lock.txt').write_text(p.stdout)
print(json.dumps({'packages':data['packages'],'torch':data['torch']},indent=2))
