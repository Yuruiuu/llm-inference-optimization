import concurrent.futures, datetime, json, pathlib, time, urllib.error, urllib.request
ROOT=pathlib.Path(__file__).resolve().parents[1]
cfg=json.loads((ROOT/'configs/baseline.json').read_text()); BASE=f"http://{cfg['host']}:{cfg['port']}"
def request(body):
 req=urllib.request.Request(BASE+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 return urllib.request.urlopen(req,timeout=120)
def payload(prompt,stream=False):
 return {'model':cfg['served_model_name'],'messages':[{'role':'user','content':prompt}],'temperature':0,'max_tokens':96,'stream':stream}
def one(prompt):
 start=time.perf_counter()
 with request(payload(prompt)) as r: data=json.load(r)
 text=data['choices'][0]['message']['content']
 assert text and text.strip(),data
 return {'prompt':prompt,'elapsed_s':time.perf_counter()-start,'response':data}
report={'time':datetime.datetime.now().astimezone().isoformat(),'purpose':'functional smoke test; not a performance benchmark','config':cfg}
with urllib.request.urlopen(BASE+'/health',timeout=10) as r: assert r.status==200
with urllib.request.urlopen(BASE+'/v1/models',timeout=10) as r:
 report['models']=json.load(r)
assert cfg['served_model_name'] in [m['id'] for m in report['models']['data']]
report['single']=one('请用一句话解释什么是大语言模型推理。')
start=time.perf_counter(); chunks=[]; first=None; done=False
with request(payload('请列出性能实验需要保持一致的三个条件。',True)) as r:
 for raw in r:
  line=raw.decode().strip()
  if not line.startswith('data: '): continue
  data=line[6:]
  if data=='[DONE]': done=True; break
  event=json.loads(data)
  for choice in event.get('choices',[]):
   content=choice.get('delta',{}).get('content')
   if content:
    if first is None: first=time.perf_counter()-start
    chunks.append(content)
assert done and chunks,'Invalid or empty SSE stream'
report['stream']={'ttft_s':first,'elapsed_s':time.perf_counter()-start,'chunks':len(chunks),'text':''.join(chunks),'done':done}
prompts=['只输出算式的答案：2+3等于多少？','请用一句话解释GPU。','请用一句话解释请求队列。','请用一句话解释延迟与吞吐的区别。']
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool: report['concurrent']=list(pool.map(one,prompts))
try:
 body=payload('test'); body['model']='nonexistent-model'
 with request(body): pass
 raise AssertionError('Unknown model was accepted')
except urllib.error.HTTPError as e:
 assert e.code==404,e.code
 report['invalid_model']={'status':e.code,'body':json.loads(e.read())}
try:
 body=payload('test'); body['max_tokens']=-1
 with request(body): pass
 raise AssertionError('Invalid token limit was accepted')
except urllib.error.HTTPError as e:
 assert e.code in (400,422),e.code
 report['invalid_request']={'status':e.code,'body':json.loads(e.read())}
report['passed']=True
path=ROOT/'results/smoke-test.json'; path.write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps({'passed':True,'checks':['health','models','single','stream','4 concurrent','unknown model','invalid request'],'result':str(path),'single_response':report['single']['response']['choices'][0]['message']['content'],'stream':report['stream']},ensure_ascii=False,indent=2))
