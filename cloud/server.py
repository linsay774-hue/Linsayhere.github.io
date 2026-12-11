"""DanceTrace local-only analysis service. Private media never leaves this computer."""
import os,sys,json,time,uuid,threading,subprocess,traceback,re,base64
from pathlib import Path
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from urllib.parse import urlparse,unquote
ROOT=Path(__file__).resolve().parent
WORK=ROOT/'work'/'wuji-runtime';WORK.mkdir(parents=True,exist_ok=True)
os.environ['MPLCONFIGDIR']=str(WORK/'mpl')
MODEL=ROOT/'models/pose_landmarker_full.task'
import cv2,numpy as np,mediapipe as mp,imageio_ffmpeg
cv2.setNumThreads(2)
from scipy import signal
from scipy.optimize import linear_sum_assignment
SITE=ROOT/'site';FILES={'teacher':SITE/'assets/teacher.mp4','student':SITE/'assets/student.mp4'}
JOBS={};LOCK=threading.Lock();MODEL_LOCK=threading.Lock();PORT=int(os.environ.get('PORT', '8770'))
HOST=os.environ.get('DANCETRACE_HOST', '127.0.0.1')
PUBLIC_ORIGIN=os.environ.get('RENDER_EXTERNAL_URL', '').rstrip('/')
LINKS=[(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28),(27,31),(28,32)]
LIMBS=[(11,13),(13,15),(12,14),(14,16),(23,25),(25,27),(24,26),(26,28)]

def resolve(key):
 with LOCK:p=FILES.get(key)
 if p is None and isinstance(key,str) and re.fullmatch(r'[a-f0-9]{32}',key):p=WORK/f'{key}.mp4'
 if p is None or not p.exists():raise ValueError('视频不存在，请重新选择文件')
 return p

def metadata(path):
 c=cv2.VideoCapture(str(path));fps=c.get(5);n=c.get(7);w=c.get(3);h=c.get(4);c.release()
 if not fps or not n:raise ValueError('视频无法解码，请使用 MP4/H.264 格式')
 return dict(duration=n/fps,fps=fps,width=w,height=h)

def detector(count=4):
 return mp.tasks.vision.PoseLandmarker.create_from_options(mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL.read_bytes()),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_poses=count,min_pose_detection_confidence=.35,min_pose_presence_confidence=.4,min_tracking_confidence=.4))

def detect(model,frame,ms):
 # No rescaling or enhancement is described as restoring missing detail.
 rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
 r=model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),int(ms))
 return [np.array([[v.x,v.y,v.visibility] for v in person]) for person in r.pose_landmarks]

def centre(p):return p[[11,12,23,24],:2].mean(0)

def encode(p):return np.round(p,4).tolist()

def read_sample(cap,t,fps):
 """Decode forward between samples rather than repeatedly seeking through GOPs."""
 target=max(0,int(round(t*fps)));current=int(cap.get(cv2.CAP_PROP_POS_FRAMES))
 if target<current or target-current>fps*3:
  cap.set(cv2.CAP_PROP_POS_FRAMES,target);current=target
 while current<target:
  if not cap.grab():return False,None
  current+=1
 return cap.read()

def feature(p,aspect):
 xy=p[:,:2]*[aspect,1];v=np.array([xy[b]-xy[a] for a,b in LIMBS]);v/=np.maximum(np.linalg.norm(v,axis=1)[:,None],1e-6)
 vis=np.array([min(p[a,2],p[b,2]) for a,b in LIMBS]);return v,vis

def difference(a,b,aspect_a,aspect_b,mirror=False):
 if a is None or b is None:return None
 b=b.copy()
 if mirror:
  b[:,0]=1-b[:,0]
  for l,r in [(11,12),(13,14),(15,16),(23,24),(25,26),(27,28),(29,30),(31,32)]:b[[l,r]]=b[[r,l]]
 va,qa=feature(a,aspect_a);vb,qb=feature(b,aspect_b);valid=(qa>.6)&(qb>.6)
 if not valid.any():return None
 delta=np.degrees(np.arccos(np.clip((va*vb).sum(1),-1,1)))
 return {'angle':round(float(np.median(delta[valid])),1),'arms':round(float(np.median(delta[:4][valid[:4]])),1) if valid[:4].any() else None,'legs':round(float(np.median(delta[4:][valid[4:]])),1) if valid[4:].any() else None,'valid':int(valid.sum()),'segments':[{ 'name':name,'angle':round(float(value),1),'confidence':round(float(min(qa[i],qb[i])),2)} for i,(name,value) in enumerate(zip(['左上臂','左前臂','右上臂','右前臂','左大腿','左小腿','右大腿','右小腿'],delta)) if valid[i]]}

def still(key,t):
 c=cv2.VideoCapture(str(resolve(key)));c.set(cv2.CAP_PROP_POS_MSEC,max(0,t)*1000);ok,f=c.read();c.release()
 if not ok:return None
 h,w=f.shape[:2];scale=min(320/w,260/h,1);f=cv2.resize(f,(max(1,round(w*scale)),max(1,round(h*scale))))
 good,data=cv2.imencode('.jpg',f,[cv2.IMWRITE_JPEG_QUALITY,72])
 return 'data:image/jpeg;base64,'+base64.b64encode(data).decode() if good else None

def clothing_signature(frame,p):
 h,w=frame.shape[:2];values=[]
 for a,b in [(23,25),(24,26)]:
  if min(p[a,2],p[b,2])<.5:continue
  x,y=((p[a,:2]*.7+p[b,:2]*.3)*[w,h]).astype(int)
  if 2<=x<w-2 and 2<=y<h-2:values.append(float(np.median(cv2.cvtColor(frame[y-2:y+3,x-2:x+3],cv2.COLOR_BGR2GRAY))))
 lower=float(np.median(values)) if values else None
 torso=p[[11,12,23,24],:2].mean(0);x,y=(torso*[w,h]).astype(int)
 upper=float(np.median(cv2.cvtColor(frame[max(0,y-2):min(h,y+3),max(0,x-2):min(w,x+3)],cv2.COLOR_BGR2GRAY))) if 2<=x<w-2 and 2<=y<h-2 else None
 return (upper,lower)

def sample_selected(key,start,end,target,progress):
 path=resolve(key);meta=metadata(path);cap=cv2.VideoCapture(str(path));frames=[];last=None;last_t=None
 times=np.arange(max(0,start),min(end,meta['duration']-.02),1/6)
 with detector() as model, detector(1) as retry_model:
  previous_pose=None;recovered=0;identity=None
  for index,t in enumerate(times):
   ok,f=read_sample(cap,t,meta['fps'])
   if not ok:continue
   people=detect(model,f,t*1000);point=np.array(target if last is None else last)
   candidates=[]
   for p in people:
    c=centre(p);distance=np.linalg.norm((c-point)*[meta['width']/meta['height'],1])
    if np.mean(p[[11,12],2])<.5 or np.count_nonzero(p[[11,12,13,14,23,24],2]>.5)<2:continue
    signature=clothing_signature(f,p)
    if identity is not None and ((signature[1] is not None and identity[1] is not None and abs(signature[1]-identity[1])>55) or (signature[0] is not None and identity[0] is not None and identity[0]<140 and signature[0]>175)):continue
    candidates.append((distance,p,c))
   limit=.20 if last is None else .11
   selected=min(candidates,key=lambda x:x[0]) if candidates else None
   # Re-detect the selected person's local region, with an independent tracker.
   # Resizing changes model input scale; it does not restore image detail.
   if selected is None or selected[0]>=limit:
    h,w=f.shape[:2]
    if previous_pose is not None and last_t is not None and t-last_t<=1:
     visible=previous_pose[previous_pose[:,2]>.5,:2]
     low=visible.min(0) if len(visible) else point-[.2,.35]
     high=visible.max(0) if len(visible) else point+[.2,.5]
     pad=np.maximum((high-low)*.35,[.13,.14]);low-=pad;high+=pad
    else:
     low=point-[.27,.42];high=point+[.27,.5]
    x0,y0=np.maximum(0,np.floor(low*[w,h])).astype(int);x1,y1=np.minimum([w,h],np.ceil(high*[w,h])).astype(int)
    if x1-x0>12 and y1-y0>24:
     crop=f[y0:y1,x0:x1];scale=max(1,512/crop.shape[0]);crop=cv2.resize(crop,None,fx=scale,fy=scale)
     retry=[]
     for p in detect(retry_model,crop,t*1000):
      p[:,0]=(p[:,0]*(x1-x0)+x0)/w;p[:,1]=(p[:,1]*(y1-y0)+y0)/h
      c=centre(p);distance=np.linalg.norm((c-point)*[meta['width']/meta['height'],1])
      signature=clothing_signature(f,p)
      if identity is not None and ((signature[1] is not None and identity[1] is not None and abs(signature[1]-identity[1])>55) or (signature[0] is not None and identity[0] is not None and identity[0]<140 and signature[0]>175)):continue
      if np.mean(p[[11,12],2])>=.5 and distance<limit:retry.append((distance,p,c))
     if retry:selected=min(retry,key=lambda x:x[0]);recovered+=1
   if selected is not None and selected[0]<limit:
    _,p,last=selected;last_t=t;previous_pose=p
    if identity is None:identity=clothing_signature(f,p)
    frames.append({'t':round(float(t),3),'p':encode(p)})
   else:
    frames.append({'t':round(float(t),3),'p':None})
    if last_t is not None and t-last_t>1.0:last=None;previous_pose=None
   if index%12==0:progress(index/max(1,len(times)))
 cap.release();meta['cropRecovered']=recovered;return frames,meta

def audio_offset(a,b):
 bands=[];ff=imageio_ffmpeg.get_ffmpeg_exe()
 for key in [a,b]:
  out=subprocess.run([ff,'-v','error','-i',str(resolve(key)),'-t','60','-vn','-ac','1','-ar','8000','-f','f32le','-'],capture_output=True,timeout=40)
  x=np.frombuffer(out.stdout,dtype=np.float32)
  if x.size<8000 or np.std(x)<1e-6:raise ValueError('音轨不足，请使用两行时间轴手动对齐')
  _,_,z=signal.stft(x,8000,nperseg=512,noverlap=432);power=np.abs(z)
  f=np.array([np.log1p(power[i:j].mean(0)*1000) for i,j in [(3,8),(8,16),(16,32),(32,64),(64,128),(128,240)]])
  f=(f-f.mean(1,keepdims=True))/(f.std(1,keepdims=True)+1e-6);bands.append(f[:,::2])
 a,b=bands;values=[]
 for lag in range(-1500,1501):
  lo=max(0,-lag);hi=min(a.shape[1],b.shape[1]-lag)
  if hi-lo<min(250,a.shape[1]//2,b.shape[1]//2):continue
  aa=a[:,lo:hi];bb=b[:,lo+lag:hi+lag]
  den=np.sqrt((aa*aa).sum(1)*(bb*bb).sum(1))+1e-8
  values.append((float(np.mean((aa*bb).sum(1)/den)),lag*.02))
 if not values:raise ValueError('可比较音轨太短，请手动对齐')
 values.sort(reverse=True);score,lag=values[0]
 return {'offset':round(lag,2),'correlation':round(score,3),'needsConfirmation':True,'message':'候选起点，仅用于确认前预览；不保证逐帧准确' if score>=.35 else '音轨匹配较弱，请手动确认对应动作'}

def segments(rows,predicate,minimum=.5):
 result=[];run=[]
 for row in rows+[None]:
  if row is not None and predicate(row):run.append(row)
  else:
   if run and run[-1]['t']-run[0]['t']+1/6>=minimum:result.append((run[0]['t'],round(run[-1]['t']+1/6,3),run))
   run=[]
 return result

def personal(job,payload):
 offset=float(payload.get('offset',0));start=float(payload.get('start',0));end=min(start+30,float(payload.get('end',start+20)))
 if end<=start:raise ValueError('分析区间无效')
 job['message']='正在检测导师关节点';job['progress']=5
 a,ma=sample_selected(payload['teacher'],start,end,payload['targetA'],lambda x:job.update(progress=5+int(x*35)))
 job['message']='正在检测学生关节点'
 b,mb=sample_selected(payload['student'],start+offset,end+offset,payload['targetB'],lambda x:job.update(progress=40+int(x*35)))
 bm={int(round(f['t']*6)):f for f in b};rows=[]
 for frame in a:
  other=bm.get(int(round((frame['t']+offset)*6)))
  p=np.array(frame['p']) if frame['p'] else None;q=np.array(other['p']) if other and other['p'] else None
  d=difference(p,q,ma['width']/ma['height'],mb['width']/mb['height'],bool(payload.get('mirror')))
  rows.append({'t':frame['t'],'a':frame['p'],'b':other['p'] if other else None,'metric':d,'diagnostic':{'teacherTracked':p is not None,'studentTracked':q is not None}})
 for index,row in enumerate(rows):
  if row['a'] is None:continue
  candidates=[]
  for j in range(max(0,index-5),min(len(rows),index+6)):
   if rows[j]['b'] is None:continue
   d=difference(np.array(row['a']),np.array(rows[j]['b']),ma['width']/ma['height'],mb['width']/mb['height'],bool(payload.get('mirror')))
   if d:candidates.append((d['angle']+abs(j-index)*2,rows[j]['t']+offset))
  if candidates:row['matchTime']=round(min(candidates)[1],3)
 findings=[]
 # Compare each visible limb independently. Missing legs must not discard a reliable arm.
 for name in ['左上臂','左前臂','右上臂','右前臂','左大腿','左小腿','右大腿','右小腿']:
  intervals=[]
  for t in np.arange(start,end,.75):
   chunk=[r for r in rows if t<=r['t']<min(t+1.5,end)]
   measurements=[(r['t'],seg) for r in chunk if r['metric'] for seg in r['metric']['segments'] if seg['name']==name]
   high=[(tm,seg) for tm,seg in measurements if seg['angle']>35]
   if len(measurements)<3 or len(high)<3 or len(high)<len(measurements)*.6:continue
   begin=high[0][0];finish=min(end,high[-1][0]+1/6)
   if intervals and begin<=intervals[-1][1]:intervals[-1][1]=max(intervals[-1][1],finish);intervals[-1][2]+=high
   else:intervals.append([begin,finish,high])
  for begin,finish,evidence in intervals:
   part='手臂' if '臂' in name else '腿部'
   peak,peak_value=max(evidence,key=lambda item:item[1]['angle'])
   moments=[]
   for tm,measurement in sorted(evidence,key=lambda item:item[0]):
    if not moments or tm-moments[-1]['time']>=.5:
     moments.append({'time':round(tm,3),'studentTime':round(tm+offset,3),'text':f'{name}与导师的肢段方向相差约 {measurement["angle"]:.0f}°'})
   moments=moments[:8]
   findings.append(dict(id=uuid.uuid4().hex,source='ai',status='pending',category=f'{name}方向差异',start=round(begin,3),end=round(finish,3),note=f'导师 {peak:.2f} 秒 / 练习 {peak+offset:.2f} 秒：{name}方向与参考相差约 {peak_value["angle"]:.0f}°，此处差异较明显。下方列出这个片段中不同时间的变化，点击可定位回看。角度来自二维画面，视角和身体转向会影响数值。',body=part,moments=moments,evidenceTime=peak,images=[im for im in [still(payload['teacher'],peak),still(payload['student'],peak+offset)] if im],imageTimes=[peak,peak+offset]))
 for begin,finish,failed in segments(rows,lambda r:r['metric'] is None,.66):
  missing_a=sum(r['a'] is None for r in failed);missing_b=sum(r['b'] is None for r in failed)
  reason=('导师人物定位未成功' if missing_a else '')+('；' if missing_a and missing_b else '')+('练习者人物定位未成功' if missing_b else '')
  if not reason:
   details=[]
   for side,label in [('a','导师'),('b','练习者')]:
    counts=[]
    for idx,name in [(11,'左肩'),(12,'右肩'),(13,'左肘'),(14,'右肘'),(15,'左腕'),(16,'右腕'),(23,'左髋'),(24,'右髋'),(25,'左膝'),(26,'右膝'),(27,'左踝'),(28,'右踝')]:
     n=sum(r[side] is not None and r[side][idx][2]<=.6 for r in failed)
     if n>=len(failed)*.5:counts.append(name)
    if counts:details.append(label+'的'+ '、'.join(counts)+'识别可信度不足')
   reason='；'.join(details) or '双方人物已定位，但对应关节未达到比较标准'
  findings.append(dict(id=uuid.uuid4().hex,source='system',status='unreliable',category='此段识别未成功 · 请回看',start=begin,end=min(finish,end),note=reason+'。已尝试人物局部重检；这不代表画面被遮挡，也不代表动作有错。'))
 usable=sum(r['metric'] is not None for r in rows)
 job['result']={'mode':'personal','rows':rows,'findings':sorted(findings,key=lambda f:f['start']),'start':start,'end':end,'offset':offset,'summary':{'frames':len(rows),'usableFrames':usable,'teacherCropRecovered':ma.get('cropRecovered',0),'studentCropRecovered':mb.get('cropRecovered',0)},'method':f'已逐部位比较：{usable}/{len(rows)} 个采样时刻有可比较肢段。看清手臂就比较手臂，不因腿部缺失放弃整帧；差异仍需回看确认，暂不自动判断抢慢拍。'}

def team(job,payload):
 key=payload['video'];meta=metadata(resolve(key));start=max(0,float(payload.get('start',0)));end=min(meta['duration'],start+30,float(payload.get('end',start+20)));cap=cv2.VideoCapture(str(resolve(key)))
 anchors=payload['targets']
 if not 2<=len(anchors)<=12:raise ValueError('请选择 2–12 位成员')
 tracks={i:np.array(v) for i,v in enumerate(anchors)};last={i:start for i in tracks};rows=[]
 with detector(max(6,len(anchors))) as model:
  times=np.arange(start,end,1/6)
  for ii,t in enumerate(times):
   ok,f=read_sample(cap,t,meta['fps'])
   if not ok:continue
   people=detect(model,f,t*1000);chosen={}
   if people:
    cost=np.array([[np.linalg.norm((centre(p)-tracks[i])*[meta['width']/meta['height'],1]) for p in people] for i in tracks]);aa,bb=linear_sum_assignment(cost)
    for i,j in zip(aa,bb):
     if cost[i,j]<.13 and np.mean(people[j][[11,12,23,24],2])>.5:chosen[int(i)]=people[j];tracks[int(i)]=centre(people[j]);last[int(i)]=t
   for i in tracks:
    if t-last[i]>1:tracks[i]=np.array(anchors[i])
   pairs=[]
   for i in sorted(chosen):
    for j in sorted(chosen):
     if j<=i:continue
     d=difference(chosen[i],chosen[j],meta['width']/meta['height'],meta['width']/meta['height'])
     if d:pairs.append({'a':i,'b':j,**d})
   rows.append({'t':round(float(t),3),'people':{str(i):encode(p) for i,p in chosen.items()},'pairs':pairs})
   if ii%12==0:job.update(progress=5+int(ii/max(1,len(times))*75),message='正在跟踪选定成员并比较可见动作')
 cap.release();findings=[];excluded=[];reference=payload.get('reference');auto_group=payload.get('autoGroup',True)
 for st in np.arange(start,max(start,end-.5),2):
  chunk=[r for r in rows if st<=r['t']<st+2];median={};groups=[[i] for i in range(len(anchors))]
  for i in range(len(anchors)):
   for j in range(i+1,len(anchors)):
    ds=[p['angle'] for r in chunk for p in r['pairs'] if p['a']==i and p['b']==j]
    if len(ds)>=6:median[(i,j)]=float(np.median(ds))
  if not median:
   findings.append(dict(id=uuid.uuid4().hex,source='system',status='unreliable',category='遮挡或跟踪不足',start=round(st,2),end=round(min(end,st+2),2),note='可共同比较的成员不足，不判定为不齐。'));continue
  if reference is not None and not any(int(reference) in pair for pair in median):
   findings.append(dict(id=uuid.uuid4().hex,source='system',status='unreliable',category='参考成员跟踪不足',start=round(st,2),end=round(min(end,st+2),2),note='此段缺少可靠参考成员，不能据其他人的动作认定整齐或不齐。'));continue
  while True:
   candidates=[]
   for i in range(len(groups)):
    for j in range(i+1,len(groups)):
     dist=max(median.get(tuple(sorted((a,b))),999) for a in groups[i] for b in groups[j])
     if dist<=22:candidates.append((dist,i,j))
   if not candidates:break
   _,i,j=min(candidates);groups[i]+=groups.pop(j)
  # Only propose exclusion when every group has >=2 reliable tracked members and cross-group gap is large.
  layered=auto_group and len(groups)>=2 and all(len(g)>=2 for g in groups) and all(median.get(tuple(sorted((a,b))),0)>38 for gi,g in enumerate(groups) for h in groups[gi+1:] for a in g for b in h)
  item=dict(id=uuid.uuid4().hex,source='ai',status='pending',start=round(st,2),end=round(min(end,st+2),2),groups=[[i+1 for i in g] for g in groups])
  if layered:
   excluded.append({**item,'category':'疑似分组 · 暂收起组间差异','note':'仅为相似动作分组，尚未确认编排意图。可恢复为普通差异。'});continue
  candidates=[(pair,d) for pair,d in median.items() if d>30 and (reference is None or int(reference) in pair)]
  if candidates:
   pair,d=max(candidates,key=lambda p:p[1]);findings.append({**item,'category':'成员动作差异 · 待确认','members':[i+1 for i in pair],'note':f'成员 {pair[0]+1:02d} 与 {pair[1]+1:02d} 可见动作存在差异。可能是编排层次或时间差，请回看后确认，不代表谁跳错。','images':[im for im in [still(key,st)] if im]})
 job['result']={'mode':'team','rows':rows,'findings':findings,'excluded':excluded,'start':start,'end':end,'summary':{'frames':len(rows),'members':len(anchors)},'method':'实验性多人跟踪与肢段方向比较；仅对明显相似小组暂收起组间差异，支持恢复；未自动理解卡农或镜像编排'}
 if payload.get('example'):
  job['result']['exampleMessage']='已保留范例供同步回看；当前自动结果只比较队内成员，尚未实现范例角色自动对应。'

def run_job(job_id,payload):
 job=JOBS[job_id]
 try:
  with MODEL_LOCK:
   if payload.get('mode')=='team':team(job,payload)
   else:personal(job,payload)
  job.update(status='done',progress=100,message='分析完成，请确认候选差异')
 except Exception as e:job.update(status='error',message=str(e));traceback.print_exc()

class Handler(SimpleHTTPRequestHandler):
 def __init__(self,*a,**kw):super().__init__(*a,directory=str(SITE),**kw)
 def json(self,obj,code=200):
  raw=json.dumps(obj,ensure_ascii=False,allow_nan=False).encode();self.send_response(code);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
 def do_GET(self):
  path=urlparse(self.path).path
  if path.startswith('/api/jobs/'):
   job=JOBS.get(path.rsplit('/',1)[-1]);return self.json(job or {'error':'任务不存在'},200 if job else 404)
  if path.startswith('/media/'):
   key=path.rsplit('/',1)[-1]
   try:p=resolve(key)
   except ValueError:return self.send_error(404)
   size=p.stat().st_size;start=0;end=size-1;partial=False
   header=self.headers.get('Range','')
   if header:
    match=re.fullmatch(r'bytes=(\d*)-(\d*)',header)
    if not match:return self.send_error(416)
    first,last=match.groups()
    if first:start=int(first);end=min(end,int(last)) if last else end
    elif last:start=max(0,size-int(last))
    if start>=size or start>end:
     self.send_response(416);self.send_header('Content-Range',f'bytes */{size}');self.end_headers();return
    partial=True
   self.send_response(206 if partial else 200);self.send_header('Content-Type','video/mp4');self.send_header('Accept-Ranges','bytes');self.send_header('Content-Length',str(end-start+1))
   if partial:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
   self.end_headers()
   try:
    with p.open('rb') as f:
     f.seek(start);remaining=end-start+1
     while remaining:
      data=f.read(min(65536,remaining))
      if not data:break
      self.wfile.write(data);remaining-=len(data)
   except (BrokenPipeError,ConnectionResetError):pass
   return
  if path.startswith('/downloads/'):
   name=path.rsplit('/',1)[-1]
   if not re.fullmatch(r'[a-f0-9]{32}\.mp4',name):return self.send_error(404)
   p=WORK/name
   if not p.exists():return self.send_error(404)
   self.send_response(200);self.send_header('Content-Type','video/mp4');self.send_header('Content-Length',str(p.stat().st_size));self.end_headers();self.wfile.write(p.read_bytes());return
  return super().do_GET()
 def do_POST(self):
  # Only pages from this local app may invoke resource-intensive operations.
  origin=self.headers.get('Origin')
  if origin and origin not in [f'http://127.0.0.1:{PORT}',f'http://localhost:{PORT}',PUBLIC_ORIGIN]:return self.json({'error':'不允许跨站调用'},403)
  try:
   n=int(self.headers.get('Content-Length',0));path=urlparse(self.path).path
   if n<=0 or n>100*1024*1024:return self.json({'error':'文件为空或超过100MB限制'},413)
   raw=self.rfile.read(n)
   if path=='/api/upload':
    key=uuid.uuid4().hex;p=WORK/f'{key}.mp4';p.write_bytes(raw);meta=metadata(p)
    if meta['duration']>180:p.unlink();return self.json({'error':'试用版请使用3分钟以内视频'},400)
    with LOCK:FILES[key]=p
    return self.json({'key':key,'url':'/media/'+key,**meta})
   data=json.loads(raw)
   if path=='/api/evidence':
    stamp=max(0,float(data.get('start',0)));offset=float(data.get('offset',0));keys=[data['teacher']];times=[stamp]
    if data.get('student'):keys.append(data['student']);times.append(max(0,stamp+offset))
    images=[still(key,t) for key,t in zip(keys,times)]
    return self.json({'images':[im for im in images if im],'times':times})
   if path=='/api/detect':
    cap=cv2.VideoCapture(str(resolve(data['key'])));tm=max(0,float(data.get('time',0)));cap.set(cv2.CAP_PROP_POS_MSEC,tm*1000);ok,f=cap.read();cap.release()
    if not ok:raise ValueError('该时刻无法读取画面')
    with MODEL_LOCK,detector(12) as model:ps=detect(model,f,0)
    return self.json({'people':[{'point':centre(p).tolist(),'points':encode(p)} for p in ps]})
   if path=='/api/align':return self.json(audio_offset(data['teacher'],data['student']))
   if path=='/api/analyze':
    with LOCK:
     if any(j['status']=='running' for j in JOBS.values()):return self.json({'error':'已有分析正在运行，请完成后再试'},409)
     key=uuid.uuid4().hex;JOBS[key]={'status':'running','progress':0,'message':'等待本地模型'}
    threading.Thread(target=run_job,args=(key,data),daemon=True).start();return self.json({'job':key})
   if path=='/api/export':
    a,b=resolve(data['teacher']),resolve(data['student']);offset=float(data.get('offset',0));lo=max(0,-offset);length=min(metadata(a)['duration']-lo,metadata(b)['duration']-lo-offset,60)
    if length<=0:raise ValueError('两段视频没有重叠区间')
    name=uuid.uuid4().hex+'.mp4';dest=WORK/name
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-y','-v','error','-ss',str(lo),'-i',str(a),'-ss',str(lo+offset),'-i',str(b),'-filter_complex','[0:v]scale=320:568:force_original_aspect_ratio=decrease,pad=320:568:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30[a];[1:v]scale=320:568:force_original_aspect_ratio=decrease,pad=320:568:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30[b];[a][b]hstack[v]','-map','[v]','-map','0:a?','-t',str(length),'-c:v','libx264','-preset','veryfast','-crf','23','-c:a','aac','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
    subprocess.run(cmd,check=True,capture_output=True,timeout=120);return self.json({'url':'/downloads/'+name,'duration':length,'note':'按已确认起点、原速拼接；不含骨架或镜像效果'})
   return self.json({'error':'接口不存在'},404)
  except Exception as e:self.json({'error':str(e)},400)
 def log_message(self,fmt,*args):
  if '/api/jobs/' not in self.path:super().log_message(fmt,*args)

if __name__=='__main__':
 print(f'DanceTrace local: http://127.0.0.1:{PORT}',flush=True)
 ThreadingHTTPServer((HOST,PORT),Handler).serve_forever()

