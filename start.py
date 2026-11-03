"""Open DanceTrace and keep its local service alive independently of the chat."""
import subprocess,sys,time,webbrowser,urllib.request,os
from pathlib import Path
root=Path(__file__).resolve().parent
url='http://127.0.0.1:8770/'
def ready():
 try:
  with urllib.request.urlopen(url,timeout=1) as r:return 'DanceTrace' in r.read(4096).decode('utf-8')
 except Exception:return False
if not ready():
 log=root/'local-server.log'
 with log.open('ab') as stream:
  subprocess.Popen([sys.executable,str(root/'server.py')],cwd=str(root),stdout=stream,stderr=stream,creationflags=(subprocess.CREATE_NO_WINDOW|subprocess.DETACHED_PROCESS) if os.name=='nt' else 0,start_new_session=os.name!='nt')
 for _ in range(40):
  if ready():break
  time.sleep(.5)
 else:raise SystemExit('启动失败，请查看 local-server.log，或运行 python server.py 检查依赖。')
webbrowser.open(url)
print('舞迹已启动：'+url)
