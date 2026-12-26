"""QA inside a disposable CPU-only container with no outside network."""
import os,time,subprocess,json,socket,threading,base64,sys
from pathlib import Path
url='http://127.0.0.1:8000/'
if 'replay' in sys.argv:
    from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
    class Site(SimpleHTTPRequestHandler):
        def __init__(self,*args,**kw):super().__init__(*args,directory='/public',**kw)
        def log_message(self,*args):pass
        def do_GET(self):
            if self.path=='/log/infer.json' and 'replay' in sys.argv:
                index=json.loads(Path('/public/log/infer.json').read_bytes())
                index['addr']='127.0.0.1:8000'
                self.send_response(200)
                self.send_header('Content-Type','application/json')
                self.end_headers()
                self.wfile.write(json.dumps(index).encode())
                return
            super().do_GET()
    port=int(Path('/work/viewer-url.txt').read_text().strip().split(':')[1])
    server=ThreadingHTTPServer(('127.0.0.1',port),Site)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    url=f'http://127.0.0.1:{port}/'
os.mkdir('/tmp/prof')
Path('/tmp/prof/user.js').write_text('user_pref("marionette.port", 2828);\nuser_pref("browser.shell.checkDefaultBrowser", false);\nuser_pref("browser.startup.page", 0);\n')
proc=subprocess.Popen(['/ff/firefox','--headless','--marionette','--no-remote','-profile','/tmp/prof','about:blank'],
    env=dict(os.environ,LD_LIBRARY_PATH='/ff:/gnome:/core',MOZ_HEADLESS_WIDTH='1440',MOZ_HEADLESS_HEIGHT='1050'),
    stdout=open('/work/staged-firefox.log','w'),stderr=subprocess.STDOUT)
for _ in range(150):
    if proc.poll() is not None:raise RuntimeError(Path('/work/staged-firefox.log').read_text()[-600:])
    try:
        sock=socket.create_connection(('127.0.0.1',2828),1);break
    except OSError:time.sleep(.2)
sock.settimeout(30)
reader=sock.makefile('rb')
def recv():
    a=b''
    while (b:=reader.read(1))!=b':':
        if not b: raise EOFError
        a+=b
    return json.loads(reader.read(int(a)))
print(recv())
idx=0
def command(name,**data):
    global idx
    idx+=1
    message=json.dumps([0,idx,'WebDriver:'+name,data]).encode()
    sock.sendall(str(len(message)).encode()+b':'+message)
    _,_,error,result=recv()
    if error:raise ValueError(error)
    return result.get('value') if isinstance(result,dict) else result
command('NewSession',capabilities={'alwaysMatch':{'acceptInsecureCerts':False}})
def script(s):
    return command('ExecuteScript',script=s,args=[],newSandbox=True)
def wait(s):
    for _ in range(950 if 'replay' in sys.argv else 140):
        if script('return document.readyState!==\'loading\' && !!document.querySelector(\'#frame\') && Boolean('+s+')'):return
        time.sleep(.2)
    raise ValueError(script('return document.body.innerText.slice(0,650)'))
def screenshot(f):
    time.sleep(.35)
    Path('/work/'+f+'.png').write_bytes(base64.b64decode(command('TakeScreenshot',id=None,full=False,highlights=[])))
def open_page(key):
    command('Navigate',url=url+'#'+key)

def check(test):
    assert script('return !!('+test+')'),test


def select(el,value):
    script(f"let e=document.getElementById('{el}'); e.value='{value}'; e.dispatchEvent(new Event('change'))")


open_page('diagnosis')
wait("document.querySelectorAll('#recordList tbody tr').length==28")
select('scope','all')
check("document.querySelectorAll('#recordList tbody tr').length==221")
select('scope','bad')
screenshot('diagnosis111')
command('Navigate',url=url+'?route=dev-212&frame=7641#review')
wait("document.querySelector('#frame').innerText.includes('7641')")
check("!document.getElementById('note').hidden && document.querySelectorAll('.cams circle').length>0")
check("[...document.querySelectorAll('.cams img')].every(i=>i.naturalWidth>0)")
check("!document.querySelector('#warn').textContent")
screenshot('case111')
script("document.querySelectorAll('#cameras div')[1].click()")
wait("document.querySelector('#zoom').open && document.querySelectorAll('#large circle').length>0")
screenshot('rear111')
script("document.querySelector('#closeZoom').click();document.querySelector('#large').replaceChildren()")
script("document.getElementById('overlay').click()")
wait("document.querySelectorAll('.cams circle').length===0")
script("document.querySelector('#play').click()")
wait("!document.querySelector('#frame').innerText.includes('7641')")
script("document.querySelector('#play').click()")
select('task','road')
wait("document.querySelector('#delta').innerText.includes('%')")
if 'group' in sys.argv or 'final' in sys.argv:
    check("document.getElementById('right').innerText.includes('V1.11')")
    select('route','all')
    select('task','boundary')
    wait("!document.getElementById('gain').disabled")
    script("document.getElementById('gain').click()")
    wait("Number(document.querySelector('#time').value)>0")
    screenshot('edge111')
if 'replay' in sys.argv:
    wait("document.querySelector('#choice').options.length===43")
    script("document.querySelector('#compute').open=true")
    select('split','scale')
    check("document.querySelector('#choice').options.length===130")
    select('split','expert')
    check("document.querySelector('#choice').options.length===33")
    select('split','dev')
    select('length','check')
    select('variant','scaled' if 'final' in sys.argv else 'thin')
    script("document.querySelector('#run').click()")
    wait("document.querySelector('#hint').innerText.includes('5 / 5')")
    wait("document.querySelector('#right').innerText.includes('V1.11')")
    select('task','inside')
    wait("document.querySelector('#right').innerText.includes('校准')" if 'final' in sys.argv else "document.querySelector('#right').innerText.includes('轮廓')")
    screenshot('custom111')
    if 'bridge' in sys.argv:
        select('variant','memory')
        script("document.querySelector('#run').click()")
        wait("document.querySelector('#hint').innerText.includes('5 / 5')")
        wait("document.querySelector('#right').innerText.includes('单帧补偿')")
    select('pair','base')
    wait("document.getElementById('right').innerText.includes('V1.10')")
command('SetWindowRect',width=425,height=850,x=0,y=0)
check("document.body.scrollWidth<=window.innerWidth")
screenshot('mobile111')
command('SetWindowRect',width=1480,height=1050,x=0,y=0)
open_page('training')
wait("document.querySelector('#trainHead').innerText.includes('40,000')")
if 'final' in sys.argv:
    wait("document.querySelectorAll('#results tbody tr').length===10 && !document.getElementById('csv').hidden")
    check("document.querySelectorAll('#inroad tbody tr').length===5")
    check("document.querySelectorAll('#edges tbody tr').length===10")
    check("document.querySelectorAll('#lossRows tbody tr').length===4")
    check("document.querySelector('#term').options.length>=5")
    check("document.querySelector('#verification').innerText.includes('差异 0 格')")
check("!document.querySelector('#warn').textContent")
screenshot('training111')
if 'natural' in sys.argv:
    wait("document.querySelectorAll('#trStats tbody tr').length===12")
    script("document.querySelector('#examples a').click()")
    wait("document.querySelector('#right').innerText.includes('训练回放') && document.querySelector('#note').innerText.includes('蓝圈')")
    check("document.querySelector('#pair').value==='natural'")
    check("document.querySelector('#route').value!=='all'")
    check("document.querySelector('#warn').innerText.length===0")
    screenshot('trainExample111')
if 'bridge' in sys.argv:
    check("document.querySelectorAll('#historyTable tbody tr').length===4")
    script("document.querySelector('#historyLinks a').click()")
    wait("document.querySelector('#frame').innerText.includes('67449') && document.querySelector('#note').innerText.includes('历史帧')")
    check("document.querySelector('#pair').value==='carry' && document.querySelector('#note').innerText.includes('命中 0 → 2')")
    check("!document.querySelector('#warn').textContent")
    screenshot('bridge111')
    command('Navigate',url=url+'?pair=carry&task=inside&route=expert-352&frame=7978#review')
    wait("document.querySelector('#frame').innerText.includes('7978') && document.querySelector('#note').innerText.includes('历史帧')")
    screenshot('miss111')
    command('Navigate',url=url+'?pair=bridge&task=inside&route=dev-212&frame=7641#review')
    wait("document.querySelector('#frame').innerText.includes('7641') && document.querySelector('#pair').value==='bridge'")
    command('Navigate',url=url+'?pair=scaled&task=boundary&route=dev-212&frame=7665#review')
    wait("document.querySelector('#frame').innerText.includes('7665') && document.querySelector('#pair').value==='scaled'")
    check("!document.querySelector('#warn').textContent")
    screenshot('boundary111')
print('PASS viewer',sys.argv[1:])
proc.terminate()
