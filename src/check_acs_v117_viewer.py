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




command('Navigate',url=url+'?cohort=all#training')
wait("document.querySelectorAll('#scores tbody tr').length===6")
check("document.querySelectorAll('#auditTable tbody tr').length===4")
check("document.querySelectorAll('#weightTable tbody tr').length===3")
check("document.querySelector('#weightInfo').innerText.includes('误降权 0')")
check("document.querySelectorAll('#paths tbody tr').length===22")
check("document.querySelectorAll('#byGroup tbody tr').length===4")
check("document.querySelector('#scores').innerText.includes('88.38%')")
screenshot('train117')
script("document.querySelector('#caseList a').click()")
wait("document.getElementById('frame').innerText.includes('16892')")
check("document.querySelector('#left').innerText.includes('V1.16')")
check("document.querySelector('#right').innerText.includes('V1.17')")
check("Array.from(document.querySelectorAll('#cameras img')).every(im=>im.naturalWidth===480)")
check("document.querySelector('#a').width>300 && document.querySelector('#b').width>300")
check("document.getElementById('corrections').innerText!=='0 格'")
screenshot('road117')
select('task','margin')
wait("document.getElementById('right').innerText.includes('路肩分数')")
screenshot('margin117')
select('task','occ')
script("document.getElementById('sd').click()")
wait("!document.getElementById('sdNote').hidden")
script("document.getElementById('play').click()")
wait("!document.getElementById('frame').textContent.includes('16892')")
script("document.getElementById('play').click()")
select('lhs','frozen')
wait("document.getElementById('left').innerText.includes('V1.14')")
if 'complete' in sys.argv:
    command('Navigate',url=url+'?cohort=validation#training')
    wait("document.querySelectorAll('#paths tbody tr').length===9")
    check("document.querySelector('#scope').textContent.includes('2,630')")
    check("document.querySelectorAll('#surface tbody tr').length===6")
    screenshot('validation117')
    select('cohort','separate')
    check("document.getElementById('scope').textContent.length>2")
    select('cohort','validation')
    script("document.querySelector('#caseList a[href*=raised_hit]').click()")
    wait("document.getElementById('mode').textContent.includes('独立验证') && !!document.getElementById('frame').textContent")
    check("Array.from(document.querySelectorAll('#cameras img')).every(im=>im.naturalWidth===480)")
    check("document.querySelectorAll('#cameras circle').length>0")
    screenshot('example117')
    select('stage','g1')
    wait("document.getElementById('mode').textContent.includes('001') && document.getElementById('frame').textContent.includes('dev-')")
command('SetWindowRect',width=410,height=960,x=0,y=0)
time.sleep(.5)
check("document.documentElement.scrollWidth<=window.innerWidth+2")
command('SetWindowRect',width=1480,height=1050,x=0,y=0)
if 'replay' in sys.argv:
    wait("document.querySelector('#choice').options.length===43")
    script("document.querySelector('#compute').open=true")
    select('split','scale')
    check("document.querySelector('#choice').options.length===130")
    select('split','expert')
    check("document.querySelector('#choice').options.length===33")
    select('split','dev')
    select('length','check')
    script("document.querySelector('#run').click()")
    wait("document.querySelector('#hint').innerText.includes('5 / 5') || !document.querySelector('#run').disabled")
    check("document.querySelector('#hint').innerText.includes('5 / 5')")
    check("document.querySelector('#right').innerText.includes('V1.17')")
    screenshot('custom117')
check("!document.getElementById('warn').textContent")
print('PASS V1.17',sys.argv[1:])
proc.terminate()
