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





command('Navigate',url=url+'?cohort=validation&arrival=late#training')
wait("document.querySelectorAll('#result tbody tr').length===16")
check("document.querySelectorAll('#misses tbody tr').length===20")
check("document.querySelector('#cards').innerText.includes('83 → 92')")
screenshot('fit130')
for k in ('blind','g4'):
    select('cohort',k)
    check("document.querySelector('#cards').innerText.length>20")
select('lossModel','18')
if 'stress' in sys.argv:
    select('cohort','stress')
    wait("document.getElementById('arrival').disabled && document.querySelector('#cards').innerText.includes('272')")
    command('Navigate',url=url+'?stage=stress&areas=1&buffer=2#review')
    wait("document.querySelector('#frame').innerText.includes('expert-')")
    check("document.querySelector('#arrivalNote').innerText.includes('迟到')")
    screenshot('stress130')
    check("!document.querySelector('#warn').textContent")
for k,tag,frame in [('validation','expert-318',23439),('blind','expert-114',17195),('g4','dev-26',None),('g1','dev-212',None)]:
    command('Navigate',url=url+f'?stage={k}&route={tag}&frame={frame}&areas=1&buffer=2#review')
    wait(f"document.querySelector('#frame').innerText.includes('{tag}')")
    check("document.querySelectorAll('#cameras img').length===4 && Array.from(document.querySelectorAll('#cameras img')).every(x=>x.naturalWidth>0)")
    check("document.querySelector('#right').textContent==='V1.30'")
    check("document.querySelector('#a').width>200 && document.querySelector('#b').width>200")
    if k=='validation':
        check("document.querySelector('#delta').innerText.includes('3')")
        screenshot('road130')
        for layer in ['p','same','near','camera','clear','state','height','conflict','boundary','inside']:
            select('task',layer)
            time.sleep(.13)
            check("!document.querySelector('#warn').textContent")
        select('rhs','v22')
        wait("document.querySelector('#right').textContent==='V1.22'")
        script("document.getElementById('play').click()")
        wait("!document.querySelector('#frame').innerText.includes('23439')")
        script("document.getElementById('play').click()")
    check("!document.querySelector('#warn').textContent")
command('SetWindowRect',width=480,height=960,x=0,y=0)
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
    check("document.querySelector('#right').innerText.includes('V1.30')")
    screenshot('custom130')
check("!document.getElementById('warn').textContent")
print('PASS V1.30',sys.argv[1:])
proc.terminate()
