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
        if script('return Boolean('+s+')'):return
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
wait("document.querySelectorAll('#dist tbody tr').length===4")
print(script("return document.querySelector('#dist').innerText.slice(-145)"))
if 'start' not in sys.argv:
    wait("document.querySelectorAll('#swaps tbody tr').length===6")
    check("document.querySelectorAll('#changes tbody tr').length>=9")
    screenshot('diagnosis110')
    command('Navigate',url=url+'?pair=prior&route=dev-26&frame=12863#review')
    wait("document.querySelector('#frame').innerText.includes('12863')")
    check("document.querySelector('#delta').innerText.includes('50')&&document.querySelector('#delta').innerText.includes('12')")
    check("document.querySelector('#warn').textContent.length===0")
    check("[...document.querySelectorAll('.cams img')].every(i=>i.naturalWidth>0)")
    screenshot('before110')
    script("document.querySelector('#play').click()")
    wait("!document.querySelector('#frame').innerText.includes('12863')")
    script("document.querySelector('#play').click()")
    select('task','road')
    wait("document.querySelector('#delta').innerText.includes('%')")
    if 'final' in sys.argv:
        select('pair','4')
        wait("document.querySelector('#right').innerText.includes('V1.10') && document.querySelector('#left').innerText.includes('004')")
        select('route','all')
        wait("document.querySelector('#num').innerText.includes('904')")
        script("document.querySelector('#next').click()")
        wait("Number(document.querySelector('#time').value)>0")
        screenshot('area110')
        select('task','occ')
        wait("!document.querySelector('#drop').disabled")
        script("document.querySelector('#drop').click()")
        wait("Number(document.querySelector('#time').value)!=1")
        script("document.querySelector('#truth').click();document.querySelector('#wide').click()")
        wait("document.querySelector('#left').textContent.includes('参考')")
        select('pair','cross')
        wait("document.querySelector('#left').textContent.includes('参考') && document.querySelector('#clip').innerText.includes('V1.10 · 003')")
        command('Navigate',url=url+'?pair=4&route=dev-212&frame=7641#review')
        wait("document.querySelector('#frame').innerText.includes('7641')")
        screenshot('result110')
        if 'locked' in sys.argv:
            select('pair','locked')
            wait("document.getElementById('right').innerText.includes('固定主干')")
            check("document.getElementById('frame').innerText.includes('7641')")
            screenshot('locked110')
            select('pair','trunk')
            wait("document.getElementById('left').innerText.includes('V1.10')")
            check("document.getElementById('warn').innerText.length===0")
    if 'replay' in sys.argv:
        wait("document.querySelector('#choice').options.length===43")
        script("document.querySelector('#compute').open=true")
        select('split','scale')
        check("document.querySelector('#choice').options.length===130")
        select('split','expert')
        check("document.querySelector('#choice').options.length===33")
        select('split','dev')
        select('length','check')
        if 'locked' in sys.argv:
            select('checkpoint','-1')
        script("document.querySelector('#run').click()")
        wait("document.querySelector('#hint').innerText.includes('5 / 5')")
        check("document.querySelector('#right').innerText.includes('V1.10')")
        if 'locked' in sys.argv:
            check("document.getElementById('right').innerText.includes('固定主干')")
        screenshot('custom110')
        select('pair','prior')
        wait("document.getElementById('left').innerText.includes('003')")
    command('SetWindowRect',width=425,height=850,x=0,y=0)
    check("document.body.scrollWidth<=window.innerWidth")
    screenshot('mobile110')
    command('SetWindowRect',width=1480,height=1050,x=0,y=0)
open_page('training')
wait("document.querySelector('#trainHead').innerText.includes('40,000')")
if 'group' in sys.argv:
    wait("document.querySelectorAll('#proof a').length===3")
    check("document.querySelectorAll('#arrival tbody tr').length===4")
    check("document.querySelectorAll('#ablation tbody tr').length===4")
    check("new Set([...document.querySelectorAll('[id]')].map(e=>e.id)).size===document.querySelectorAll('[id]').length")
if 'final' in sys.argv:
    wait("document.querySelectorAll('#results tbody tr').length===8&& !document.getElementById('csv').hidden")
    check("document.querySelectorAll('#lossRows tbody tr').length===4")
    check("document.querySelector('#term').options.length>=20")
    wait("document.querySelectorAll('#proof a').length===3")
    check("document.querySelector('#inside').textContent.includes('3,819')")
    check("document.querySelectorAll('#ablation tbody tr').length===4")
    select('which','2')
    wait("document.querySelectorAll('#proof a').length===3 && document.querySelector('#currentPair').href.includes('pair=2')")
    select('which','4')
    check("document.querySelectorAll('#edgeRows tbody tr').length>=8")
    if 'locked' in sys.argv:
        wait("document.getElementById('guardNote').textContent.includes('有 0 格不同')")
        check("document.querySelectorAll('#fixed tbody tr').length===3")
check("!document.querySelector('#warn').textContent")
screenshot('training110')
print('PASS viewer',sys.argv[1:])
proc.terminate()
