"""QA inside a disposable CPU-only container with no outside network."""
import os,time,subprocess,json,socket,threading,base64,sys
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from pathlib import Path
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
    for _ in range(140):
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


if 'probe' in sys.argv:
    version='19' if 'v19' in sys.argv else '18'
    command('Navigate',url=url+'log/perception.html?model='+version+'&route=loss34&task=boundary')
    wait("document.querySelectorAll('#official tbody tr').length>=3")
    print(script("return document.querySelector('#official').innerText.slice(-200)"))
    if 'first' in sys.argv:
        wait("document.querySelector('#progress').value>0")
        print(script("return document.querySelector('#phase').textContent"))
    else:
        wait("document.querySelector('#frame').innerText.includes('7525')")
        check("document.querySelector('#lane').innerText.includes('IoU') && document.querySelector('#summary').innerText.includes('漏画')")
        check("document.getElementById('a').value==='truth' && document.getElementById('b').value==='native'")
        if 'roads' in sys.argv:check("document.querySelectorAll('#areas tbody tr').length===3")
        check("document.querySelectorAll('#scores tbody tr').length===5")
        check("document.querySelector('#num').innerText.includes('/ 34')")
        check("[...document.querySelectorAll('#cams img')].every(e=>e.naturalWidth>0)")
        if 'roads' in sys.argv:
            select('task','road')
            wait("!document.querySelector('#better').disabled")
            script("document.querySelector('#compare').click()")
            wait("document.querySelector('#lane').textContent.includes('→')")
            print(script("return document.querySelector('#summary').innerText"))
            screenshot('pairedRoad'+version)
            script("document.querySelector('#worse').click()")
            wait("!document.querySelector('#frame').innerText.includes('7525')")
            script("document.querySelector('#single').click()")
            wait("document.querySelector('#lane').innerText.includes('IoU')")
        screenshot('perception'+version)
        select('a','truth')
        select('b','native')
        select('task','center')
        wait("document.getElementById('bm').innerText.includes('矢量')")
        select('task','occupied')
        select('route','overall')
        wait("document.getElementById('num').innerText.includes('/ 904')")
        script("document.querySelector('#next').click()")
        wait("document.querySelector('#frame').innerText.includes('7527')")
        check("document.getElementById('ac').width>100")
        if 'roads' in sys.argv and version=='19':
            command('Navigate',url=url+'log/perception.html?model=19&route=dev-212&task=occupied&frame=7641')
            wait("document.querySelector('#frame').innerText.includes('7641') && document.querySelector('#summary').innerText.includes('占用判空 27 格')")
            check("!document.querySelector('#missLegend').hidden")
            screenshot('occupied19')
            command('Navigate',url=url+'log/perception.html?model=19&route=dev-119&frame=58622&a=road18&b=road19')
            wait("document.querySelector('#frame').innerText.includes('58622') && document.querySelector('#lane').innerText.includes('78.93% → 75.93%')")
            check("document.querySelector('#probecheck').innerText.includes('457')")
            print(script("return document.querySelector('#summary').innerText"))
            screenshot('roadDrop19')
        command('SetWindowRect',width=425,height=840,x=0,y=0)
        check("document.body.scrollWidth<=window.innerWidth")
    proc.terminate()
    print('QA PASSED perception')
    raise SystemExit(0)
if 'equal' in sys.argv:
    open_page('review')
    wait("document.querySelector('#num').innerText.includes('/ 40')&&document.querySelector('#equity').innerText.includes('等量')")
    print(script("return [document.querySelector('#equity').innerText,document.querySelector('#stamp').innerText]"))
    wait("document.querySelector('#score').innerText.includes('道路 IoU') && document.querySelector('#legend').innerText.includes('漏画')")
    check("document.getElementById('deltaKey').value==='roadIoU'")
    print(script("return document.getElementById('score').innerText"))
    screenshot('matched19')
    select('version','preview')
    wait("document.querySelector('#version').value==='preview' && document.querySelector('#which').textContent.includes('dev-308')")
    print(script("return document.querySelector('#equity').innerText"))
    select('version','paired691')
    wait("document.querySelector('#num').innerText.includes('/ 30')")
    select('pairedGroup','1')
    wait("document.querySelector('#equity').innerText.includes('10,000')")
    check("!document.querySelector('#warn').textContent")
    print('EQUAL OK')
    proc.terminate()
    raise SystemExit(0)
open_page('failures')
wait("document.querySelectorAll('#issueRows tbody tr').length===38")
check("document.querySelector('#issueRows').innerText.includes('34 帧')")
screenshot('audit19')
script("document.querySelector('#issues h2 a').click()")
wait("document.querySelector('#stamp').innerText.includes('7525')")
check("document.querySelector('#num').innerText.includes('/ 34')")
check("document.querySelector('#worse').innerText.includes('34')")
check("[...document.querySelectorAll('#cams img')].every(e=>e.naturalWidth>0)")
print(script("return document.querySelector('#score').innerText"))
screenshot('original19')
script("document.querySelector('#worse').click()")
wait("document.querySelector('#stamp').innerText.includes('7527')")
script("document.querySelector('#traintab').click()")
wait("document.querySelectorAll('#terms tbody tr').length===30")
check("document.querySelector('#routing').innerText.includes('局部导航')")
check("!document.querySelector('#warn').textContent")
wait("document.querySelectorAll('#nativeAreas tbody tr').length>=2")
if 'roads' in sys.argv:wait("document.querySelectorAll('#nativeAreas tbody tr').length===12")
screenshot('training19')
if 'final' in sys.argv:
    wait("document.querySelectorAll('#groupStats tbody tr').length===12")
    wait("document.querySelectorAll('#routeBreakdown tbody tr').length===4")
    check("document.querySelectorAll('#trials tbody tr').length===3")
    print(script("return document.querySelector('#trials').innerText"))
    script("document.querySelector('#trialBox').scrollIntoView()")
    screenshot('final19')
    select('pairMode','previous')
    wait("document.querySelector('#routeBreakdown').innerText.startsWith('V1.9')")
    for key in ['drop','cross','gain']:
        script(f"[...document.querySelectorAll('#trials a')].find(a=>a.hash==='#{key}').click()")
        wait("document.querySelector('#version').value==='"+key+"' && document.querySelector('#branch').innerText.includes('V1.9') && document.querySelector('#num').innerText.includes('/')")
        check("document.getElementById('right').width>0")
        screenshot(key+'19')
        script("document.querySelector('#traintab').click()")
script("document.querySelector('#reviewtab').click()")
select('version','preview')
wait("document.querySelector('#num').textContent.includes('/ 40')")
script("document.getElementById('play').click()")
wait("Number(document.getElementById('time').value)>1")
script("document.querySelector('#play').click()")
screenshot('review19')
command('SetWindowRect',width=410,height=860,x=0,y=0)
check("document.body.scrollWidth<=window.innerWidth")
screenshot('mobile19')
if 'replay' in sys.argv:
    command('SetWindowRect',width=1480,height=1050,x=0,y=0)
    select('version','custom')
    wait("document.querySelector('#choice').options.length===43")
    select('split','scale')
    check("document.querySelector('#choice').options.length===130")
    select('split','expert')
    check("document.querySelector('#choice').options.length===33")
    select('choice','expert-410')
    select('arm','normal')
    script("document.querySelector('#infer').click()")
    for _ in range(150):
        if script("return document.querySelector('#result').innerText.includes('已可播放')"):break
        time.sleep(1)
    else:raise ValueError(script("return document.querySelector('#result').textContent"))
    print(script("return document.querySelector('#result').textContent"))
    wait("document.querySelector('#score').innerText.includes('固定方向误差')")
    check("document.querySelector('#branch').innerText.includes('时序置信度')")
    screenshot('custom19')
    script("document.querySelector('#infer').click()")
proc.terminate()
print('QA PASSED')
