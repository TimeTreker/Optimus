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
if 'variant' in sys.argv:
    command('Navigate',url=url+'#variants')
    wait("document.querySelectorAll('#trials tbody tr').length===20")
    print(script("return document.getElementById('trials').innerText.slice(-650)"))
    if Path('/public/log/group-002-fused.json').exists():
        fused=json.loads(Path('/public/log/group-002-fused.json').read_bytes())['metrics']
        wait(f"document.getElementById('checkWriter').innerText.includes('{fused['half']:,}')")
    screenshot('variants')
    script("document.querySelector('#trials .row a:last-child').click()")
    wait("document.getElementById('routeArm').hidden===false")
    for key,name in [('nms','保守去重'),('protect','短车道加分'),('floor','短车道原分下限')]:
        script(f"let v=document.getElementById('routeArm'); v.value='{key}';v.dispatchEvent(new Event('change'))")
        wait(f"document.querySelector('#routeBreakdown').innerText.includes('{name}') && document.querySelectorAll('#routeBreakdown tbody tr').length===4")
    script("let v=document.getElementById('pairMode'); v.value='previous'; v.dispatchEvent(new Event('change'))")
    wait("document.querySelector('#routeBreakdown').innerText.startsWith('V1.8')")
    screenshot('variant-routes')
    script("document.querySelectorAll('#trials .row a')[1].click()")
    wait("document.getElementById('stamp').innerText.includes('7617') && document.getElementById('branch').innerText.includes('短车道')")
    screenshot('protect')
    print(script("return document.getElementById('score').innerText"))
    script("let e=document.getElementById('version'); e.value='nms691';e.dispatchEvent(new Event('change'))")
    wait("document.getElementById('stamp').innerText.includes('10754') && document.getElementById('branch').innerText.includes('保守')")
    screenshot('nms691')
    script("let e=document.getElementById('version'); e.value='floor';e.dispatchEvent(new Event('change'))")
    wait("document.getElementById('stamp').innerText.includes('7617') && document.getElementById('branch').innerText.includes('原分下限')")
    screenshot('floor')
    assert script("return document.querySelectorAll('#issueRows tbody tr').length===21 && document.querySelectorAll('#issueRows tbody tr:first-child td').length===13")
    proc.terminate()
    print('QA PASSED variants')
    raise SystemExit(0)
if 'audit' in sys.argv:
    command('Navigate',url=url+'#failures')
    wait("document.querySelectorAll('#issueRows tbody tr').length===21")
    print(script("return document.querySelector('#issueRows').innerText.slice(0,300)"))
    screenshot('failures')
    script("document.querySelector('#issues h2 a').click()")
    wait("document.getElementById('stamp').innerText.includes('7617')")
    print(script("return document.getElementById('score').innerText"))
    assert script("return document.getElementById('worse').innerText.includes('20')")
    screenshot('loss17')
    script("document.getElementById('worse').click()")
    wait("document.getElementById('stamp').innerText.includes('7623')")
    proc.terminate()
    print('QA PASSED audit')
    raise SystemExit(0)
if 'cases' in sys.argv:
    command('Navigate',url=url+'#gain')
    wait("document.getElementById('stamp').innerText.includes('10754')")
    print(script("return document.querySelector('#score').innerText"))
    assert script("return document.getElementById('leftTitle').innerText.includes('V1.7')")
    assert script("return document.getElementById('branch').innerText.includes('V1.8')")
    assert script("return document.getElementById('num').innerText.includes('/ 20')")
    screenshot('gain')
    script("document.querySelector('#traintab').click()")
    wait("!document.getElementById('cases').hidden && document.querySelectorAll('#routeBreakdown tbody tr').length==4")
    script("document.querySelectorAll('#cases a')[1].click()")
    wait("document.getElementById('stamp').innerText.includes('7617')")
    print(script("return document.querySelector('#score').innerText"))
    assert script("return document.getElementById('num').innerText.includes('/ 20')")
    screenshot('drop')
    script("document.getElementById('next').click()")
    wait("!document.getElementById('stamp').innerText.includes('7617')")
    script("let v=document.querySelector('#version');v.value='preview';v.dispatchEvent(new Event('change'))")
    wait("document.getElementById('leftTitle').innerText.includes('V1.7') && document.getElementById('num').innerText.includes('/ 40')")
    assert script("return !document.querySelector('#warn').textContent")
    proc.terminate()
    print('QA PASSED cases')
    raise SystemExit(0)
command('Navigate',url=url)
wait("document.querySelector('#num').textContent.includes(' / 40')")
print(script('return document.body.innerText.slice(0,650)'))
assert script('return document.querySelectorAll("#cams img").length===4 && [...document.querySelectorAll("#cams img")].every(x=>x.naturalWidth>0)')
v15=Path('/public/log/calibration-dev.json').exists()
if v15:
    wait("document.getElementById('poseInfo').innerText.includes('屏蔽')")
    script("document.getElementById('next').click()")
    wait("document.getElementById('poseInfo').innerText.includes('标准差')")
    script("document.getElementById('sd').click()")
    wait("document.getElementById('tileInfo').innerText.includes('隐藏')")
    script("document.getElementById('sd').click()")
screenshot('review')
script("document.getElementById('play').click()")
wait("Number(document.getElementById('time').value)>1")
script("document.querySelector('#play').click();let e=document.querySelector('#layer');e.value='future';e.dispatchEvent(new Event('change'))")
wait("!document.querySelector('#horizon').hidden")
script("document.querySelector('#truth').click(); document.querySelector('#next').click()")
script("document.querySelector('#traintab').click()")
wait("!document.querySelector('#training').hidden && document.querySelectorAll('#terms tbody tr').length===26")
print(script("return document.body.innerText.slice(0,400)"))
wait("document.querySelector('#progress10').innerText.includes('40,000')")
if 'V1.8' in script('return document.body.innerText'):
    wait("document.querySelectorAll('#routing tbody tr').length===13")
    assert script("return document.querySelector('#routing').innerText.includes('局部导航')")
wait("document.querySelectorAll('#groupStats tbody tr').length===4 && document.querySelector('#groupStats').innerText.includes('V1.7')")
screenshot('training')
if json.loads(Path('/public/log/group-results.json').read_text()):
    wait("document.querySelectorAll('#routeBreakdown tbody tr').length===4")
    script("document.getElementById('diagBox').scrollIntoView({block:'center'})")
    screenshot('routes')
    print(script("return document.getElementById('routeBreakdown').innerText.slice(0,460)"))
    if script("return document.getElementById('routeGroup').options.length>1"):
        script("let s=document.querySelector('#pairMode'); s.value='previous'; s.dispatchEvent(new Event('change'))")
        wait("document.querySelector('#routeBreakdown').innerText.startsWith('V1.8')")
        screenshot('previous')
    script('window.scrollTo(0,0)')
if script("return !document.getElementById('routePanel').hidden"):
    script("document.getElementById('routePanel').scrollIntoView({block:'center'})")
    screenshot('routing')
    script('window.scrollTo(0,0)')
command('SetWindowRect',width=408,height=850,x=0,y=0)
script("document.getElementById('reviewtab').click()")
wait("!document.querySelector('#review').hidden")
screenshot('mobile')
print(script("return [window.innerWidth, document.body.scrollWidth]"))
assert script('return document.body.scrollWidth<=window.innerWidth+1')
assert not script('return document.querySelector("#warn").textContent')
if 'replay' in sys.argv:
    command('SetWindowRect',width=1480,height=1040,x=0,y=0)
    script("let e=document.querySelector('#version');e.value='custom';e.dispatchEvent(new Event('change'))")
    wait("!document.querySelector('#compute').hidden")
    wait("document.querySelector('#subset').options.length===5")
    assert script("return document.querySelector('#choice').options.length===43")
    script("let e=document.querySelector('#split');e.value='scale';e.dispatchEvent(new Event('change'))")
    scale=script("return document.querySelector('#choice').options.length")
    script("let e=document.querySelector('#split');e.value='expert';e.dispatchEvent(new Event('change'))")
    assert scale+script("return document.querySelector('#choice').options.length")==163
    script("let e=document.querySelector('#split');e.value='scale';e.dispatchEvent(new Event('change'))")
    script("let e=document.querySelector('#subset');e.value='1';e.dispatchEvent(new Event('change'))")
    assert script("return document.querySelector('#choice').options.length===32")
    script("let e=document.querySelector('#split');e.value='expert';e.dispatchEvent(new Event('change'))")
    assert script("return document.querySelector('#choice').options.length===9")
    script("let e=document.querySelector('#subset');e.value='2';e.dispatchEvent(new Event('change'))")
    script("document.querySelector('#choice').value='expert-410'")
    assert script("return document.querySelector('#choice').value==='expert-410'")
    if script("return document.querySelector('#checkpoint').options.length>1"):
        script("let e=document.querySelector('#checkpoint'); e.selectedIndex=e.options.length-1")
    script("document.querySelector('#arm').value='floor';document.querySelector('#infer').click()")
    for _ in range(180):
        if script("return document.querySelector('#result').textContent.includes('已可播放')"):break
        time.sleep(1)
    else:
        raise ValueError(script("return document.querySelector('#result').textContent"))
    print(script("return document.querySelector('#result').textContent"))
    assert script('return [...document.querySelectorAll("#cams img")].every(x=>x.naturalWidth>0)')
    script("document.querySelector('#infer').click();let e=document.querySelector('#layer');e.value='state';e.dispatchEvent(new Event('change'));document.querySelector('#truth').click()")
    if v15:
        script("document.getElementById('next').click()")
        wait("document.getElementById('poseInfo').innerText.includes('标准差')")
    wait("document.querySelector('#score').innerText.includes('固定方向误差')")
    script("let e=document.querySelector('#deltaKey');e.value='fixed';e.dispatchEvent(new Event('change'))")
    assert script("return document.getElementById('branch').innerText.includes('短车道原分下限')")
    screenshot('requested')
if Path('/public/log/architecture.svg').is_file():
    command('SetWindowRect',width=1550,height=1100,x=0,y=0)
    command('Navigate',url=url+'log/architecture.svg')
    wait("document.documentElement.localName==='svg'")
    assert script('return Array.from(document.querySelectorAll("text")).every(t=>t.getBBox().x+t.getBBox().width<=1512)')
    screenshot('architecture')
proc.terminate()
print('QA PASSED')


