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
wait("!document.querySelector('#training').hidden && document.querySelectorAll('#terms tbody tr').length===22")
print(script("return document.body.innerText.slice(0,400)"))
wait("document.querySelector('#progress10').innerText.includes('10,000')")
if 'V1.5' in script('return document.body.innerText'):
    wait("document.querySelectorAll('#routing tbody tr').length===13")
    assert script("return document.querySelector('#routing').innerText.includes('局部导航')")
if v15 and Path('/public/log/comparison.json').is_file():
    wait("document.querySelectorAll('#groupStats tbody tr').length===3")
    if Path('/public/log/link-audit.json').exists():
        wait("document.querySelectorAll('#linkStats a').length===3 && document.querySelector('#linkStats').innerText.includes('1,723')")
screenshot('training')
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
    if v15:
        script("let e=document.querySelector('#split');e.value='scale';e.dispatchEvent(new Event('change'))")
    else:
        wait("document.querySelector('#subset').options.length===46")
        script("let e=document.querySelector('#subset');e.value='1';e.dispatchEvent(new Event('change'))")
    assert script("return document.querySelector('#choice').options.length===32")
    script("let e=document.querySelector('#split');e.value='expert';e.dispatchEvent(new Event('change'))")
    assert script("return document.querySelector('#choice').options.length===9")
    script("document.querySelector('#choice').value='expert-312'")
    assert script("return document.querySelector('#choice').value==='expert-312'")
    script("document.querySelector('#infer').click()")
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
    screenshot('requested')
if v15 and Path('/public/log/paired-frames.json').is_file() and Path('/public/log/comparison.json').is_file():
    command('SetWindowRect',width=1480,height=1040,x=0,y=0)
    script("document.querySelector('#traintab').click()")
    wait("document.querySelectorAll('#pairedTable tbody tr').length===4")
    script("document.querySelector('#pairedTable a').click()")
    wait("!document.querySelector('#compareActions').hidden && document.querySelector('#diff').innerText.length>0")
    assert script("return document.querySelector('#scene').options.length===4")
    script("let e=document.querySelector('#time');e.value=20;e.dispatchEvent(new Event('input'))")
    wait("location.hash.endsWith('-20') && document.querySelector('#num').textContent.startsWith('21 / ')")
    script("document.querySelector('#next').click()")
    wait("location.hash.endsWith('-21') && document.querySelector('#poseInfo').innerText.includes('标准差')")
    if Path('/public/log/lane-audit.json').exists():
        wait("document.querySelector('#deltaKey').options.length===7")
        script("let e=document.querySelector('#deltaKey');e.value='occ';e.dispatchEvent(new Event('change'))")
        wait("document.querySelector('#diff').innerText.includes('V1.5')")
    for button in ['better','worse']:
        if script("return !document.querySelector('#"+button+"').disabled"):
            old=script('return location.hash')
            script("document.querySelector('#"+button+"').click()")
            wait("location.hash!=="+json.dumps(old))
            print(button,script("return [location.hash,document.querySelector('#diff').innerText]"))
            screenshot('paired-'+button)
    if Path('/public/log/lane-audit.json').exists():
        wait("!document.querySelector('#heatChoice').hidden")
        script("let e=document.getElementById('layer');e.value='heat';e.dispatchEvent(new Event('change'))")
        wait("document.querySelector('#leftFoot').innerText.includes('最高分') && document.querySelector('#rightFoot').innerText.includes('最高分')")
        screenshot('score-map')
    bookmark=script('return location.href')
    command('Navigate',url=url)
    command('Navigate',url=bookmark)
    wait("document.querySelector('#version').value==='paired' && document.querySelector('#diff').innerText.length>0")
    assert script('return location.href')==bookmark
    if Path('/public/log/lane-audit.json').exists():
        for target,frame,screen in [('dev-26-5','12695','gain'),('dev-691-192','11134','loss')]:
            command('Navigate',url=url+'#pair-'+target)
            wait("document.querySelector('#stamp').innerText==='帧 "+frame+"' && document.querySelector('#diff').innerText.length>0")
            assert script("return [...document.querySelectorAll('#cams img')].every(x=>x.naturalWidth>0)")
            print(target,script("return document.querySelector('#diff').innerText"))
            if screen=='gain':
                script("let a=document.querySelector('#right'),r=a.getBoundingClientRect(),s=Math.min((r.height-20)/80,(r.width-18)/40);a.dispatchEvent(new MouseEvent('click',{clientX:r.left+r.width/2+.228*s,clientY:r.top+r.height/2+8.541*s}))")
                wait("document.querySelector('#laneInfo').textContent.includes('几何质量')")
                print(script("return document.querySelector('#laneInfo').textContent"))
            screenshot('paired-'+screen)
        command('Navigate',url=url+'#pair-dev-212-220')
        wait("document.querySelector('#diff').innerText.includes('无当前标注')")
        assert not script("return document.querySelector('#warn').innerText")
if Path('/public/log/architecture.svg').is_file():
    command('SetWindowRect',width=1550,height=1100,x=0,y=0)
    command('Navigate',url=url+'log/architecture.svg')
    wait("document.documentElement.localName==='svg'")
    assert script('return Array.from(document.querySelectorAll("text")).every(t=>t.getBBox().x+t.getBBox().width<=1512)')
    screenshot('architecture')
proc.terminate()
print('QA PASSED')
