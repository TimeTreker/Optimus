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




open_page('training')
wait("document.querySelectorAll('#scores tbody tr').length>=2")
check("document.querySelectorAll('#auditTable tbody tr').length===2")
check("document.querySelectorAll('#weightTable tbody tr').length===3")
check("document.querySelector('#weightInfo').innerText.includes('误降权 0')")
if 'complete' in sys.argv:
    check("document.querySelector('#scores').innerText.includes('88.38%')")
    check("document.querySelectorAll('#caseList a').length===6")
    check("document.querySelectorAll('#paths tbody tr').length===22")
    check("document.querySelectorAll('#generalTable tbody tr').length===7")
    check("document.querySelectorAll('#byGroup tbody tr').length===4")
    check("document.querySelector('#regional').innerText.includes('V1.16')")
    check("document.querySelectorAll('#semanticTable tbody tr').length>=4")
    check("document.querySelectorAll('#withdrawals tbody tr').length===4")
    check("document.querySelectorAll('#routeDeltas tbody tr').length===22")
    check("document.querySelector('#decision').innerText.includes('1,331')")
    check("document.querySelector('#recovery').innerText.includes('189')")
    check("document.querySelector('#routeDeltas a[href*=\"37374\"]')!==null")
    check("document.querySelectorAll('#flowCounts tbody tr').length===7")
    screenshot('final116')
    for subset in ['hold','rest','down','all']:
        select('cohort',subset)
        check("document.querySelectorAll('#scores tbody tr').length===6")
        check("!document.querySelector('#scores').innerText.includes('NaN')")
    script("document.querySelector('#flow').scrollIntoView({block:'center'})")
    time.sleep(.4)
    screenshot('flow116')
    script("document.querySelector('#flow').scrollIntoView({block:'start'})")
    script("document.querySelector('#toPaths').click()")
    time.sleep(.5)
    screenshot('paths116')
    for target in [37374,13017,36686,13239]:
        addr=script(f"return Array.from(document.querySelectorAll('#routeDeltas a')).find(a=>a.href.includes('frame={target}&')).href")
        command('Navigate',url=addr)
        wait(f"document.querySelector('#frame').textContent.includes('{target}') && !document.getElementById('areaNote').hidden")
        check("document.querySelector('#right').innerText.includes('V1.16')")
        if target==37374:
            screenshot('recovered116')
            check("document.querySelectorAll('#evidence tbody tr').length>=9")
            script("document.querySelector('#proof').open=true;document.querySelector('#proof').scrollIntoView({block:'center'})")
            time.sleep(.35)
            screenshot('evidence116')
        command('Navigate',url=url+'#training')
        wait("document.querySelectorAll('#routeDeltas tbody tr').length===22")
    for i in [0,1,2,3,4,5]:
        addr=script(f"return document.querySelectorAll('#caseList a')[{i}].href")
        command('Navigate',url=addr)
        wait("document.querySelector('#frame').textContent.includes(new URLSearchParams(location.search).get('frame'))")
        check("document.querySelector('#right').innerText.includes('V1.16') && document.querySelector('#left').innerText.includes('V1.15')")
        check("Array.from(document.querySelectorAll('#cameras img')).every(x=>x.naturalWidth===480)")
        if i in [0,3,4]:screenshot('case116-'+str(i))
        command('Navigate',url=url+'#training')
        wait("document.querySelectorAll('#caseList a').length===6")
select('cohort','positive')
check("document.querySelector('#scores').innerText.includes('23 / 23')")
screenshot('training116')
phase='g4' if 'complete' in sys.argv else 'preview' if 'preview' in sys.argv else 'ref'
command('Navigate',url=url+f'?stage={phase}&route=dev-772&frame=13139&task=inside#review')
wait("document.getElementById('frame').textContent.includes('13139')")
check("Array.from(document.querySelectorAll('#cameras img')).every(x=>x.naturalWidth===480)")
check("document.querySelector('#right').innerText.includes('V1.16')" if phase!='ref' else "document.querySelector('#right').innerText.includes('V1.15')")
screenshot('replay116')
script("document.getElementById('areas').click()")
wait("!document.getElementById('areaNote').hidden")
check("document.querySelector('#areaNote').innerText.includes('人行道')")
screenshot('areas116')
script("document.getElementById('areas').click()")
wait("document.getElementById('areaNote').hidden")
script("document.getElementById('sd').click()")
wait("document.getElementById('sdNote').innerText.includes('外扩 12 m')")
raw=script("return document.getElementById('b').toDataURL().length")
select('buffer','6')
wait("document.getElementById('sdNote').innerText.includes('外扩 6 m')")
check(f"document.getElementById('b').toDataURL().length !== {raw}")
screenshot('sd116')
script("document.getElementById('sd').click()")
select('task','height')
time.sleep(.5)
check("document.querySelector('#legend').innerText.includes('80 cm')")
select('task','road')
script("document.getElementById('play').click()")
time.sleep(1)
check("document.getElementById('time').value!=='86'")
script("document.getElementById('play').click()")
select('stage','ref')
wait("document.querySelector('#right').innerText.includes('V1.15')")
select('suite','quick')
wait("document.getElementById('frame').textContent.includes('dev-26')")
check("document.querySelector('#a').width>300")
screenshot('road116')
command('SetWindowRect',width=410,height=960,x=0,y=0)
time.sleep(.4)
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
    check("document.querySelector('#right').innerText.includes('V1.16')")
    screenshot('custom116')
check("!document.getElementById('warn').textContent")
print('PASS V1.16',sys.argv[1:])
proc.terminate()
