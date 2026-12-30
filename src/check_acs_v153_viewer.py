"""QA inside a disposable CPU-only container with no outside network."""
import os,time,subprocess,json,socket,threading,base64,sys
from pathlib import Path
url='http://127.0.0.1:8000/'
os.mkdir('/tmp/prof')
Path('/tmp/prof/user.js').write_text('user_pref("marionette.port", 2828);\nuser_pref("browser.shell.checkDefaultBrowser", false);\nuser_pref("browser.startup.page", 0);\n')
proc=subprocess.Popen(['/ff/firefox','--headless','--marionette','--no-remote','-profile','/tmp/prof','about:blank'],
    env=dict(os.environ,LD_LIBRARY_PATH='/ff:/gnome:/mesa:/core',MOZ_HEADLESS_WIDTH='1440',MOZ_HEADLESS_HEIGHT='1050'),
    stdout=open('/work/staged-firefox.log','w'),stderr=subprocess.STDOUT)
for _ in range(900):
    if proc.poll() is not None:raise RuntimeError(Path('/work/staged-firefox.log').read_text()[-600:])
    try:
        sock=socket.create_connection(('127.0.0.1',2828),1);break
    except OSError:time.sleep(.2)
sock.settimeout(120)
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
    for _ in range(100):
        if script('return document.readyState!==\'loading\' && (document.getElementById("frame") || document.getElementById("replay")) && Boolean('+s+')'):return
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

if 'laser' in sys.argv:
    mode='rolling' if 'rolling' in sys.argv else 'drive'
    version='v12' if 'v12' in sys.argv else 'v153'
    command('Navigate',url=url+'laser/'+version+'/'+mode+'/#07')
    wait("!document.querySelector('#replay').hidden && document.querySelector('#seek').max>0")
    check("document.querySelector('#route').options.length===2")
    check("document.querySelector('.views').style.display==='none'")
    check("document.querySelector('h1').innerText.includes('无相机')")
    for k in ('07','06'):
        select('route',k)
        script("let t=document.querySelector('#seek');t.value=t.max*.6;t.dispatchEvent(new Event('input'));")
        if version=='v153':
            check("document.querySelector('#readout').textContent.includes('/33')")
        screenshot('laser-'+version+'-'+mode+'-'+k)
        start=script("return document.querySelector('#seek').value")
        script("document.querySelector('#play').click()")
        time.sleep(.5)
        script("document.querySelector('#play').click()")
        assert start!=script("return document.querySelector('#seek').value")
    print('PASS laser diagnostic',mode,version)
elif 'drive' in sys.argv:
    mode='rolling' if 'rolling' in sys.argv else 'drive'
    command('Navigate',url=url+('baseline/' if 'baseline' in sys.argv else '')+mode+'/#07')
    wait("document.querySelector('#front').naturalWidth>0 && document.querySelector('#chase').naturalWidth>0")
    check("document.querySelector('#route').value==='07'")
    check("document.querySelector('#route').options.length===2")
    assert ('3 m/s' in script("return document.querySelector('#start').innerText"))==(mode=='rolling')
    for k in ('07','06'):
        select('route',k)
        script("let t=document.querySelector('#seek');t.value=t.max*.6;t.dispatchEvent(new Event('input'));")
        wait("document.querySelector('#front').src.includes('/'+document.querySelector('#route').value+'/') && document.querySelector('#front').naturalWidth>0 && document.querySelector('#chase').naturalWidth>0")
        screenshot(('baseline-' if 'baseline' in sys.argv else '')+mode+'-'+k)
        start=script("return document.querySelector('#seek').value")
        script("document.querySelector('#play').click()")
        time.sleep(.5)
        script("document.querySelector('#play').click()")
        assert start!=script("return document.querySelector('#seek').value")
    print('PASS both native driving replays, play, seek, front/chase and route selection')
else:
    command('Navigate',url=url)
    wait("document.querySelectorAll('#runsbody tr').length===8")
    check("document.querySelectorAll('#runsbody a').length>=4")
    check("document.querySelector('#warm').innerText.includes('6,847')")
    script("document.querySelector('[data-id=road]').click()")
    check("document.querySelector('[data-id=road]').getAttribute('aria-pressed')==='true'")
    screenshot('training')
    wait("document.querySelectorAll('#tokens tr').length===33")
    check("document.querySelector('#cue').innerText.includes('没有转向')")
    script("const t=document.querySelector('#at');t.value=45;t.dispatchEvent(new Event('input')); document.querySelector('#packet').scrollIntoView();")
    check("document.querySelector('#cue').innerText.includes('右转')")
    screenshot('road06')
    script("document.querySelector('[data-number=\"07\"]').click(); const t=document.querySelector('#at');t.value=90;t.dispatchEvent(new Event('input'));")
    check("document.querySelector('#cue').innerText.includes('停车终点')")
    screenshot('road07')
    print('PASS training and baseline links')
sock.close();proc.terminate()
try:proc.wait(timeout=10)
except subprocess.TimeoutExpired:proc.kill();proc.wait()
