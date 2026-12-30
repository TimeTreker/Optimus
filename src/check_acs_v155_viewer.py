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

if 'drive' in sys.argv:
    mode='rolling' if 'rolling' in sys.argv else 'drive'
    if 'mean' in sys.argv:
        url+='mean/'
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
    command('Navigate',url=url+'?v=v154&case=rolling06&t=41.5')
    wait("document.querySelectorAll('#runsbody tr').length===12 && document.querySelector('#front').naturalWidth>0")
    check("document.querySelectorAll('#runsbody a').length>=8")
    wait("document.querySelector('#evidence').innerText.includes('43.2')")
    screenshot('diagnosis')
    script("document.querySelector('#play').click()")
    time.sleep(.7)
    script("document.querySelector('#play').click()")
    check("+document.querySelector('#seek').value>415")
    select('version','v153')
    select('case','drive06')
    check("document.querySelector('#evidence').innerText.includes('140')")
    select('version','v154')
    wait("document.querySelector('#front').src.includes('v154/drive/06')&&document.querySelector('#front').naturalWidth>0")
    if 'final' in sys.argv:
        wait("!document.querySelector('#compare').hidden && document.querySelectorAll('#curvebody tr').length===4")
        select('version','v155')
        wait("document.querySelector('#front').src.includes('/drive/06')&&document.querySelector('#front').naturalWidth>0")
        check("document.querySelectorAll('#runsbody a').length===12")
        check("document.querySelectorAll('#metrics tr').length===3")
        script("document.querySelector('[data-id=recover]').click()")
        check("document.querySelectorAll('#metrics tr').length===3")
        script("document.querySelector('#results').scrollIntoView()")
        screenshot('cases')
        command('Navigate',url=url+'?v=v154&case=rolling06&t=41.5#frame')
        wait("document.querySelector('#version').value==='v154' && document.getElementById('front').naturalWidth>0 && document.querySelector('#stamp').innerText.includes('41.5')")
        check("document.querySelector('#evidence').innerText.includes('43.2')")
        screenshot('turn06')
    script("document.querySelector('#training').scrollIntoView()")
    screenshot('training')
    if 'held' in sys.argv or 'final' in sys.argv:
        wait("document.getElementById('hpic').naturalWidth>0 && document.querySelectorAll('#hsteps tr').length===3")
        script("document.querySelector('#held').scrollIntoView()")
        check("document.querySelectorAll('#hplot polyline').length===4")
        screenshot('held')
        script("document.querySelector('#hcase').selectedIndex=1;document.querySelector('#hcase').dispatchEvent(new Event('change'))")
        wait("document.querySelector('#hpic').src.includes('/0.jpg')")
        script("document.querySelector('#hlate').click()")
        wait("document.querySelector('#hpic').src.includes('/60.jpg')")
        script("document.querySelector('#hplay').click()")
        wait("+document.querySelector('#hseek').value>62")
        script("document.querySelector('#hplay').click()")
    if 'extra' in sys.argv:
        wait("document.querySelectorAll('#extras a').length===8 && document.querySelector('#meanoffline').textContent.length>0")
        script("document.querySelector('#extra').scrollIntoView()")
        screenshot('extras')
        for model in ('v154','v155'):
            command('Navigate',url=url+'repeat/'+model+'/#07')
            wait(f"location.pathname==='/repeat/{model}/' && document.querySelector('#route')?.value==='07' && document.querySelector('#front')?.naturalWidth>0 && document.querySelector('#chase')?.naturalWidth>0")
            check("document.querySelector('#route').value==='07'")
    print('PASS driving outcomes, paired diagnostics, frame controls and training')
sock.close();proc.terminate()
try:proc.wait(timeout=10)
except subprocess.TimeoutExpired:proc.kill();proc.wait()
