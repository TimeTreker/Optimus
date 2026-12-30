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

command('Navigate',url=url+'?v=v155&case=drive07&t=0.15#training')
wait("document.querySelectorAll('#metrics tr').length===4")
wait("document.querySelectorAll('#dist tr').length>=4")
print(script("return [location.href,document.querySelector('#state').innerText,document.querySelector('#summary').innerText]"))
screenshot('training')
if 'reference' in sys.argv or 'final' in sys.argv:
    wait("document.getElementById('frame').hidden===false && document.querySelector('#freq').innerText.includes('0.15')")
    script("document.querySelector('#next').click();document.querySelector('#frame').scrollIntoView()")
    wait("document.querySelector('#freq').innerText.includes('0.20')")
    script("document.querySelector('#play').click()")
    time.sleep(.5)
    script("document.querySelector('#play').click()")
    check("+document.querySelector('#seek').value>4")
    select('version','v156')
    select('case','rolling06')
    wait("document.querySelector('#cam').src.includes('v156/rolling/06')&&document.querySelector('#cam').naturalWidth>0")
    screenshot('cycles')
    if 'holdout' in sys.argv or 'final' in sys.argv:
        wait("!document.querySelector('#held').hidden && document.querySelector('#hpic').naturalWidth>0")
        script("document.querySelector('#held').scrollIntoView();document.querySelector('#hwin').click()")
        wait("document.querySelectorAll('#hplot polyline').length===4 && document.querySelector('#hpic').src.endsWith('/'+document.querySelector('#hseek').value+'.jpg')")
        screenshot('improvement')
        script("document.querySelector('#hloss').click()")
        wait("document.querySelector('#hpic').src.endsWith('/'+document.querySelector('#hseek').value+'.jpg')")
        screenshot('regression')
        script("document.querySelector('#hchange').click()")
        wait("document.querySelector('#hchange').innerText.includes('同段起步') && document.querySelector('#hsteps tr:last-child').innerText.includes('保持静止')")
        script("document.querySelector('#hchange').click()")
        wait("document.querySelector('#hsteps tr:last-child').innerText.includes('起步受阻')")
        screenshot('restart')
    if 'final' in sys.argv:
        check("document.querySelectorAll('#cases a').length===24")
        check("document.querySelector('#eval').innerText.includes('9598')")
        check("document.querySelectorAll('#events tbody tr').length===3")
        check("document.querySelectorAll('#horizon tbody tr').length===4")
        select('group','queue')
        check("!document.querySelector('#pairs').hidden && document.querySelectorAll('#paired tbody tr').length===9")
        script("document.querySelector('#validation').scrollIntoView()")
        screenshot('validation')
        select('group','traffic')
        wait("!document.querySelector('#held').hidden && document.querySelector('#hpic').naturalWidth>0")
        check("document.querySelectorAll('#hplot polyline').length===4")
        script("document.querySelector('#held').scrollIntoView()")
        screenshot('held')
        script("document.querySelector('#results').scrollIntoView()")
        screenshot('results')
        for mode in ('drive','rolling'):
            command('Navigate',url=url+'v157/'+mode+'/#07')
            wait(f"location.pathname==='/v157/{mode}/'&&document.querySelector('#route')?.value==='07'&&document.querySelector('#front')?.naturalWidth>0&&document.querySelector('#chase')?.naturalWidth>0")
            check("document.querySelector('#route').options.length===2")
            select('route','06')
            script("let t=document.querySelector('#seek');t.value=t.max*.6;t.dispatchEvent(new Event('input'));")
            wait("document.querySelector('#front').src.includes('/06/') && document.querySelector('#front').naturalWidth>0")
            screenshot(mode)
print('PASS V1.57',sys.argv[1:])
sock.close();proc.terminate()
try:proc.wait(timeout=10)
except subprocess.TimeoutExpired:proc.kill()
