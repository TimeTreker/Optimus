"""QA inside a disposable CPU-only container with no outside network."""
import os,time,subprocess,json,socket,threading,base64,sys
from pathlib import Path
url='http://127.0.0.1:8000/'
os.mkdir('/tmp/prof')
Path('/tmp/prof/user.js').write_text('user_pref("marionette.port", 2828);\nuser_pref("browser.shell.checkDefaultBrowser", false);\nuser_pref("browser.startup.page", 0);\n')
proc=subprocess.Popen(['/ff/firefox','--headless','--marionette','--no-remote','-profile','/tmp/prof','about:blank'],
    env=dict(os.environ,LD_LIBRARY_PATH='/ff:/gnome:/mesa:/core',MOZ_HEADLESS_WIDTH='1440',MOZ_HEADLESS_HEIGHT='1050'),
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






stage=sys.argv[1] if len(sys.argv)>1 else 't0'
if stage=='architecture':
    command('Navigate',url=url+'trial/architecture.svg')
    check("document.querySelector('svg') && document.querySelectorAll('text').length>25")
    screenshot('architecture')
    proc.terminate()
    raise SystemExit(0)
def inspect():
    print(script("return document.body.innerText.slice(0,450)"))
    check("!document.querySelector('#warn').innerText")
command('Navigate',url=url+'?arrival=late#training')
wait("document.querySelector('#rates32').innerText && document.querySelectorAll('#scores tbody tr').length===4")
wait("!document.querySelector('#toCompute').hidden && document.querySelectorAll('#hist32 tbody tr').length>=2")
check("document.querySelectorAll('header a.on').length===1")
inspect()
if 'speed' in sys.argv:
    wait("document.querySelectorAll('#speedrows tbody tr').length>=2")
    script("document.querySelector('#speed32').open=true")
if stage.endswith('a'):
    check("document.querySelector('#sampleSize').innerText.includes('224 ')")
    check("document.querySelector('#scores').innerText.includes('46.62%')")
    script("document.querySelector('#arrival button[value=all]').click()")
    check("document.querySelector('#sampleSize').innerText.includes('3,860')")
    script("document.querySelector('#arrival button[value=late]').click()")
screenshot('training-'+stage)
command('Navigate',url=url+'?stage='+stage+'#review')
wait("document.querySelector('#frame').innerText&&document.querySelectorAll('#cameras img').length===4")
inspect()
check("document.querySelector('#clockRow').innerText.includes('ms')")
check("document.querySelector('#left').innerText.includes('045')")
check("document.querySelector('#right').innerText.includes('1.33')")
check("document.querySelector('#a').width>300")
script("document.querySelector('#older').click()")
wait("document.querySelector('#arrivalNote').innerText.includes('无同帧')")
screenshot('review-'+stage)
for task in ('dynamic','voxel','slow','elements','t4'):
    select('task',task)
    wait("document.querySelector('#right').innerText.endsWith(document.querySelector('#task').selectedOptions[0].text)")
    check("document.querySelector('#legend').innerText.includes('原始状态')")
    if task=='t4':screenshot('future-'+stage)
select('task','free')
select('lhs','v17')
wait("document.querySelector('#left').innerText.includes('004')")
script("document.querySelector('#play').click()")
time.sleep(1.25)
script("document.querySelector('#play').click()")
inspect()
command('Navigate',url=url+'trial/memory.html')
check("document.querySelector('#details').textContent.includes('遮挡期间')")
check("document.body.innerText.includes('地图差异反馈') && document.body.innerText.includes('SDMap 只读')")
script("document.querySelectorAll('button')[3].click()")
check("document.querySelector('#under').style.display==='none'")
check("document.querySelector('#details').textContent.includes('未知')")
script("document.querySelectorAll('button')[1].click()")
check("document.querySelector('#under').style.display!=='none'")
screenshot('memory-'+stage)
if stage=='t45a':
    command('Navigate',url=url+'trial/results.html')
    for _ in range(60):
        if script("return !!document.querySelector('#future tbody')"):break
        time.sleep(.1)
    check("document.querySelector('#score').innerText.includes('72.16%')")
    check("document.querySelector('#future').innerText.includes('70.66%')")
    screenshot('summary-'+stage)
    script("document.querySelector('button[value=all]').click()")
    check("document.querySelector('#size').innerText.includes('3,860')")
    select('cohort','g4')
    check("document.querySelector('#size').innerText.includes('9,555')")
    select('futureSet','dev')
    check("document.querySelector('#future').innerText.includes('80.23%')")
    shots=script("return Array.from(document.querySelectorAll('#cases a'),a=>a.href)")
    assert len(shots)==4
    for target in shots:
        command('Navigate',url=target)
        print('CASE',target,flush=True)
        wait("location.href==="+json.dumps(target)+" && document.querySelector('#frame').innerText && Array.from(document.querySelectorAll('#cameras img')).filter(i=>i.complete&&i.naturalWidth).length===4")
        print(script("return [location.href,document.querySelector('#frame').innerText,document.querySelector('#route').value]"))
        check("document.querySelector('#frame').innerText===new URLSearchParams(location.search).get('route')+' · '+new URLSearchParams(location.search).get('frame')")
        check("document.querySelector('#left').innerText.includes('045')")
        check("document.querySelector('#right').innerText.includes('1.33')")
        if 'expert-318' in target:screenshot('recovery-'+stage)
print('PASSED',stage)
proc.terminate()
