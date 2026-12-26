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
            if self.path in ('/log/infer.json','/log/infer-all.json') and 'replay' in sys.argv:
                index=json.loads(Path('/public'+self.path).read_bytes())
                index['addr']='127.0.0.1:8000'
                self.send_response(200)
                self.send_header('Content-Type','application/json')
                self.end_headers()
                self.wfile.write(json.dumps(index).encode())
                return
            if self.path=='/log/expanded-data.json' and 'extended' in sys.argv:
                self.send_response(200)
                self.send_header('Content-Type','application/json')
                self.end_headers()
                self.wfile.write(json.dumps(dict(phase='ready',frames=400756)).encode())
                return
            super().do_GET()
    port=int(Path('/work/viewer-url.txt').read_text().strip().split(':')[1])
    server=ThreadingHTTPServer(('127.0.0.1',port),Site)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    url=f'http://127.0.0.1:{port}/'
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






command('Navigate',url=url+'?cohort=preview#training')
wait("document.querySelector('#cards').innerText.includes('22,360,474')")
check("document.querySelectorAll('#audit tbody tr').length===3")
if 'trend' in sys.argv:
    wait("document.querySelectorAll('#trendRows tbody tr').length>=2")
    check("document.querySelector('#trendSample').textContent.includes('499 / 全部路内占用 869')")
    check("document.querySelector('#trendRows').textContent.includes('22.67%')")
    check("document.querySelectorAll('#trendFull tbody tr').length>=1")
    check("document.querySelectorAll('#trendPlots svg').length===4")
    check("document.querySelectorAll('#trendPlots circle').length===4*(document.querySelectorAll('#trendRows tbody tr').length-1)")
    fixed = script("return document.querySelector('#trendRows tbody tr td:nth-child(7)').textContent")
    select('trendTime','late')
    check("!document.querySelector('#trendSample').textContent.includes('869 格次')")
    assert fixed==script("return document.querySelector('#trendRows tbody tr td:nth-child(7)').textContent")
    select('trendTime','road')
    script("document.querySelector('#driveTrend').scrollIntoView({block:'start'})")
    screenshot('trend131')
    command('SetWindowRect',width=480,height=960,x=0,y=0)
    time.sleep(.4)
    check("document.documentElement.scrollWidth<=window.innerWidth+2")
    command('SetWindowRect',width=1480,height=1050,x=0,y=0)
    script("window.scrollTo(0,0)")
if 'primary' in sys.argv:
    wait("document.querySelectorAll('#driveTable tbody tr').length===8")
    select('driveSource','held')
    check("document.querySelector('#driveSample').textContent.includes('3,860')")
    check("document.querySelector('#driveTable').textContent.includes('44 / 2,240')")
    select('driveClock','late')
    check("document.querySelector('#driveSample').textContent.includes('224')")
    select('driveClock','all')
    select('driveSource','sample4')
    check("document.querySelector('#driveTable').textContent.includes('无样本')")
    select('driveSource','held')
    script("document.querySelector('#driving').scrollIntoView({block:'start'})")
    screenshot('primary131')
    if 'pair' in sys.argv:
        select('driveSource','pair')
        check("document.querySelector('#driveSample').textContent.includes('9,555')")
        check("document.querySelector('#driveClock').hidden")
    script('window.scrollTo(0,0)')
if 'scale' in sys.argv:
    wait("!document.querySelector('#scalePanel').hidden && document.querySelector('#scaleExplain').textContent.includes('9,598')")
    if 'pair' in sys.argv:
        wait("document.querySelectorAll('#scalePathRows tbody tr').length===22")
        check("document.querySelectorAll('#scaleDev tbody tr').length>=4")
        check("document.querySelector('#scaleDev').innerText.includes('9,555')")
    script("document.querySelector('#scalePanel').scrollIntoView({block:'start'})")
    screenshot('scale131')
    script('window.scrollTo(0,0)')
select('term','occ')
wait("document.querySelectorAll('#result tbody tr').length===3")
check("document.querySelector('#range').innerText.includes('120') || document.querySelector('#range').innerText.includes('开发集')")
if 'fixed' in sys.argv:
    wait("document.querySelector('#fixedTrain').innerText.includes('891') && document.querySelector('#fixedDev').innerText.includes('904')")
    check("document.querySelectorAll('#fixedSummary tbody tr').length===2")
    check("document.querySelector('#fixedExport').href.startsWith('blob:')")
    if 'intermediate' in sys.argv:
        wait("document.querySelector('#fixedRows').textContent.includes('第 002 组')")
        check("document.querySelectorAll('#fixedChart svg path[stroke-width]').length===2")
        check("document.querySelector('#fixedSummary').innerText.includes('pp')")
    select('fixedTerm','m.iou')
    check("document.querySelector('#fixedTerm').selectedOptions[0].textContent==='占用 IoU'")
    select('fixedTerm','l.occ')
    check("document.querySelector('#fixedTerm').selectedOptions[0].textContent==='占用损失'")
    script("document.querySelector('#fixed').scrollIntoView({block:'center'})")
    screenshot('panel131')
    script('window.scrollTo(0,0)')
screenshot('fit131')
command('Navigate',url=url+'?stage=preview&route=dev-26&buffer=2&areas=1#review')
wait("document.querySelector('#frame').innerText.includes('dev-26')")
check("document.querySelectorAll('#cameras img').length===4 && Array.from(document.querySelectorAll('#cameras img')).every(x=>x.naturalWidth>0)")
check("document.querySelector('#right').innerText.includes('联合训练')")
check("document.querySelector('#a').width>200 && document.querySelector('#b').width>200")
screenshot('road131')
for layer in ['height','conflict','road','boundary','divider','inside','free','occ']:
    select('task',layer)
    time.sleep(.18)
    check("!document.querySelector('#warn').textContent")
select('lhs','initial')
wait("document.querySelector('#left').textContent==='训练前'")
script("document.getElementById('play').click()")
time.sleep(.8)
script("document.getElementById('play').click()")
check("document.getElementById('time').value>0")
command('SetWindowRect',width=480,height=960,x=0,y=0)
time.sleep(.5)
check("document.documentElement.scrollWidth<=window.innerWidth+2")
command('SetWindowRect',width=1480,height=1050,x=0,y=0)
if 'replay' in sys.argv:
    wait("document.querySelector('#choice').options.length===43")
    script("document.querySelector('#compute').open=true")
    select('split','scale')
    check("document.querySelector('#choice').options.length==="+('1449' if 'extended' in sys.argv else '130'))
    select('split','expert')
    check("document.querySelector('#choice').options.length==="+('349' if 'extended' in sys.argv else '33'))
    if 'extended' in sys.argv:select('choice','expert-326')
    else:select('split','dev')
    select('length','check')
    script("document.querySelector('#run').click()")
    wait("document.querySelector('#hint').innerText.includes('5 / 5') || !document.querySelector('#run').disabled")
    check("document.querySelector('#hint').innerText.includes('5 / 5')")
    check("document.querySelector('#right').innerText.includes('联合训练')")
    if 'extended' in sys.argv:
        wait("document.querySelector('#frame').textContent.includes('expert-326')")
        check("!document.querySelector('#areaNote').hidden")
        check("document.querySelector('#sdNote').innerText.includes('道路')")
    screenshot('custom131')
if 'independent' in sys.argv:
    for k in ('validation', 'blind', 'sample4', 'g4'):
        command('Navigate',url=url+'?stage='+k+'#review')
        wait("document.querySelector('#stage').value==='"+k+"' && !!document.querySelector('#cameras img') && Array.from(document.querySelectorAll('#cameras img')).every(x=>x.naturalWidth>0)")
        check("document.querySelector('#right').innerText.includes('联合训练')")
        check("!document.getElementById('warn').textContent")
    if 'pair' in sys.argv:
        command('Navigate',url=url+'?stage=e5&lhs=initial#review')
        wait("document.querySelector('#left').textContent.includes('4 万帧主干') && Array.from(document.querySelectorAll('#cameras img')).every(x=>x.naturalWidth>0)")
        screenshot('e5131')
check("!document.getElementById('warn').textContent")
if 'compare' in sys.argv:
    command('Navigate',url=url+'?trend=1#training')
    wait("document.querySelectorAll('#trendExamples a').length>=2")
    check("document.querySelectorAll('#trendFull tbody tr').length>=4")
    check("document.querySelectorAll('#trendRows tbody tr').length>=31")
    script("document.querySelector('#driveTrend').scrollIntoView()")
    screenshot('trend34')
    for slot in ('gain','bad','loss'):
        ex=json.loads(Path('/work/web/review/p34/p34.json').read_text())['cases'][slot]
        command('Navigate',url=url+'?stage=p34&task=inside&route='+ex['tag']+'&frame='+str(ex['frame'])+'&metric='+ex['metric']+'#review')
        wait("document.querySelector('#frame').textContent.includes('"+str(ex['frame'])+"') && Array.from(document.querySelectorAll('#cameras img')).every(x=>x.naturalWidth>0)")
        check("document.querySelector('#left').textContent.includes('005') && document.querySelector('#right').textContent.includes('034')")
        check("!document.querySelector('#warn').textContent")
        screenshot('trend34-'+slot)
if 'held45' in sys.argv:
    command('Navigate',url=url+'?held=1&primary=fullheld#training')
    wait("document.querySelectorAll('#heldRows tbody tr').length===3")
    check("document.querySelector('#driveSource').value==='fullheld'")
    check("document.querySelector('#trendRows tbody tr').textContent.includes('045')")
    check("document.querySelector('#trendFull tbody tr').textContent.includes('92.94%')")
    check("document.querySelector('#driveTable').textContent.includes('44 / 2,240')")
    check("document.querySelector('#heldClockN').textContent.includes('3,860')")
    check("document.querySelectorAll('#heldPaths tbody tr').length===12")
    script("document.querySelector('#heldCompare').scrollIntoView()")
    screenshot('held45')
    select('heldClock','late')
    check("document.querySelector('#heldClockN').textContent.includes('224')")
    check("document.querySelector('#heldRows tbody tr:last-child td:nth-child(2)').textContent==='133'")
    check("document.querySelector('#heldRows tbody tr:last-child td:nth-child(5)').textContent==='176'")
    check("document.querySelectorAll('#heldCases a').length>0")
    screenshot('held45-late')
    for split in ('validation','blind','g4'):
        pair=json.loads(Path('/work/web/held-004-045/paired.json').read_text())
        cases=pair[split]['groups']['late']['cases']
        ex=cases.get('bad') or cases.get('loss') or cases.get('save') or next(iter(cases.values()))
        command('Navigate',url=url+'?stage=full'+split+'&task='+ex['focus']+'&route='+ex['tag']+'&frame='+str(ex['frame'])+'&metric='+ex['metric']+'#review')
        wait("document.querySelector('#frame').textContent.includes('"+str(ex['frame'])+"') && Array.from(document.querySelectorAll('#cameras img')).every(x=>x.naturalWidth>0)")
        check("document.querySelector('#left').textContent.includes('004') && document.querySelector('#right').textContent.includes('045')")
        check("document.querySelector('#arrivalNote').textContent.includes('迟到')")
        check("!document.querySelector('#warn').textContent")
        screenshot('held45-'+split)
print('PASS V1.31',sys.argv[1:])
proc.terminate()
