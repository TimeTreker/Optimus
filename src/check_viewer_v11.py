"""QA inside a disposable CPU-only container with no outside network."""
import os,time,subprocess,json,socket,threading,base64,sys
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from pathlib import Path
class Site(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kw):super().__init__(*args,directory='/work/viewer',**kw)
    def log_message(self,*args):pass
server=ThreadingHTTPServer(('127.0.0.1',8080),Site)
threading.Thread(target=server.serve_forever,daemon=True).start()
url='http://127.0.0.1:8080/'
os.mkdir('/tmp/prof')
Path('/tmp/prof/user.js').write_text('user_pref("marionette.port", 2828);\nuser_pref("browser.shell.checkDefaultBrowser", false);\nuser_pref("browser.startup.page", 0);\n')
proc=subprocess.Popen(['/ff/firefox','--headless','--marionette','--no-remote','-profile','/tmp/prof','about:blank'],
    env=dict(os.environ,LD_LIBRARY_PATH='/ff:/gnome:/core',MOZ_HEADLESS_WIDTH='1440',MOZ_HEADLESS_HEIGHT='1050'),
    stdout=open('/work/ff.log','w'),stderr=subprocess.STDOUT)
for _ in range(150):
    if proc.poll() is not None:raise RuntimeError(Path('/work/ff.log').read_text()[-600:])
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
command('Navigate',url=url+'training.html')
wait("document.querySelector('#intro strong')")
print(script('return document.body.innerText.slice(0,350)'))
screenshot('curve')
if 'live' in sys.argv:
    proc.terminate()
    sys.exit()
wait("document.querySelectorAll('#log tr').length===19")
review=json.load(open('/work/review.json'))
items=[e for e in review['events'] if e['phase']>0 and e['right']==review.get('primary','brief')]
for sign,name in [(1,'improve'),(-1,'regress')]:
    e=max(items,key=lambda e:sign*(e['delta'][2]*6+e['delta'][1]+e['delta'][0]*2))
    page='?start={mode}&clip={clip}&at={at}&tight=1#replay'.format(**e)
    print(name,page,e)
    command('Navigate',url=url+page)
    wait("document.getElementById('frame').innerText.includes('"+str(e['frame'])+" ')")
    print(script('return document.getElementById("note").innerText'))
    script("document.getElementById('replay').scrollIntoView()")
    screenshot(name)
    script("document.getElementById('prev').click()")
    wait("document.getElementById('where').textContent==='"+str(e['at'])+" / 100'")
script("document.getElementById('auto').click()")
wait("document.getElementById('phase').textContent==='自动遮挡'")
script("document.getElementById('one').click()")
wait("document.getElementById('phase').textContent.includes('遮挡 1.0')")
if 'main' not in sys.argv:
    review=json.load(open('/work/held-review.json'))
    for sign,name in [(1,'held-gain'),(-1,'held-loss')]:
        e=max(review['events'],key=lambda e:sign*(e['diff'][1]+e['diff'][2]*2))
        page='holdout.html?clip={clip}&at={at}#replay'.format(**e)
        print(name,page,e)
        command('Navigate',url=url+page)
        wait("document.getElementById('frame').innerText.includes('"+str(e['frame'])+"')")
        print(script('return document.getElementById("note").innerText'))
        script("document.getElementById('replay').scrollIntoView()")
        screenshot(name)
        script("document.getElementById('prev').click()")
        wait("document.getElementById('time').value==='"+str(max(0,e['at']-1))+"'")
proc.terminate()
print('QA PASSED')
