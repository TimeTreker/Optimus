"""CPU-only checks for the native trainer's device handoff and speed reporting."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

from train_acs_native import TOTAL, complete_gpu_epoch, publish_gpu_timing
from monitor_metis_joint import classify

with mock.patch.dict(os.environ, ACS_NATIVE_RUN='/tmp'):
    import monitor_acs_native as monitor


class Handoff(TestCase):
    def test_external_process_blocks_even_at_low_utilization(self):
        card=['32607','600','31000','0']
        self.assertFalse(classify(card,[('100','basalt','512')])['allowed'])
        self.assertTrue(classify(card,[])['allowed'])
        self.assertFalse(classify(card,[('123','worker','500'),('100','basalt','512')],{123})['allowed'])
        self.assertTrue(classify(card,[('123','worker','500')],{123})['allowed'])

    def test_busy_idle_busy_handoff(self):
        # Simulate elapsed time and completed checkpoint requests, no hardware.
        ticks=[0]
        calls=[]
        workers=[]
        def probe(own=None):
            calls.append((ticks[0],own))
            return dict(checked=ticks[0],allowed=2<=len(calls)<=3)
        clock=SimpleNamespace(time=lambda:ticks[0],monotonic=lambda:ticks[0],
                              sleep=lambda n:ticks.__setitem__(0,ticks[0]+n))
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'web').mkdir()
            request=root/'yield-request'
            class Worker:
                returncode=None
                def __init__(self,cmd):
                    workers.append(cmd[-1])
                def poll(self):
                    if ticks[0]>640:
                        raise AssertionError('handoff timed out')
                    if request.exists():
                        self.returncode=75
                    elif len(workers)==3:
                        self.returncode=0
                    return self.returncode
            with mock.patch.multiple(monitor,root=root,request=request,probe=probe,time=clock,stop=False), \
                 mock.patch.object(monitor.signal,'signal'), \
                 mock.patch.object(monitor.subprocess,'Popen',Worker), \
                 mock.patch.object(monitor.subprocess,'check_output',return_value='PID\n123\n'):
                monitor.main()
            self.assertEqual(workers,['cpu','cuda','cpu'])
            self.assertEqual([t for t,_ in calls],[0,300,301,331,332])
            self.assertEqual(calls[3][1],{123})
            self.assertEqual(json.loads((root/'web/device.json').read_text())['device'],'done')


class Timing(TestCase):
    def test_full_uninterrupted_epoch_only(self):
        for device,start,count in [('cpu',0,TOTAL),('cuda',25,TOTAL),('cuda',0,TOTAL-1)]:
            self.assertIsNone(complete_gpu_epoch(device,start,count,1,101,111))
        actual=complete_gpu_epoch('cuda',0,TOTAL,1,101,111)
        self.assertEqual(actual['training_seconds'],100)
        self.assertAlmostEqual(actual['training_fps'],TOTAL/100)
        self.assertEqual((actual['dev_seconds'],actual['cycle_seconds']),(10,110))

    def test_cpu_never_replaces_gpu_speed(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'gpu-timing.json'
            p=dict(epoch=2,steps=50,history=[dict(epoch=1,gpu_timing=None)])
            publish_gpu_timing(p,'cuda',path)
            self.assertFalse(path.exists())
            p['rate']=dict(device='cuda',n=60,seconds=5,fps=12)
            publish_gpu_timing(p,'cuda',path)
            self.assertEqual(json.loads(path.read_text())['full_epochs'],[])
            p['history'].append(dict(epoch=2,gpu_timing=complete_gpu_epoch('cuda',0,TOTAL,1,101,111)))
            publish_gpu_timing(p,'cuda',path)
            p['rate']=dict(device='cpu',n=10,seconds=20,fps=.5)
            publish_gpu_timing(p,'cpu',path)
            r=json.loads(path.read_text())
            self.assertEqual(r['rate']['fps'],12)
            self.assertEqual(r['full_epochs'][0]['epoch'],2)
