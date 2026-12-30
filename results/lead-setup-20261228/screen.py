import numpy as np, cupy as cp, time, os, traceback, json
import kwantgpu as kg
from benchmarks.devices import build_device
import importlib
sf=importlib.import_module('_kwantgpu.surface')
orig=sf._uniform_lead
def trial(name):
 sys,s=build_device(name,'large')
 scan=kg.Scan(sys,compile=True,check_hermiticity=s['check_hermiticity'])
 calls=[]
 def alt(h,t,e,xp,**kw):
  calls.append((h.shape,len(set(x.tobytes() for x in h))))
  if mode=='host' and not kw.get('channels'):
   v,b=orig(h,t,e,np,**kw)
   return xp.asarray(v),b
  return orig(h,t,e,xp,**kw)
 sf._uniform_lead=alt
 sync=cp.cuda.Device().synchronize
 times={m:[] for m in ['gpu','host','cached']}
 ref=None; err=0.
 for i in range(10):
  for mode in (['gpu','host','cached'] if i%2==0 else ['host','gpu','cached']):
   if mode!='cached':scan.clear_leads()
   calls.clear();sync();t=time.perf_counter()
   val=scan.transmissions(s['energies'],params=s['params'])
   sync();dt=(time.perf_counter()-t)*1000
   if mode=='gpu':info=list(calls)
   if i>1:times[mode].append(dt)
   if ref is None: ref=val
   assert np.isfinite(val).all()
   err=max(err,float(np.max(abs(val-ref))))
 print(json.dumps(dict(name=name,uniform=info,ms={m:np.median(t) for m,t in times.items()},err=err,samples=times)),flush=True)
print(os.getenv('SLURM_JOB_ID'),cp.cuda.runtime.getDeviceProperties(0)['name'])
for name in 'qpc ab_ring rtd hall6 majorana_1d planar_jj majorana_3d graphene rashba_spin'.split():
 try:trial(name)
 except Exception:traceback.print_exc()
