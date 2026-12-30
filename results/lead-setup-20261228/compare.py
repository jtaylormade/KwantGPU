import os, time, json, numpy as np, cupy as cp
from benchmarks.devices import build_device, smatrix_transmission_matrix
import kwant,kwantgpu as kg
from _kwantgpu import surface as sf, old_surface
fixed=sf._selfenergies
for name in ('rtd','ab_ring','qpc','rashba_spin'):
 print(name,flush=True)
 sys,s=build_device(name,'large')
 scan=kg.Scan(sys,compile=True,check_hermiticity=s['check_hermiticity'])
 sync=cp.cuda.Device().synchronize
 routes={'original':old_surface._selfenergies,'fixed':fixed,'host':fixed}
 samples={k:[] for k in routes}
 ref=np.stack([smatrix_transmission_matrix(kwant.smatrix(sys,e,params=p)) for e,p in zip(s['energies'],s['params'])])
 print(os.getenv('SLURM_JOB_ID'),cp.cuda.runtime.getDeviceProperties(0)['name'])
 err=diff=0.
 for i in range(24):
  for k in list(routes)[::1 if i%2==0 else -1]:
   os.environ["KWANTGPU_UNIFORM_LEADS"]="cpu" if k=="host" else "gpu"
   sf._selfenergies=routes[k]
   scan.clear_leads()
   sync();t=time.perf_counter()
   val=scan.transmissions(s['energies'],params=s['params'])
   sync();dt=(time.perf_counter()-t)*1000
   if i>=4:samples[k].append(dt)
   if not i and k=='original':base=val.copy()
   assert np.isfinite(val).all() and val.shape==ref.shape
   err=max(err,float(np.max(abs(val-ref))))
   diff=max(diff,float(np.max(abs(val-base))))
 print(json.dumps(dict(ms={k:np.median(v) for k,v in samples.items()},stock=err,change=diff,samples=samples)))
 assert err<1e-8
