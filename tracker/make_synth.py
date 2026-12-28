"""SYNTHETIC test data in codex_rider.py's output format, only to test build_tracker.py. Never shown in the app."""
import json,numpy as np,nibabel as nib,os
rng=np.random.default_rng(0);R='/home/claude/trk/synth';S={}
def scan(key,pat,study,date,nods,shift):
    sp=np.array([0.8,0.8,1.25]);sh=(200,200,160);aff=np.diag([*sp,1.0]);aff[:3,3]=[-80,-80,-100]
    g=np.stack(np.meshgrid(*[np.arange(n)*s for n,s in zip(sh,sp)],indexing='ij'),-1)+aff[:3,3]
    m=np.zeros(sh,np.uint8)
    for c,v in nods:
        r=(3*v/(4*np.pi))**(1/3);m[np.linalg.norm(g-(np.array(c)+shift),axis=-1)<=r]=1
    nib.save(nib.Nifti1Image(m,aff),f'{R}/masks/{key}_nod.nii.gz')
    a3=np.diag([3,3,3,1.0]);a3[:3,3]=[-80,-80,-100];g3=np.stack(np.meshgrid(*[np.arange(n)*3. for n in (54,54,54)],indexing='ij'),-1)+a3[:3,3]
    L=np.zeros((54,54,54),np.uint8)
    for cx,lab in ((-40,10),(40,13)): L[(((g3-[cx,0,0]-shift)/[30,45,60])**2).sum(-1)<=1]=lab
    nib.save(nib.Nifti1Image(L,a3),f'{R}/masks/{key}_total3mm.nii.gz')
    S[key]=dict(patient=pat,study=study,series=key,date=date,description='synthetic',slices=160,shape=list(sh),spacing=sp.tolist(),affine=aff.tolist())
for p in range(14):
    pat=f'SYN-{p:02d}';base=[(rng.uniform(-60,60,3)*[1,1,0.8],float(rng.lognormal(5,1))) for _ in range(rng.integers(2,5))]
    for k in range(2):
        noisy=[(c,v*float(np.exp(rng.normal(0,0.1+0.4/np.sqrt(v/30))))) for c,v in base]
        scan(f'{pat}__rep{k}',pat,'1.3.6.1.4.1.9328.50.1.SYN'+str(p),'2006-01-01',noisy,rng.normal(0,3,3))
    if p<3:   # follow-up: first nodule doubles, the rest stay
        fu=[(c,v*(2.0 if i==0 else 1.0)*float(np.exp(rng.normal(0,0.08)))) for i,(c,v) in enumerate(base)]
        scan(f'{pat}__fu',pat,'1.3.6.1.4.1.14519.SYN'+str(p),'2006-03-01',fu,rng.normal(0,3,3))
json.dump(S,open(f'{R}/series.json','w'))
print(len(S),'synthetic series')
