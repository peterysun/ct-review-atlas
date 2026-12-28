"""Recompute only the screening block of finished packages (after a fix to screen.py), without rebuilding meshes."""
import sys,os,json,numpy as np,nibabel as nib
sys.path.insert(0,'/home/claude/pt');import screen,compare as CMP
from nibabel.orientations import io_orientation,axcodes2ornt,ornt_transform,apply_orientation
from totalsegmentator.map_to_binary import class_map
NI={v:k for k,v in class_map['total'].items()}
src,app=sys.argv[1],sys.argv[2]
for d in sorted(os.listdir(src)):
    if not d.startswith('case_'):continue
    P=f'{app}/patient_{d[5:]}.json';man=json.load(open(P));cd=f'{src}/{d}'
    ci=nib.load(f'{cd}/ct.nii.gz');tr=ornt_transform(io_orientation(ci.affine),axcodes2ornt(('L','P','S')));o=lambda a:apply_orientation(a,tr)
    C=o(np.asarray(ci.dataobj)).astype('f4');L=o(np.asarray(nib.load(f'{cd}/ts_total.nii.gz').dataobj)).astype('u1')
    zo=ci.header.get_zooms()[:3];sp=np.array([zo[int(np.where(tr[:,0]==k)[0][0])] for k in range(3)],float)
    excl=set(man.get('second_opinion',{}).get('excluded',{}))
    cads={t:o(np.asarray(nib.load(f'{cd}/cads_{t}.nii.gz').dataobj)).astype('u1') for t in CMP.CADS_MAP if os.path.exists(f'{cd}/cads_{t}.nii.gz')}
    def cm(n):
        if n in excl:return None          # a task that failed on this scan gives no second outline
        m=None
        for t,mp in CMP.CADS_MAP.items():
            if t in cads:
                for c,l in mp.items():
                    if l==n:m=(cads[t]==c) if m is None else m|(cads[t]==c)
        return m if m is not None and m.any() else None
    ag={x['label']:x['agreement'] for x in man['structures'] if x.get('agreement')}
    ph=man['source'].get('phase');ph=dict(ph,source='totalsegmentator') if ph else None
    R=screen.run(C,L,NI,cm,sp,phase=ph,ag=ag);z0=man['scan']['z_range_mm'][0]
    for m in R['measures']:
        for k in('ts','cads'):
            if m[k] and 'z' in m[k]:m[k]['z_mm']=round(float(z0+m[k]['z']*sp[2]),1)
    man['screening']=R;json.dump(man,open(P,'w'),separators=(',',':'))
    print(d,[(m['id'],m['ts'] and m['ts']['value'],m['cads'] and m['cads']['value'],m['verdict_ts'],m.get('stability')) for m in R['measures']],flush=True)
