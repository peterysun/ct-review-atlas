"""Turn one CT + TotalSegmentator label map into a patient package for Living body atlas.
Everything stays in patient LPS millimetres (+x = patient's left, +y = back, +z = head), one shared origin.
Outputs patient.json: manifest, per-structure meshes (gzip+base64), a compressed CT and label grid for the slice views,
landmarks, and a similarity fit between the reference atlas body and this patient."""
import numpy as np,nibabel as nib,json,gzip,base64,sys,re,hashlib,os
from nibabel.orientations import io_orientation,axcodes2ornt,ornt_transform,apply_orientation,inv_ornt_aff
from skimage.measure import marching_cubes
from scipy import ndimage as nd
import fast_simplification as fs,trimesh
from totalsegmentator.map_to_binary import class_map
import totalsegmentator
CT,SEG,OUT=sys.argv[1:4];SRC=json.loads(sys.argv[4]);CADS_DIR=sys.argv[5] if len(sys.argv)>5 else None   # folder of cads_551.nii.gz ... on the CT grid (GPU runs)
NAMES=class_map['total'];NAMES_INV={v:k for k,v in NAMES.items()}
b64=lambda a:base64.b64encode(gzip.compress(np.ascontiguousarray(a).tobytes(),9)).decode()

# ---------- 1. reorient both images to LPS voxel order, so voxel axes run left, back, up ----------
def lps(img):
    ax=nib.aff2axcodes(img.affine);t=ornt_transform(io_orientation(img.affine),axcodes2ornt(('L','P','S')))
    a=apply_orientation(np.asarray(img.dataobj),t);aff=img.affine@inv_ornt_aff(t,img.shape)
    # nibabel affines are RAS: flip x and y rows to get LPS world coordinates
    aff=np.diag([-1,-1,1,1])@aff;return a,aff,ax
ci,si=nib.load(CT),nib.load(SEG)
assert ci.shape==si.shape and np.allclose(ci.affine,si.affine,atol=1e-3),'labels and CT are on different grids'
C,A,ax0=lps(ci);L,_,_=lps(si);L=L.astype('u1')
R=A[:3,:3];sp=np.linalg.norm(R,axis=0);obl=np.degrees(np.arccos(np.clip(np.abs(np.diag(R/sp)),0,1))).max()
assert obl<1.0,f'scan is oblique by {obl:.1f} degrees; resampling for oblique scans is not built yet'
O=A[:3,3];vox2lps=lambda ijk:O+np.asarray(ijk)*sp     # axis-aligned now, so world = origin + index*spacing
print('grid',C.shape,'spacing',sp.round(3),'original axes',ax0)

# ---------- 2. per-structure statistics and meshes ----------
vv=float(np.prod(sp))/1000;S=[];MESH={}
ob=nd.find_objects(L)
for k,n in NAMES.items():
    if k>len(ob) or ob[k-1] is None: continue
    s=ob[k-1];m=L[s]==k;cnt=int(m.sum())
    if cnt<30: continue
    idx=np.argwhere(m)+[q.start for q in s];cen=vox2lps(idx.mean(0));lo=vox2lps(idx.min(0)-.5);hi=vox2lps(idx.max(0)+.5)
    core=nd.binary_erosion(m,iterations=1);hu=C[s][core if core.sum()>20 else m]
    # edge slices: a structure touching the first/last slice is cut off by the scan, so its volume is a minimum
    cut=bool(s[2].start==0 or s[2].stop==L.shape[2])
    # mesh: pad, smooth the mask a little, marching cubes at 0.5, decimate by size
    pm=np.pad(m,4).astype('f4');pm=nd.gaussian_filter(pm,np.maximum(.6,1.4/sp))   # ~1.4 mm smoothing in every direction removes the 3 mm model's steps
    thin=bool(re.match(r'rib_|costal|clavicula|sternum',n))
    v,f,_,_=marching_cubes(pm,0.3 if thin else 0.5,spacing=tuple(sp))   # thin bones: lower level so smoothing does not break them
    v=v+O+(np.array([q.start for q in s])-4)*sp
    tgt=int(np.clip(cnt*vv*22,900,12000))
    if len(f)>tgt: v,f=fs.simplify(v.astype('f4'),f.astype('i4'),target_reduction=1-tgt/len(f))
    tm=trimesh.Trimesh(v,f,process=False);trimesh.smoothing.filter_taubin(tm,lamb=.5,nu=-.53,iterations=12);v,f=np.asarray(tm.vertices),np.asarray(tm.faces)   # Taubin keeps volume
    MESH[n]=(v.astype('f4'),f.astype('u4'))
    S.append(dict(label=n,id=k,volume_ml=round(cnt*vv,1),mean_hu=round(float(np.mean(hu)),1),sd_hu=round(float(np.std(hu)),1),
      centroid=cen.round(1).tolist(),bbox=[lo.round(1).tolist(),hi.round(1).tolist()],cut_by_scan_edge=cut,tris=len(f)))
# patient's own body surface from the CT (air/skin boundary), coarse
B=nd.binary_fill_holes(nd.binary_opening(C>-400,iterations=2).astype(bool),structure=np.ones((3,3,1)));lab,nb=nd.label(B);c=np.bincount(lab.ravel());c[0]=0;B=lab==c.argmax()
Bs=nd.gaussian_filter(B[::2,::2,:].astype('f4'),1.0);v,f,_,_=marching_cubes(np.pad(Bs,1),0.5,spacing=tuple(sp*[2,2,1]));v=v+O-sp*[2,2,1]
v,f=fs.simplify(v.astype('f4'),f.astype('i4'),target_reduction=1-30000/len(f));MESH['body_surface']=(v.astype('f4'),f.astype('u4'))
print(len(S),'structures meshed; triangles',sum(len(x[1]) for x in MESH.values()))

# ---------- 2b. second opinion: CADS, if its outputs exist ----------
import compare as CMP,ast
AG={};GAPS={};GDIS=None
raw_cads={};RUN_NOTE='';EXCL={}
if CADS_DIR:
    for t_ in CMP.CADS_MAP:
        f_=f'{CADS_DIR}/cads_{t_}.nii.gz'
        if os.path.exists(f_):
            im_=nib.load(f_);assert im_.shape==ci.shape and np.allclose(im_.affine,ci.affine,atol=1e-3),f'{f_} is not on the CT grid'
            raw_cads[t_]=np.asarray(im_.dataobj).astype('u1')
    RUN_NOTE=SRC.get('cads_run','full published settings on GPU')
elif os.environ.get('CADS_STITCHED') == '1' and os.path.exists('/home/claude/cads_crop.txt'):   # dev-only: CPU pieces from this workspace
    crop=ast.literal_eval(open('/home/claude/cads_crop.txt').read());raw_cads=CMP.stitch('/home/claude/cads_out',crop,ci.shape)
    RUN_NOTE='CPU, 128 mm tiles, 0.75 tile step, three overlapping z-pieces stitched (smaller context than the published setting)'
    # numbering vertebrae needs the whole spine in view; the z-pieces cut it, and CADS shifted levels around T5-T6, so leave them out
    EXCL={'vertebrae':'Left out of this run: the scan had to be processed in pieces on CPU, which hides the whole spine that CADS needs to number vertebrae (it shifted levels by one around T5 and T6).'}
    raw_cads.pop(552,None)
if True:
    if raw_cads:
        tr=ornt_transform(io_orientation(ci.affine),axcodes2ornt(('L','P','S')));cads={k:apply_orientation(v,tr) for k,v in raw_cads.items()}
        AG,GAPS=CMP.compare(L,NAMES_INV,cads,sp,S,MESH,O)
        # --- check 1: did a whole CADS task fail on this scan? If its structures disagree almost everywhere while the other
        # tasks agree closely (same grid, so not a registration error), the comparison says nothing about this patient.
        med={t_:np.median([AG[l]['dice'] for l in CMP.CADS_MAP[t_].values() if AG.get(l,{}).get('cads_found')] or [np.nan]) for t_ in cads}
        good=[m_ for m_ in med.values() if m_==m_ and m_>=.9]
        for t_,m_ in med.items():
            n_=sum(AG.get(l,{}).get('cads_found',False) for l in set(CMP.CADS_MAP[t_].values()))
            if good and n_>=4 and m_<.6:
                print(f'CADS task {t_} failed on this scan (median overlap {m_:.2f} while other tasks reach {max(good):.2f}); its structures are left out')
                for l in set(CMP.CADS_MAP[t_].values()):
                    AG.pop(l,None);GAPS.pop(l,None)
                    EXCL[l]=f'Left out: the second model\u2019s { {551:"organ",552:"vertebra",553:"heart, bowel and airway",554:"bone and muscle",555:"rib"}[t_]} outlines failed on this scan (median overlap {m_*100:.0f}%, against {max(good)*100:.0f}% for its other outlines on the same grid), so a disagreement here says nothing about this patient. Worth rerunning that part.'
                cads.pop(t_)
        # --- check 2: numbering. Vertebrae and ribs can be outlined identically but given different level numbers.
        # If the TotalSegmentator bone matches a *different* CADS label of the same task, report that rather than "poor".
        for t_ in (552,555):
            if t_ not in cads: continue
            for ci_,l in CMP.CADS_MAP[t_].items():
                a_=AG.get(l)
                if not a_ or not a_.get('cads_found') or a_['grade']!='poor' or l not in NAMES_INV: continue
                A_=L==NAMES_INV[l];hit=cads[t_][A_];hit=hit[hit>0]
                if not hit.size: continue
                cj=int(np.bincount(hit).argmax());B_=cads[t_]==cj;d_=2*(A_&B_).sum()/(A_.sum()+B_.sum())
                if cj!=ci_ and d_>=.7:
                    other=CMP.CADS_MAP[t_][cj];nice=lambda q:q.replace('vertebrae_','').replace('rib_left_','left rib ').replace('rib_right_','right rib ')
                    a_.update(grade='numbering',renumbered=other,renumbered_dice=round(float(d_),3),
                      note=f'Same bone, different number: CADS calls this {nice(other)}, and its {nice(other)} outline overlaps this one {d_*100:.0f}%. The disagreement is about which level it is, not its shape; counting from a known landmark on the scan would settle it.')
        # voxels where exactly one model marks a compared structure: the disagreement layer for the slice views
        GDIS=np.zeros(L.shape,bool)
        for lab in AG:
            if not AG[lab].get('cads_found'):continue
            mA=L==NAMES_INV[lab];mB=np.zeros_like(mA)
            for t_,ci_ in [(t_,c_) for t_,m_ in CMP.CADS_MAP.items() if t_ in cads for c_,l_ in m_.items() if l_==lab]:mB|=cads[t_]==ci_
            GDIS|=mA^mB
        print('compared',len(AG),'structures with CADS tasks',sorted(cads))
for x in S:
    if x['label'] in AG: x['agreement']=AG[x['label']]
# ---------- 2c. opportunistic screening, each measure computed inside both models' outlines ----------
import screen as SCRN
def _cm(n):
    m=None
    for t_,mp_ in CMP.CADS_MAP.items():
        if t_ in (cads if raw_cads else {}):
            for c_,l_ in mp_.items():
                if l_==n: m=(cads[t_]==c_) if m is None else m|(cads[t_]==c_)
    return m if m is not None and m.any() else None
PH=SRC.get('phase')     # from totalseg_get_phase when the pipeline ran it: {phase, pi_time, probability}
if PH: PH=dict(PH,source='totalsegmentator')
SCR=SCRN.run(C.astype('f4'),L,NAMES_INV,_cm,sp,phase=PH,ag=AG)
for m_ in SCR['measures']:
    for k_ in ('ts','cads'):
        if m_[k_] and 'z' in m_[k_]: m_[k_]['z_mm']=round(float(O[2]+m_[k_]['z']*sp[2]),1)
print('screening:',[(m_['id'],m_['ts'] and m_['ts']['value'],m_['verdict_ts'],m_.get('stability')) for m_ in SCR['measures']])
# ---------- 3. landmarks (centroids of whole bones that both bodies contain) ----------
LM={x['label']:x['centroid'] for x in S if (x['label'].startswith('vertebrae_') or x['label'] in('sacrum','hip_left','hip_right')) and not x['cut_by_scan_edge']}

# ---------- 4. viewer grid: crop to body, 2x in-plane downsample, HU packed into 8 bits ----------
# packing: -1000..-200 HU in 20 HU steps (0-40), -200..300 HU in 2.5 HU steps (40-240), 300..2000 HU coarse (240-255)
zz=np.where(B.any((0,1)))[0];yy=np.where(B.any((0,2)))[0];xx=np.where(B.any((1,2)))[0]
cr=(slice(max(0,xx[0]-4),xx[-1]+5,2),slice(max(0,yy[0]-4),yy[-1]+5,2),slice(zz[0],zz[-1]+1))
h=np.clip(C[cr].astype('f4'),-1000,2000);q=np.where(h<-200,(h+1000)/20,np.where(h<300,40+(h+200)/2.5,240+(h-300)/1700*15))
Q=np.round(q).astype('u1');Lg=L[cr]
g0=vox2lps([cr[0].start,cr[1].start,cr[2].start]);gsp=sp*[2,2,1]
grid=dict(dims=list(Q.shape),origin_lps=g0.round(3).tolist(),spacing=gsp.round(4).tolist(),order='x fastest (L), then y (P), then z (S)',
  hu_packing=[[-1000,0],[-200,40],[300,240],[2000,255]],ct=b64(Q.transpose(2,1,0)),labels=b64(Lg.transpose(2,1,0)))
if GDIS is not None:grid['disagree']=b64(GDIS[cr].astype('u1').transpose(2,1,0))

# ---------- 5. reference fit: similarity transform atlas -> patient from matching landmarks ----------
D=json.load(open('/home/claude/body/app/body.json'));raw=np.frombuffer(gzip.decompress(open('/home/claude/body/app/body.bin','rb').read()),'u1');nv=D['nv'];o=0
def un(n,nb):
    global o; z=sum(raw[o+k*n:o+(k+1)*n].astype('i8')<<(8*k) for k in range(nb)); o+=n*nb; return np.cumsum(np.where(z&1,-((z+1)>>1),z>>1))
P=np.stack([un(nv,3) for _ in range(3)],1)*D['sc']/65535+D['lo']
ORD=['first','second','third','fourth','fifth','sixth','seventh','eighth','ninth','tenth','eleventh','twelfth']
def atlas_name(l):
    m=re.match(r'vertebrae_([CTL])(\d+)',l)
    if m: return f"{ORD[int(m[2])-1].capitalize()} {dict(C='cervical',T='thoracic',L='lumbar')[m[1]]} vertebra"
    return {'sacrum':'Sacrum','hip_left':'Left hip bone','hip_right':'Right hip bone'}.get(l)
byn={p['n']:p for p in D['parts']};pa,pb,used=[],[],[]
for l,c in LM.items():
    an=atlas_name(l)
    if an in byn: p=byn[an];pa.append(P[p['v'][0]:p['v'][0]+p['v'][1]].mean(0));pb.append(c);used.append(l)
pa,pb=np.array(pa),np.array(pb)
def umeyama(a,b):
    ma,mb=a.mean(0),b.mean(0);A_,B_=a-ma,b-mb;U,Sg,Vt=np.linalg.svd(B_.T@A_/len(a));d=np.sign(np.linalg.det(U@Vt));Dg=np.diag([1,1,d])
    Rm=U@Dg@Vt;s=np.trace(np.diag(Sg)@Dg)/A_.var(0).sum();return s,Rm,mb-s*Rm@ma
s,Rm,t=umeyama(pa,pb);res=np.linalg.norm((s*(Rm@pa.T)).T+t-pb,axis=1)
print(f'fit from {len(used)} landmarks: scale {s:.3f}, rotation {np.degrees(np.arccos((np.trace(Rm)-1)/2)):.1f} deg, residual mean {res.mean():.1f} mm, max {res.max():.1f} mm ({used[res.argmax()]})')

# ---------- 5b. patient parts in the atlas lighting grid (3 mm cells), so they cast and receive soft shadows ----------
LKg=json.load(open('/home/claude/body/app/look.json'));h3=LKg['h'];GX,GY,GZ=LKg['g'];NPT=len(D['parts']);order=[x['label'] for x in S]
pid=np.zeros(256,'i4');
for j,l in enumerate(order): pid[NAMES_INV[l]]=NPT+j+1        # stored as part index + 1, like the atlas grid
ac=lambda n,k:D['lo'][k]+(np.arange(n)-2+.5)*h3
X3,Y3,Z3=np.meshgrid(ac(GX,0),ac(GY,1),ac(GZ,2),indexing='ij');A3=np.stack([X3,Y3,Z3],-1).reshape(-1,3);del X3,Y3,Z3
Pp=(s*(Rm@A3.T)).T+t                                             # atlas cell centre -> patient LPS
ijk=np.round((Pp-O)/sp).astype('i4');ok=np.all((ijk>=0)&(ijk<np.array(L.shape)),1)
val=np.zeros(len(A3),'i4');val[ok]=pid[L[ijk[ok,0],ijk[ok,1],ijk[ok,2]]]
gi,gj,gk=np.unravel_index(np.arange(len(A3)),(GX,GY,GZ));flat=gi+GX*(gj+GY*gk);w=val>0
cells=np.sort(flat[w]);ordr=np.argsort(flat[w]);ids=val[w][ordr]
occ=dict(n=int(w.sum()),cells=b64(np.diff(cells,prepend=0).astype('<u4')),ids=b64(ids.astype('<u2')))
print('patient cells in lighting grid',occ['n'])
# ---------- 6. write ----------
man=dict(format='living-body-atlas patient package v1',coordinate_system='LPS',units='mm',origin='scanner origin of the source CT (shared by every mesh, landmark and grid)',
  source=SRC,segmentation=dict(model='TotalSegmentator',version=SRC.get('ts_version',__import__('importlib.metadata').metadata.version('TotalSegmentator')),task='total',mode=SRC.get('ts_mode','fast (3 mm model)'),licence='Apache-2.0 (total task)'),
  scan=dict(shape=list(C.shape),spacing_mm=sp.round(4).tolist(),original_axes=''.join(ax0),z_range_mm=[float(O[2]),float(O[2]+sp[2]*(C.shape[2]-1))]),
  structures=S,not_found=[n for n in NAMES.values() if n not in {x['label'] for x in S}],landmarks=LM,
  findings=[],findings_note='Not assessed. No lesion or diagnosis model was run on this case; an empty list does not mean healthy.',
  reference_fit=dict(method='similarity (scale, rotation, translation) from landmark centroids',landmarks=used,scale=round(float(s),4),rotation=Rm.round(6).tolist(),translation_mm=t.round(2).tolist(),
     residual_mm=dict(mean=round(float(res.mean()),1),max=round(float(res.max()),1),per_landmark=dict(zip(used,res.round(1).tolist())))),
  grid=grid,occ=occ,mesh_order=order+['body_surface'],screening=SCR)
G_=man.pop('grid');json.dump(G_,open(OUT.replace('.json','_grid.json'),'w'),separators=(',',':'));man['grid_file']=OUT.split('/')[-1].replace('.json','_grid.json')
man['meshes']={n:dict(v=b64(v),f=b64(f),nv=len(v),nf=len(f),**({'gap':b64(np.clip(np.round(GAPS[n]*4),0,255).astype('u1'))} if n in GAPS else {})) for n,(v,f) in MESH.items()}
if AG:man['second_opinion']=dict(model='CADS',variant='open (CC BY-SA 4.0)',source='github.com/murong-xu/CADS',run=RUN_NOTE,tasks=sorted(int(k) for k in raw_cads),excluded=EXCL,grades='Close: overlap at least 90% and 95% of the outline within 4 mm. Fair: overlap at least 80% and within 8 mm. Otherwise poor. For structures under 20 ml the overlap bars drop to 70% and 60%, because overlap punishes small shapes. Thresholds chosen for this tool, not a clinical standard.',gap_units='per-vertex gap in quarter millimetres, capped at 63.75 mm')
json.dump(man,open(OUT,'w'),separators=(',',':'))
import os;# self-check: every mesh's vertex mean must sit near its label centroid (catches any offset or axis error)
for x in S:
    vm=MESH[x['label']][0].mean(0);d=np.linalg.norm(vm-np.array(x['centroid']))
    assert d<max(15,0.35*np.linalg.norm(np.subtract(*x['bbox']))),(x['label'],d)
print('mesh positions match label centroids')
IDX=os.path.join(os.path.dirname(OUT),'cases.json');cases=json.load(open(IDX)) if os.path.exists(IDX) else []
cid=os.path.basename(OUT).replace('.json','');ag=[x['agreement'] for x in S if x.get('agreement',{}).get('cads_found')]
entry=dict(id=cid,file=os.path.basename(OUT),patient_id=SRC.get('patient_id'),series=SRC.get('series'),dataset=SRC.get('dataset'),licence=SRC.get('licence'),structures=len(S),
  z_mm=round(float(sp[2]*C.shape[2])),compared=len(ag),close=sum(a['grade']=='close' for a in ag),fair=sum(a['grade']=='fair' for a in ag),poor=sum(a['grade']=='poor' for a in ag),numbering=sum(a['grade']=='numbering' for a in ag),excluded=len(EXCL))
cases=[c for c in cases if c['id']!=cid]+[entry];json.dump(cases,open(IDX,'w'),indent=1)
print('package MB',round(os.path.getsize(OUT)/1e6,1),'grid',Q.shape)
