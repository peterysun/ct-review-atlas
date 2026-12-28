"""Does TotalSegmentator-vs-CADS disagreement predict TotalSegmentator's real errors?
Input: folders case_*/ with ct.nii.gz, ts_total.nii.gz, cads_55x.nii.gz and reference labels (ref.nii.gz + ref_labels.json {value: ts_label_name}).
Questions, decided before looking at results:
  Q1 voxel level  - near each structure's boundary, are voxels where the models disagree wrong (TS != reference) more often than voxels where they agree?
                    Reported: P(error | disagree), P(error | agree), their ratio, and recall = share of TS's error voxels that fall in the disagreement region.
  Q2 structure level - across (case, structure), does lower TS-vs-CADS agreement go with lower TS-vs-reference accuracy?
                    Spearman correlation, plus the same after removing what structure size alone explains (size is the obvious confounder).
  Q3 flag         - does the app's 'poor' grade catch structures where TS-vs-reference Dice < 0.80? Sensitivity, specificity, PPV.
Cases are the unit of resampling: 95% intervals by bootstrapping over cases, not voxels."""
import numpy as np,nibabel as nib,json,glob,os,sys
from scipy import ndimage as nd
from scipy.stats import spearmanr
sys.path.insert(0,'/home/claude/pt');import compare as CMP
from totalsegmentator.map_to_binary import class_map
TS={v:k for k,v in class_map['total'].items()}
def cads_mask(cads,lab):
    m=None
    for t,mp in CMP.CADS_MAP.items():
        if t in cads:
            for ci,l in mp.items():
                if l==lab: m=(cads[t]==ci) if m is None else m|(cads[t]==ci)
    return m
def grade(dice,g95,small):
    d0,d1=(.7,.6) if small else (.9,.8)
    return 'close' if dice>=d0 and g95<=4 else 'fair' if dice>=d1 and g95<=8 else 'poor'
def dsc(a,b):
    s=a.sum()+b.sum();return 2*(a&b).sum()/s if s else np.nan
rows=[];vox=[]
for d in sorted(glob.glob(sys.argv[1]+'/case_*')):
    ct=nib.load(f'{d}/ct.nii.gz');sp=np.array(ct.header.get_zooms()[:3]);vv=np.prod(sp)/1000
    T=np.asarray(nib.load(f'{d}/ts_total.nii.gz').dataobj)
    cads={t:np.asarray(nib.load(f'{d}/cads_{t}.nii.gz').dataobj) for t in CMP.CADS_MAP if os.path.exists(f'{d}/cads_{t}.nii.gz')}
    R=np.asarray(nib.load(f'{d}/ref.nii.gz').dataobj);RL=json.load(open(f'{d}/ref_labels.json'))
    for rv,lab in RL.items():
        if lab not in TS: continue
        ref=R==int(rv);ts=T==TS[lab];cm=cads_mask(cads,lab)
        if cm is None or ref.sum()<20: continue
        bb=nd.find_objects((ref|ts|cm).astype('u1'))[0];bb=tuple(slice(max(0,q.start-8),q.stop+8) for q in bb)
        r,a,b=ref[bb],ts[bb],cm[bb]
        surf=lambda m:m&~nd.binary_erosion(m)
        da=nd.distance_transform_edt(~surf(b),sampling=sp);db=nd.distance_transform_edt(~surf(a),sampling=sp)
        g=np.concatenate([da[surf(a)],db[surf(b)]]);g95=float(np.percentile(g,95)) if len(g) else np.nan
        agree=dsc(a,b);acc=dsc(a,r);small=min(a.sum(),b.sum())*vv<20
        rows.append(dict(case=os.path.basename(d),label=lab,ml=float(r.sum()*vv),agree=agree,gap95=g95,acc=acc,grade=grade(agree,g95,small)))
        band=nd.distance_transform_edt(~surf(a),sampling=sp)<=5          # Q1 looks only near TS's boundary, where errors live
        err=(a^r)&band;dis=(a^b)&band;n=band.sum()
        vox.append(dict(case=rows[-1]['case'],label=lab,n=int(n),err=int(err.sum()),dis=int(dis.sum()),err_dis=int((err&dis).sum())))
    print('done',d,flush=True)
import pandas as pd
D=pd.DataFrame(rows);V=pd.DataFrame(vox);D.to_csv('per_structure.csv',index=False);V.to_csv('per_voxel_counts.csv',index=False)
def q1(v):
    ed,d,e,n=v.err_dis.sum(),v.dis.sum(),v.err.sum(),v.n.sum();pa=(e-ed)/(n-d);pd_=ed/d
    return dict(p_err_given_disagree=pd_,p_err_given_agree=pa,ratio=pd_/pa,recall=ed/e)
def q2(x):
    rho=spearmanr(x.agree,x.acc).correlation
    # residualise both on log size (rank-based), then correlate: what agreement adds beyond size
    z=np.log(x.ml);ra=np.argsort(np.argsort(x.agree))-np.polyval(np.polyfit(np.argsort(np.argsort(z)),np.argsort(np.argsort(x.agree)),1),np.argsort(np.argsort(z)))
    rc=np.argsort(np.argsort(x.acc))-np.polyval(np.polyfit(np.argsort(np.argsort(z)),np.argsort(np.argsort(x.acc)),1),np.argsort(np.argsort(z)))
    return dict(spearman=rho,partial_on_size=np.corrcoef(ra,rc)[0,1])
def q3(x):
    bad=x.acc<.8;flag=x.grade=='poor'
    return dict(sensitivity=(bad&flag).sum()/max(1,bad.sum()),specificity=(~bad&~flag).sum()/max(1,(~bad).sum()),ppv=(bad&flag).sum()/max(1,flag.sum()),n_bad=int(bad.sum()),n=len(x))
cases=D.case.unique();rng=np.random.default_rng(0);B={k:[] for k in['q1','q2','q3']}
for _ in range(1000):
    s=rng.choice(cases,len(cases));d=pd.concat([D[D.case==c] for c in s]);v=pd.concat([V[V.case==c] for c in s])
    B['q1'].append(q1(v));B['q2'].append(q2(d));B['q3'].append(q3(d))
ci=lambda L,k:np.nanpercentile([x[k] for x in L],[2.5,97.5]).round(3).tolist()
out={q:{k:dict(value=round(float(f(X)[k]),3),ci95=ci(B[q],k)) for k in f(X)} for q,f,X in[('q1',q1,V),('q2',q2,D),('q3',q3,D)]}
out['n_cases']=len(cases);out['n_structures']=len(D)
json.dump(out,open('results.json','w'),indent=1);print(json.dumps(out,indent=1))
