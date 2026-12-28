"""Second-opinion check: compare TotalSegmentator against CADS (open variant) structure by structure.
Both label maps are on the original CT grid. Outputs per structure: Dice, both volumes, boundary distances (mm),
an agreement grade, and for every TotalSegmentator mesh vertex the distance to the CADS boundary."""
import numpy as np,nibabel as nib,os,re
from scipy import ndimage as nd
ORD_V=['L5','L4','L3','L2','L1']+[f'T{i}' for i in range(12,0,-1)]+[f'C{i}' for i in range(7,0,-1)]
CADS_MAP={551:{1:'spleen',2:'kidney_right',3:'kidney_left',4:'gallbladder',5:'liver',6:'stomach',7:'aorta',8:'inferior_vena_cava',9:'portal_vein_and_splenic_vein',10:'pancreas',11:'adrenal_gland_right',12:'adrenal_gland_left',13:'lung_upper_lobe_left',14:'lung_lower_lobe_left',15:'lung_upper_lobe_right',16:'lung_middle_lobe_right',17:'lung_lower_lobe_right'},
  552:{i+1:'vertebrae_'+v for i,v in enumerate(ORD_V)},
  553:{1:'esophagus',2:'trachea',3:'heart',4:'heart',5:'heart',6:'heart',7:'heart',14:'small_bowel',15:'duodenum',16:'colon',17:'urinary_bladder'},
  554:{1:'humerus_left',2:'humerus_right',3:'scapula_left',4:'scapula_right',5:'clavicula_left',6:'clavicula_right',7:'femur_left',8:'femur_right',9:'hip_left',10:'hip_right',11:'sacrum',12:'gluteus_maximus_left',13:'gluteus_maximus_right',14:'gluteus_medius_left',15:'gluteus_medius_right',16:'gluteus_minimus_left',17:'gluteus_minimus_right',18:'autochthon_left',19:'autochthon_right',20:'iliopsoas_left',21:'iliopsoas_right'},
  555:{**{i:f'rib_left_{i}' for i in range(1,13)},**{i+12:f'rib_right_{i}' for i in range(1,13)}}}
# label definitions that differ between the two models: compared, but flagged so a mismatch is not read as an error
DEF_NOTE={'heart':'CADS heart = myocardium plus four chambers; TotalSegmentator heart also includes the great-vessel roots.',
          'small_bowel':'Bowel outlines depend on how each model treats gas and contents.','colon':'Bowel outlines depend on how each model treats gas and contents.'}
def stitch(out_dir,crop,shape):
    """Reassemble the three overlapping z-pieces into full CT-grid label maps, one per CADS task; keep each piece's central part."""
    x0,x1,y0,y1,chunks=crop;res={}
    cuts=[0]+[(chunks[i][1]+chunks[i+1][0])//2 for i in range(len(chunks)-1)]+[shape[2]]
    for t in CADS_MAP:
        fs=[f'{out_dir}/part{k}/part{k}_part_{t}.nii.gz' for k in range(len(chunks))]
        if not all(os.path.exists(f) for f in fs): continue
        full=np.zeros(shape,'u1')
        for k,(z0,z1) in enumerate(chunks):
            a=np.asarray(nib.load(fs[k]).dataobj).astype('u1');assert a.shape==(x1-x0,y1-y0,z1-z0),(t,k,a.shape)
            lo,hi=cuts[k],cuts[k+1];full[x0:x1,y0:y1,lo:hi]=a[:,:,lo-z0:hi-z0]
        res[t]=full
    return res
def compare(L_ts,names_inv,cads,sp,S,MESH,O):
    """L_ts and every CADS map are in the same LPS-reoriented voxel order as the export uses. Returns per-label stats and per-vertex gaps."""
    out={};gaps={}
    tgt={}
    for t,a in cads.items():
        for ci,lab in CADS_MAP[t].items():tgt.setdefault(lab,[]).append((t,ci))
    for x in S:
        lab=x['label']
        if lab not in tgt: continue
        k=names_inv[lab];A=L_ts==k;B=np.zeros_like(A)
        for t,ci in tgt[lab]: B|=cads[t]==ci
        sa,sb=int(A.sum()),int(B.sum())
        if sb==0: out[lab]=dict(cads_found=False);continue
        bb=nd.find_objects((A|B).astype('u1'))[0];bb=tuple(slice(max(0,q.start-6),q.stop+6) for q in bb);a,b=A[bb],B[bb]
        dice=2*(a&b).sum()/(sa+sb)
        surf=lambda m:m&~nd.binary_erosion(m)
        da=nd.distance_transform_edt(~surf(b),sampling=sp);db=nd.distance_transform_edt(~surf(a),sampling=sp)
        d=np.concatenate([da[surf(a)],db[surf(b)]])
        vv=float(np.prod(sp))/1000
        g=dict(cads_found=True,dice=round(float(dice),3),volume_ts_ml=round(sa*vv,1),volume_cads_ml=round(sb*vv,1),
               mean_gap_mm=round(float(d.mean()),1),gap95_mm=round(float(np.percentile(d,95)),1),
               only_ts_ml=round(float((a&~b).sum()*vv),1),only_cads_ml=round(float((b&~a).sum()*vv),1),note=DEF_NOTE.get(lab,''))
        # overlap scores punish small structures even when outlines are <1 mm apart, so small ones are graded mostly on the gap
        small=min(sa,sb)*vv<20;dmin=(.7 if small else .9,.6 if small else .8)
        g['grade']='close' if dice>=dmin[0] and g['gap95_mm']<=4 else 'fair' if dice>=dmin[1] and g['gap95_mm']<=8 else 'poor'
        out[lab]=g
        # per-vertex gap: distance from each mesh vertex to the CADS boundary (mm), sampled from the distance map
        v=MESH[lab][0];ijk=np.round((v-O)/sp).astype(int)-[q.start for q in bb];ijk=np.clip(ijk,0,np.array(da.shape)-1)
        gaps[lab]=da[ijk[:,0],ijk[:,1],ijk[:,2]].astype('f4')
    return out,gaps
