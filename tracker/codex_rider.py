#!/usr/bin/env python3
"""GPU job for Codex: segment lung nodules (and anatomy) on every RIDER Lung CT scan, for the certified-change tracker.

    pip install idc-index dicom2nifti TotalSegmentator xgboost
    python3 codex_rider.py OUT            # e.g. OUT=/path/RIDER_NODULES  (resumes if rerun)

What it does, per CT series of the public RIDER Lung CT collection (IDC, CC BY 3.0/4.0):
  1. download DICOM from IDC (s3, public)          -> OUT/dicom/<patient>/<series>/   (deleted after use)
  2. DICOM -> NIfTI with dicom2nifti (reorient=True) -> kept only in a temp folder
  3. TotalSegmentator -ta lung_nodules (GPU)       -> OUT/masks/<key>_nod.nii.gz
  4. TotalSegmentator total --fast (GPU, 3 mm)     -> OUT/masks/<key>_total3mm.nii.gz
  5. header record (shape, affine, spacing, study date, study/series UID, slice count) -> OUT/series.json
Masks only are kept (a few MB each), so OUT stays small enough to copy to the Seagate drive. CT volumes are not
kept: the receiving side re-downloads them from IDC and checks the affine matches series.json exactly.

Scope: all studies, not only the same-day repeat pair, because later studies of the same patients are the real
follow-ups the tracker is demonstrated on.
"""
import os, sys, json, glob, shutil, subprocess, tempfile, time
import nibabel as nib, numpy as np

OUT = sys.argv[1]; os.makedirs(f'{OUT}/masks', exist_ok=True)
from idc_index import index
c = index.IDCClient()
d = c.sql_query("""select PatientID, StudyInstanceUID, StudyDate, SeriesInstanceUID, SeriesDescription, instanceCount
                   from index where collection_id='rider_lung_ct' and Modality='CT' and instanceCount >= 100""")
rec_f = f'{OUT}/series.json'; REC = json.load(open(rec_f)) if os.path.exists(rec_f) else {}
print(len(d), 'series to process', flush=True)
for i, r in d.sort_values(['PatientID', 'StudyDate']).iterrows():
    key = f"{r.PatientID}__{r.SeriesInstanceUID[-12:]}"
    nod, tot = f'{OUT}/masks/{key}_nod.nii.gz', f'{OUT}/masks/{key}_total3mm.nii.gz'
    if key in REC and os.path.exists(nod) and os.path.exists(tot): continue
    t0 = time.time(); tmp = tempfile.mkdtemp(prefix='rider_')
    try:
        c.download_from_selection(seriesInstanceUID=[r.SeriesInstanceUID], downloadDir=f'{tmp}/dcm', dirTemplate='%SeriesInstanceUID', quiet=True)
        import dicom2nifti
        os.makedirs(f'{tmp}/nii')
        dicom2nifti.convert_directory(f'{tmp}/dcm/{r.SeriesInstanceUID}', f'{tmp}/nii', compression=True, reorient=True)
        v = [f for f in os.listdir(f'{tmp}/nii') if f.endswith('.nii.gz')]
        if not v: print(key, 'no volume', flush=True); continue
        ct = f'{tmp}/nii/{v[0]}'; img = nib.load(ct)
        for task, dst, extra in (('lung_nodules', nod, []), ('total', tot, ['--fast'])):
            if not os.path.exists(dst):
                subprocess.run(['TotalSegmentator', '-i', ct, '-o', dst, '--ml', '-ta', task, '-d', 'gpu'] + extra, check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        REC[key] = dict(patient=r.PatientID, study=r.StudyInstanceUID, series=r.SeriesInstanceUID, date=str(r.StudyDate),
                        description=r.SeriesDescription, slices=int(r.instanceCount), shape=list(img.shape),
                        spacing=[float(z) for z in img.header.get_zooms()[:3]], affine=np.round(img.affine, 5).tolist())
        json.dump(REC, open(rec_f, 'w'), indent=1)
        print(key, f'{time.time() - t0:.0f}s', flush=True)
    except Exception as e:
        print(key, 'FAILED', e, flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
print('ALL DONE', len(REC), 'series', flush=True)
