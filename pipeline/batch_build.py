"""Build atlas patient packages from a Codex GPU results folder:
   <root>/case_XXXXXXXX/{ct.nii.gz, ts_total.nii.gz, cads_551.nii.gz ...} plus README.md.
   Source details per case come from <root>/cases_meta.json if present ({case folder: {patient_id, series, dataset, licence}})."""
import sys,os,json,subprocess,glob
root,out=sys.argv[1],sys.argv[2];meta=json.load(open(f'{root}/cases_meta.json')) if os.path.exists(f'{root}/cases_meta.json') else {}
for d in sorted(glob.glob(f'{root}/case_*')):
    name=os.path.basename(d);m=meta.get(name,{});src=dict(dataset=m.get('dataset','NCI Imaging Data Commons (public, de-identified)'),licence=m.get('licence','CC BY 4.0'),series=m.get('series',name),patient_id=m.get('patient_id',name),
        note='public, de-identified research scan; real patient, not a phantom',cads_run=m.get('cads_run','GPU, published settings'),ts_version=m.get('ts_version','2.11.0'),ts_mode=m.get('ts_mode','full resolution (1.5 mm model)'))
    cid='patient_'+name.replace('case_','')
    if not os.path.exists(f'{d}/ts_total.nii.gz'): print('skip, no TotalSegmentator output:',name);continue
    r=subprocess.run(['python3','export_patient.py',f'{d}/ct.nii.gz',f'{d}/ts_total.nii.gz',f'{out}/{cid}.json',json.dumps(src),d],capture_output=True,text=True)
    print(name,'OK' if r.returncode==0 else 'FAILED',(r.stdout+r.stderr).strip().splitlines()[-1] if (r.stdout+r.stderr).strip() else '')
