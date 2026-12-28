#!/usr/bin/env python3
"""scan2atlas: one CT scan in, one Living-body-atlas patient package out.

    python3 scan2atlas.py SCAN OUTDIR [--id NAME] [--device gpu|cpu] [--fast] [--skip-cads] [--meta meta.json]

SCAN is a NIfTI file (.nii / .nii.gz), a folder of DICOM files, or a .zip of DICOM files.
Steps (each skipped if its output already exists, so a crashed run resumes where it stopped):
  1 input    convert to NIfTI, check it is a usable CT (modality, HU range, slice spacing, tilt, coverage)
  2 total    TotalSegmentator 'total' task (117 structures)
  3 phase    TotalSegmentator contrast-phase model (needed for the liver-fat cut-off)
  4 cads     CADS open model, tasks 551-555 (the independent second opinion)
  5 package  meshes, slices, agreement, failure and numbering checks, screening, alignment -> patient_<id>.json

Progress is written to OUTDIR/<id>/status.json after every step, which is what the upload server reads.
Nothing leaves this machine. Environment: CADS_HOME = path to a CADS checkout (default ~/CADS), CADS_PYTHON = the
python inside its environment (default: python3).
"""
import argparse, json, os, shutil, subprocess, sys, time, zipfile, tempfile
import numpy as np, nibabel as nib

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ['input', 'total', 'phase', 'cads', 'package']


class Job:
    """Tracks progress in status.json so a server (or a person) can watch the run."""
    def __init__(self, d, cid):
        self.d, self.f = d, os.path.join(d, 'status.json')
        self.s = json.load(open(self.f)) if os.path.exists(self.f) else dict(id=cid, state='queued', steps={k: 'pending' for k in STEPS}, log=[])
        self.s['started'] = self.s.get('started', time.time())

    def save(self):
        self.s['updated'] = time.time(); json.dump(self.s, open(self.f + '.tmp', 'w'), indent=1); os.replace(self.f + '.tmp', self.f)

    def log(self, msg):
        print(msg, flush=True); self.s['log'] = (self.s['log'] + [f"{time.strftime('%H:%M:%S')} {msg}"])[-60:]; self.save()

    def step(self, k, state):
        self.s['steps'][k] = state; self.s['state'] = 'running'; self.s['step'] = k; self.save()

    def fail(self, msg):
        self.s['state'] = 'failed'; self.s['error'] = msg; self.log('FAILED: ' + msg); sys.exit(1)


def run(cmd, job, env=None):
    job.log('$ ' + ' '.join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    tail = (r.stdout + r.stderr).strip().splitlines()[-8:]
    if r.returncode != 0: job.fail(f'{os.path.basename(cmd[0])} exited {r.returncode}: ' + ' | '.join(tail[-3:]))
    return r


def to_nifti(src, ct, job):
    """NIfTI is copied; DICOM (folder or zip) is converted with dicom2nifti after checking the modality tag."""
    if src.endswith(('.nii', '.nii.gz')):
        img = nib.load(src); nib.save(img, ct); return {}
    tmp = tempfile.mkdtemp(prefix='scan2atlas_')
    try:
        if src.endswith('.zip'):
            with zipfile.ZipFile(src) as z:
                for m in z.namelist():   # refuse path tricks inside the archive
                    if m.startswith('/') or '..' in m.split('/'): job.fail(f'unsafe path in zip: {m}')
                z.extractall(tmp)
            src = tmp
        import pydicom, dicom2nifti
        meta = {}
        for root, _, files in os.walk(src):
            for f in files:
                try:
                    h = pydicom.dcmread(os.path.join(root, f), stop_before_pixels=True)
                except Exception:
                    continue
                meta = dict(modality=str(getattr(h, 'Modality', '')), kvp=str(getattr(h, 'KVP', '')),
                            manufacturer=str(getattr(h, 'Manufacturer', '')), series=str(getattr(h, 'SeriesDescription', '')))
                break
            if meta: break
        if not meta: job.fail('no readable DICOM files found')
        if meta['modality'] != 'CT': job.fail(f"this tool needs CT; the files say modality {meta['modality'] or 'unknown'}")
        out = os.path.join(tmp, 'nii'); os.makedirs(out)
        dicom2nifti.convert_directory(src, out, compression=True, reorient=False)
        vols = sorted((os.path.getsize(os.path.join(out, f)), f) for f in os.listdir(out) if f.endswith('.nii.gz'))
        if not vols: job.fail('DICOM conversion produced no volume (single slices or an unsupported series?)')
        if len(vols) > 1: job.log(f'{len(vols)} series found; using the largest ({vols[-1][1]})')
        shutil.copy(os.path.join(out, vols[-1][1]), ct); return meta
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_ct(ct, job):
    """Refuse scans the rest of the pipeline would silently get wrong."""
    img = nib.load(ct); a = np.asarray(img.dataobj, dtype=np.float32); z = img.header.get_zooms()[:3]
    R = img.affine[:3, :3]; s = np.linalg.norm(R, axis=0)
    tilt = float(np.degrees(np.arccos(np.clip(np.abs(R / s).max(0), 0, 1))).max())
    lo, hi = float(np.percentile(a, 0.5)), float(np.percentile(a, 99.9))
    info = dict(shape=list(a.shape), spacing_mm=[round(float(q), 3) for q in z], tilt_deg=round(tilt, 2), hu_p0_5=round(lo), hu_p99_9=round(hi),
                coverage_mm=round(float(z[2] * a.shape[2])))
    if a.ndim != 3: job.fail('expected one 3D volume')
    if lo > -800 or hi < 200: job.fail(f'values do not look like CT in Hounsfield units (0.5-99.9 percentile {lo:.0f} to {hi:.0f})')
    if max(z) > 5.01: job.fail(f'slices are {max(z):.1f} mm apart; 5 mm or less is needed')
    if tilt >= 1.0: job.fail(f'scan is tilted {tilt:.1f} degrees (gantry tilt or oblique reformat); not supported yet')
    if info['coverage_mm'] < 150: job.log(f"warning: only {info['coverage_mm']} mm of body covered; many structures will be missing")
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scan'); ap.add_argument('outdir')
    ap.add_argument('--id', help='case name (default: from the file name)')
    ap.add_argument('--device', default='gpu', choices=['gpu', 'cpu'])
    ap.add_argument('--fast', action='store_true', help='3 mm TotalSegmentator model and no CADS: about a minute on GPU, no second opinion')
    ap.add_argument('--skip-cads', action='store_true'); ap.add_argument('--skip-phase', action='store_true')
    ap.add_argument('--meta', help='JSON with patient_id, series, dataset, licence (shown in the app)')
    a = ap.parse_args()
    cid = a.id or os.path.basename(a.scan.rstrip('/')).split('.')[0]
    cid = ''.join(c if c.isalnum() or c in '-_' else '_' for c in cid)[:60]
    d = os.path.join(a.outdir, cid); os.makedirs(d, exist_ok=True); job = Job(d, cid)
    ct, ts = os.path.join(d, 'ct.nii.gz'), os.path.join(d, 'ts_total.nii.gz')
    meta = json.load(open(a.meta)) if a.meta else {}

    # 1 input
    job.step('input', 'running')
    if not os.path.exists(ct): meta.update({k: v for k, v in to_nifti(a.scan, ct, job).items() if v})
    job.s['scan'] = check_ct(ct, job); job.step('input', 'done'); job.log(f"scan ok: {job.s['scan']}")

    # 2 TotalSegmentator
    job.step('total', 'running')
    if not os.path.exists(ts):
        run(['TotalSegmentator', '-i', ct, '-o', ts, '--ml', '-d', a.device] + (['--fast'] if a.fast else []), job)
    job.step('total', 'done')

    # 3 contrast phase
    ph = os.path.join(d, 'phase.json')
    if a.skip_phase: job.step('phase', 'skipped')
    else:
        job.step('phase', 'running')
        if not os.path.exists(ph): run(['totalseg_get_phase', '-i', ct, '-o', ph, '-d', a.device], job)
        job.step('phase', 'done')

    # 4 CADS second opinion
    if a.fast or a.skip_cads: job.step('cads', 'skipped')
    else:
        job.step('cads', 'running')
        home = os.environ.get('CADS_HOME', os.path.expanduser('~/CADS')); py = os.environ.get('CADS_PYTHON', 'python3')
        script = os.path.join(home, 'cads', 'scripts', 'predict_images.py')
        if not os.path.exists(script): job.fail(f'CADS not found at {home} (set CADS_HOME), or rerun with --skip-cads')
        ind, outd = os.path.join(d, '_cads_in'), os.path.join(d, '_cads_out'); os.makedirs(ind, exist_ok=True)
        if not os.path.exists(os.path.join(ind, 'ct.nii.gz')): os.symlink(os.path.abspath(ct), os.path.join(ind, 'ct.nii.gz'))
        for t in (551, 552, 553, 554, 555):
            dst = os.path.join(d, f'cads_{t}.nii.gz')
            if os.path.exists(dst): continue
            run([py, script, '-in', ind, '-out', outd, '-task', str(t), '-license', 'open'] + (['--cpu'] if a.device == 'cpu' else []), job)
            hits = [os.path.join(r, f) for r, _, fs in os.walk(outd) for f in fs if f.endswith(f'_part_{t}.nii.gz')]
            if not hits: job.fail(f'CADS task {t} wrote no output')
            shutil.move(hits[0], dst); job.log(f'CADS task {t} done')
        job.step('cads', 'done')

    # 5 package (export_patient also writes cases.json in OUTDIR)
    job.step('package', 'running')
    import importlib.metadata as im
    src = dict(dataset=meta.get('dataset', 'uploaded scan'), licence=meta.get('licence', 'not stated'), series=meta.get('series', cid),
               patient_id=meta.get('patient_id', cid), note=meta.get('note', 'uploaded scan; identity not checked by this tool'),
               ts_version=im.version('TotalSegmentator'), ts_mode='fast (3 mm model)' if a.fast else f'full resolution (1.5 mm model), {a.device.upper()}',
               cads_run=meta.get('cads_run', f'{a.device.upper()}, published settings, whole scan'), scanner=dict(kvp=meta.get('kvp'), manufacturer=meta.get('manufacturer')))
    if os.path.exists(ph):
        p = json.load(open(ph)); src['phase'] = dict(phase=p.get('phase'), pi_time=p.get('pi_time'), probability=p.get('probability'))
    pkg = os.path.join(a.outdir, f'patient_{cid}.json')
    cads_dir = d if any(os.path.exists(os.path.join(d, f'cads_{t}.nii.gz')) for t in (551, 552, 553, 554, 555)) else ''
    run([sys.executable, os.path.join(HERE, 'export_patient.py'), ct, ts, pkg, json.dumps(src)] + ([cads_dir] if cads_dir else []), job)
    job.s['outputs'] = [os.path.basename(pkg), os.path.basename(pkg).replace('.json', '_grid.json')]
    job.step('package', 'done'); job.s['state'] = 'done'; job.log(f'done in {time.time() - job.s["started"]:.0f} s'); job.save()


if __name__ == '__main__':
    main()
