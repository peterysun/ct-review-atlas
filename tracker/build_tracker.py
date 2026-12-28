"""Build the certified nodule follow-up data for the app from Codex's RIDER_NODULES folder.

    python3 -I build_tracker.py RIDER_NODULES OUT.json

Input (from codex_rider.py): series.json + masks/<key>_nod.nii.gz + masks/<key>_total3mm.nii.gz.
  - same-day repeat pairs = the two series of each patient's original RIDER test-retest study (study UID 1.3.6.1.4.1.9328.50.1.*)
    -> calibration of measurement noise (true change is zero)
  - later studies of the same patients on other dates -> real follow-ups, analysed with that calibration
Output: one JSON with calibration, leave-one-patient-out check, and per-patient timelines with nodule meshes and a lung
surface (scanner RAS mm, each patient in the frame of their first scan; later scans shifted by the estimated alignment).
"""
import os, sys, json, math, base64, gzip, itertools
import numpy as np, nibabel as nib, scipy.ndimage as nd
from skimage.measure import marching_cubes
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import track as T

ROOT, OUT = sys.argv[1], sys.argv[2]
S = json.load(open(f'{ROOT}/series.json'))
b64 = lambda a: base64.b64encode(gzip.compress(np.ascontiguousarray(a).tobytes(), 9)).decode()
LUNG = list(range(10, 15))   # TotalSegmentator total: lung lobes 10-14


def lungs(key):
    """Lung mask from the 3 mm anatomy run: centroid (alignment) and a light surface mesh (context in 3D)."""
    f = f'{ROOT}/masks/{key}_total3mm.nii.gz'
    if not os.path.exists(f): return None, None
    img = nib.load(f); a = np.isin(np.asarray(img.dataobj), LUNG)
    if a.sum() < 1000: return None, None
    c = T.world(img.affine, np.argwhere(a).mean(0)[None])[0]
    st = 3 if max(img.shape) > 300 else 2       # marching-cubes step: keeps the lung mesh to a few thousand triangles
    v, f_, _, _ = marching_cubes(nd.binary_closing(a, iterations=1).astype(np.float32), 0.5, step_size=st)
    return c, dict(v=T.world(img.affine, v).astype('<f4'), f=f_.astype('<u4'))


def nod_meshes(key):
    """Per-nodule surface meshes in scanner mm (marching cubes on each component, lightly smoothed)."""
    img = nib.load(f'{ROOT}/masks/{key}_nod.nii.gz'); m = np.asarray(img.dataobj) > 0
    lab, n = nd.label(m, structure=np.ones((3, 3, 3))); out = []
    for i, sl in enumerate(nd.find_objects(lab)):
        c = lab[sl] == i + 1
        if c.sum() * np.prod(img.header.get_zooms()[:3]) < T.MIN_VOL: continue
        p = np.pad(nd.gaussian_filter(c.astype(np.float32), 0.7), 1)
        v, f, _, _ = marching_cubes(p, 0.5)
        v = v - 1 + [s.start for s in sl]
        out.append(dict(v=T.world(img.affine, v).astype('<f4'), f=f.astype('<u4')))
    return out


def measure(key):
    n, aff = T.nodules(f'{ROOT}/masks/{key}_nod.nii.gz')
    return n


# ---------------- 1. calibration from same-day repeat pairs ----------------
by_pat = {}
for k, r in S.items(): by_pat.setdefault(r['patient'], []).append((k, r))
records = []; unmatched = []; pairs_used = []
for p, L in sorted(by_pat.items()):
    rep = [(k, r) for k, r in L if r['study'].startswith('1.3.6.1.4.1.9328.50.1.')]
    if len(rep) != 2: continue
    (ka, ra), (kb, rb) = rep
    if abs(ra['spacing'][2] - rb['spacing'][2]) > 0.05: continue          # same protocol only
    na, nb = measure(ka), measure(kb); ca, _ = lungs(ka); cb, _ = lungs(kb)
    shift0 = (cb - ca) if ca is not None and cb is not None else np.zeros(3)
    M, sh = T.pair(na, nb, shift0)
    for i, j, dist in M:
        records.append(dict(patient=p, v1=na[i]['vol_mm3'], v2=nb[j]['vol_mm3'], d1=na[i]['d_mean'], d2=nb[j]['d_mean'], dist_mm=round(dist, 1)))
    mi, mj = {i for i, _, _ in M}, {j for _, j, _ in M}
    unmatched += [dict(patient=p, vol_mm3=x['vol_mm3']) for i, x in enumerate(na) if i not in mi]
    unmatched += [dict(patient=p, vol_mm3=x['vol_mm3']) for j, x in enumerate(nb) if j not in mj]
    pairs_used.append(dict(patient=p, n1=len(na), n2=len(nb), matched=len(M), slice_mm=ra['spacing'][2]))
    print(p, 'repeat pair', len(na), len(nb), 'matched', len(M), flush=True)

cal = T.calibrate(records); check = T.lopo(records)
# "new nodule" noise: in a same-day repeat every unmatched nodule is spurious; report how often one of a given size appears
NP = max(len(pairs_used), 1)
new_noise = [dict(min_mm3=v, patients_with_spurious=len({u['patient'] for u in unmatched if u['vol_mm3'] >= v}), of=NP)
             for v in (15, 34, 113, 268)]

# ---------------- 2. real follow-ups on other dates ----------------
timelines = []
for p, L in sorted(by_pat.items()):
    dates = sorted({r['date'] for _, r in L})
    if len(dates) < 2: continue
    # one scan per date: the one closest in slice spacing to the calibration scans (protocol match matters)
    cal_sp = np.median([q['slice_mm'] for q in pairs_used]) if pairs_used else 1.25
    pick = []
    for d in dates:
        c = [(abs(r['spacing'][2] - cal_sp), -r['slices'], k, r) for k, r in L if r['date'] == d]
        pick.append(sorted(c)[0][2:])
    scans = []; base_c = None
    for k, r in pick:
        c, lm = lungs(k); n = measure(k); meshes = nod_meshes(k)
        if base_c is None: base_c = c
        scans.append(dict(key=k, date=r['date'], slice_mm=r['spacing'][2], protocol_match=bool(abs(r['spacing'][2] - cal_sp) < 0.05),
                          nodules=n, meshes=meshes, lung=lm, lung_c=c))
    # chain matching scan to scan; shifts accumulate so every scan is drawn in the first scan's frame
    tracks = {}; tid = 0; total_shift = np.zeros(3); prev_ids = {}
    for t, s in enumerate(scans):
        s['shift'] = [0, 0, 0]
        if t == 0:
            for i, _ in enumerate(s['nodules']): tracks[tid] = {0: i}; prev_ids[i] = tid; tid += 1
            continue
        a = scans[t - 1]; sh0 = (s['lung_c'] - a['lung_c']) if s['lung_c'] is not None and a['lung_c'] is not None else np.zeros(3)
        M, sh = T.pair(a['nodules'], s['nodules'], sh0); total_shift = total_shift + sh; s['shift'] = (-total_shift).round(2).tolist()
        new_ids = {}
        for i, j, _ in M:
            g = prev_ids.get(i)
            if g is None: g = tid; tid += 1; tracks[g] = {}
            tracks[g][t] = j; new_ids[j] = g
        for j, _ in enumerate(s['nodules']):
            if j not in new_ids: tracks[tid] = {t: j}; new_ids[j] = tid; tid += 1
        prev_ids = new_ids
    tl = []
    for g, occ in tracks.items():
        steps = []; ts = sorted(occ)
        for t0, t1 in zip(ts, ts[1:]):
            if t1 != t0 + 1: continue
            v = T.verdict(cal, scans[t0]['nodules'][occ[t0]], scans[t1]['nodules'][occ[t1]])
            v['from'], v['to'] = scans[t0]['date'], scans[t1]['date']
            v['protocol_match'] = bool(scans[t0]['protocol_match'] and scans[t1]['protocol_match'])
            steps.append(v)
        first, last = ts[0], ts[-1]
        tl.append(dict(id=g, seen={str(t): occ[t] for t in ts}, steps=steps,
                       status='new' if first > 0 else 'gone' if last < len(scans) - 1 else 'tracked',
                       max_d=max(scans[t]['nodules'][occ[t]]['d_mean'] for t in ts)))
    tl.sort(key=lambda x: -x['max_d'])
    timelines.append(dict(patient=p, scans=[dict(date=s['date'], slice_mm=s['slice_mm'], protocol_match=s['protocol_match'], shift=s['shift'],
                     nodules=s['nodules'], meshes=[dict(v=b64(m['v']), f=b64(m['f']), nv=len(m['v']), nf=len(m['f'])) for m in s['meshes']],
                     lung=dict(v=b64(s['lung']['v']), f=b64(s['lung']['f']), nv=len(s['lung']['v']), nf=len(s['lung']['f'])) if s['lung'] else None)
                     for s in scans], tracks=tl))
    print(p, 'follow-up', len(scans), 'scans', len(tl), 'tracks', flush=True)

json.dump(dict(format='certified nodule follow-up v1', synthetic=any(r.get('description') == 'synthetic' for r in S.values()), alpha=T.ALPHA, frame='scanner RAS mm of each patient\'s first scan',
               calibration=dict(**cal, pairs=pairs_used, nodules=len(records), records=records), lopo=check, spurious_new=new_noise,
               guarantee=T.__doc__.split('Guarantee, stated exactly:')[1].strip(),
               source=dict(dataset='RIDER Lung CT (NCI Imaging Data Commons)', licence='CC BY 3.0 / CC BY 4.0',
                           model='TotalSegmentator lung_nodules (open)', anatomy='TotalSegmentator total, 3 mm'),
               timelines=timelines), open(OUT, 'w'), separators=(',', ':'))
print('wrote', OUT, round(os.path.getsize(OUT) / 1e6, 1), 'MB;', len(records), 'calibration nodules from', len(pairs_used), 'pairs;',
      len(timelines), 'follow-up patients', flush=True)
print('calibration', json.dumps(cal['bins'])); print('lopo', json.dumps({k: v for k, v in check.items() if k != 'per_patient'}))
