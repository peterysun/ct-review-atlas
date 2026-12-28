"""Opportunistic screening measures from a routine CT, computed twice: once inside TotalSegmentator's outline and once
inside CADS's outline of the same structure. The point is not only the number but whether the *verdict* survives the
choice of outline ("holds under both models").

Every cut-off below is copied from a cited study; nothing is tuned here. All of them were derived on manually placed
regions or specific protocols, so the verdicts are screening flags for a clinician to check, never diagnoses.

Inputs are arrays already reoriented to LPS (x = toward patient left, y = toward back, z = up), spacing in mm.
"""
import numpy as np
import scipy.ndimage as nd

REFS = {
 'pickhardt2013': dict(t='Pickhardt et al., Ann Intern Med 2013: L1 trabecular attenuation vs DXA in 1,867 adults',
                       u='https://pmc.ncbi.nlm.nih.gov/articles/PMC3736840'),
 'jang2019': dict(t='Jang et al., Radiology 2019: normative L1 attenuation in >20,000 adults; automated values run ~20 HU above manual ROIs',
                  u='https://pmc.ncbi.nlm.nih.gov/articles/PMC6492986'),
 'pv2024': dict(t='Eur Radiol 2024 (1,676 adults, unenhanced + portal venous + delayed CT): portal venous liver HU predicts moderate steatosis',
                u='https://pubmed.ncbi.nlm.nih.gov/38834787/'),
 'umich': dict(t='University of Michigan liver/spleen attenuation dataset: phase-specific liver thresholds for moderate-severe steatosis',
               u='https://deepblue.lib.umich.edu/data/downloads/z603qz70w'),
 'uspstf': dict(t='USPSTF evidence review: AAA most commonly defined as abdominal aortic diameter of 3.0 cm or more',
                u='https://www.ncbi.nlm.nih.gov/books/NBK551974'),
 'psoas': dict(t='Psoas density runs higher than whole-L3-slice muscle density (42 vs 32 HU), so psoas-based values underestimate myosteatosis',
               u='https://pmc.ncbi.nlm.nih.gov/articles/PMC7359407'),
}


def _crop(m, pad=3):
    """Bounding box of a mask with a small margin, so distance transforms stay cheap."""
    sl = nd.find_objects(m.astype(np.uint8))
    if not sl or sl[0] is None: return None
    return tuple(slice(max(0, s.start - pad), s.stop + pad) for s in sl[0])


def _core(m, sp, depth_mm):
    """Voxels at least depth_mm inside the mask (drops edges, partial-volume rims and thin processes)."""
    bb = _crop(m)
    if bb is None: return None, None
    dt = nd.distance_transform_edt(m[bb], sampling=sp)
    return dt >= depth_mm, bb


def l1_trabecular(C, m, sp):
    """Median HU of the trabecular core at MID-BODY height, like the axial oval ROI of the published method:
    keep the largest connected piece of the vertebra mask (drops stray voxels), take the middle third of its height
    (endplates and the discs next to them read as low density and would fake osteoporosis), erode each slice 5 mm
    in-plane, keep the largest piece per slice (the body, not the posterior arch) and drop anything above 400 HU."""
    if m is None or m.sum() < 500: return None
    lab, n = nd.label(m)
    if n > 1: m = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    zs = np.where(m.any((0, 1)))[0]; z0, z1 = zs.min(), zs.max()
    band = range(int(round(z0 + (z1 - z0) / 3)), int(round(z0 + 2 * (z1 - z0) / 3)) + 1)
    vals = []; zz = []
    for z in band:
        s = m[:, :, z]
        if s.sum() < 20: continue
        core = nd.distance_transform_edt(s, sampling=sp[:2]) >= 5.0
        l2, k = nd.label(core)
        if k == 0: continue
        if k > 1: core = l2 == (np.bincount(l2.ravel())[1:].argmax() + 1)
        v = C[:, :, z][core]; v = v[v < 400]; vals.append(v); zz.append(z)
    if not vals: return None
    v = np.concatenate(vals)
    if v.size < 50: return None
    return dict(value=float(np.median(v)), n=int(v.size), z=float(np.mean(zz)))

def organ_core_hu(C, m, sp, depth):
    """Median HU deep inside an organ (avoids edges, the capsule and partial volume with fat)."""
    if m is None or m.sum() < 500: return None
    core, bb = _core(m, sp, depth)
    if core is None or core.sum() < 50: return None
    v = C[bb][core]
    return dict(value=float(np.median(v)), n=int(v.size), z=float(bb[2].start + np.argwhere(core)[:, 2].mean()))


def aorta_infrarenal(m, sp, z_top):
    """Largest infrarenal diameter. Each axial slice below z_top (renal level): biggest connected piece, fitted with an
    ellipse from its second moments; the ellipse's minor axis approximates the true diameter even where the aorta runs
    obliquely through the slice. The lowest 10 mm (bifurcation flare, two lumens merging) are ignored."""
    if m is None or m.sum() < 500: return None
    zs = np.where(m.any((0, 1)))[0]
    zs = zs[zs <= z_top]
    if zs.size < 5: return None
    zs = zs[zs >= zs.min() + int(round(10 / sp[2]))]
    best = None; prof = []
    for z in zs:
        s = m[:, :, z]
        lab, n = nd.label(s)
        if n == 0: continue
        if n > 1: s = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
        p = np.argwhere(s) * sp[:2]
        if len(p) < 10: continue
        ev = np.linalg.eigvalsh(np.cov(p.T))
        dmin, dmaj = 4 * np.sqrt(max(ev[0], 0)), 4 * np.sqrt(max(ev[1], 0))   # ellipse semi-axis = 2*sqrt(eigenvalue)
        prof.append((int(z), round(float(dmin), 1)))
        if best is None or dmin > best['value']: best = dict(value=float(dmin), major=float(dmaj), z=float(z))
    if best: best['profile'] = prof
    return best


def l3_muscle(C, masks, sp, z):
    """Paraspinal + psoas muscle at the L3 level (three slices around the vertebral centre), restricted to the standard
    muscle range -29..150 HU. TotalSegmentator's open model has no abdominal-wall muscles, so this is not the full L3
    cross-section that published sarcopenia/myosteatosis cut-offs use."""
    zz = [q for q in (z - 1, z, z + 1) if 0 <= q < C.shape[2]]
    area = []; hu = []
    for q in zz:
        s = np.zeros(C.shape[:2], bool)
        for m in masks:
            if m is not None: s |= m[:, :, q]
        c = C[:, :, q]; s &= (c >= -29) & (c <= 150)
        area.append(s.sum() * sp[0] * sp[1] / 100.0); hu.extend(c[s].tolist())
    if not hu: return None
    return dict(value=float(np.mean(hu)), area_cm2=round(float(np.mean(area)), 1), z=float(z))


def phase_estimate(C, m_aorta, m_pv):
    """Rough phase from vessel density, used only when the validated TotalSegmentator phase model was not run.
    Unenhanced blood is ~40 HU; arterial phase makes the aorta much brighter than the portal vein."""
    a = organ_core_hu(C, m_aorta, (1, 1, 1), 2.0); p = organ_core_hu(C, m_pv, (1, 1, 1), 1.0)
    if not a: return dict(phase='unknown', source='estimate')
    if a['value'] < 80: return dict(phase='native', source='estimate', aorta_hu=round(a['value']))
    if p and a['value'] > 1.5 * p['value'] and a['value'] > 180:
        return dict(phase='arterial', source='estimate', aorta_hu=round(a['value']), portal_hu=round(p['value']))
    return dict(phase='portal_venous', source='estimate', aorta_hu=round(a['value']), portal_hu=round(p['value']) if p else None)


def run(C, L, NI, cads_masks, sp, phase=None, ag=None):
    """C: CT (HU) LPS; L: TotalSegmentator labels; NI: name -> label id; cads_masks: fn(name) -> bool mask or None.
    phase: dict from totalseg_get_phase, or None. ag: per-structure agreement (to report numbering swaps)."""
    ag = ag or {}
    ts = lambda n: (L == NI[n]) if n in NI and (L == NI[n]).any() else None
    sp = np.asarray(sp, float)
    if phase is None: phase = phase_estimate(C, ts('aorta'), ts('portal_vein_and_splenic_vein'))
    out = []

    def both(fn, *names):
        return fn(*[ts(n) for n in names]), fn(*[cads_masks(n) for n in names])

    # ---- 1. bone density at L1 ----
    a, b = both(lambda m: l1_trabecular(C, m, sp), 'vertebrae_L1')
    def v_l1(x):
        if x is None: return None
        return 'low' if x <= 110 else 'mid' if x <= 160 else 'ok'
    out.append(dict(id='l1_bmd', name='Bone density (L1 trabecular)', unit='HU', ts=a, cads=b,
        verdict_ts=v_l1(a and a['value']), verdict_cads=v_l1(b and b['value']),
        verdicts={'low': 'In the range where osteoporosis is likely (110 HU or less was over 90% specific)',
                  'mid': 'Between the two published cut-offs: bone density is uncertain; DXA would settle it',
                  'ok': 'Above 160 HU, where osteoporosis is unlikely (160 HU or less was 90% sensitive)'},
        caveat='Cut-offs come from manually placed ROIs on calibrated 120 kV scanners. Automated measures run about 20 HU higher, which pushes borderline cases toward normal. Not a substitute for DXA.',
        numbering=ag.get('vertebrae_L1', {}).get('renumbered'), refs=['pickhardt2013', 'jang2019'], structure='vertebrae_L1', cutoffs=[110, 160]))

    # ---- 2. liver fat (phase-dependent) ----
    la, lb = both(lambda m: organ_core_hu(C, m, sp, 8.0), 'liver')
    sa, sb = both(lambda m: organ_core_hu(C, m, sp, 5.0), 'spleen')
    ph = phase.get('phase', 'unknown')
    cut = {'native': 40, 'portal_venous': 80, 'arterial_late': 55, 'arterial_early': 55, 'arterial': 55}.get(ph)
    def v_liv(x):
        if x is None or cut is None: return None
        return 'low' if x < cut else 'border' if x < cut + 10 else 'ok'
    out.append(dict(id='liver_fat', name='Liver fat (liver density)', unit='HU', ts=la, cads=lb,
        extra=dict(spleen_ts=sa and round(sa['value']), spleen_cads=sb and round(sb['value']), phase=phase, cutoff=cut),
        verdict_ts=v_liv(la and la['value']), verdict_cads=v_liv(lb and lb['value']),
        verdicts={'low': f'Below {cut} HU for this phase: in the range of moderate or worse fatty liver',
                  'border': f'Within 10 HU above the {cut} HU cut-off: borderline',
                  'ok': f'{cut + 10} HU or more for this phase, clear of the {cut} HU cut-off: moderate fatty liver unlikely'},
        caveat=('Liver density depends heavily on contrast timing. ' + (
            'Phase from the validated TotalSegmentator phase model.' if phase.get('source') == 'totalsegmentator' else
            'Phase was only estimated from vessel densities here, so treat this verdict as provisional.')
            + (' The arterial cut-off comes from a single dataset and is the weakest of the three.' if cut == 55 else '')
            + (' No cut-off is used for this phase.' if cut is None else '')),
        refs=['pv2024', 'umich'], structure='liver', cutoffs=[cut, cut + 10] if cut else []))

    # ---- 3. abdominal aorta diameter ----
    kz = [np.argwhere(m)[:, 2].mean() for m in (ts('kidney_left'), ts('kidney_right')) if m is not None]
    z_top = int(min(kz)) if kz else None
    if z_top is not None:
        a, b = both(lambda m: aorta_infrarenal(m, sp, z_top), 'aorta')
        v_ao = lambda x: None if x is None else 'low' if x >= 30 else 'ok'
        out.append(dict(id='aaa', name='Abdominal aorta, widest point below the kidneys', unit='mm', ts=a, cads=b,
            verdict_ts=v_ao(a and a['value']), verdict_cads=v_ao(b and b['value']),
            verdicts={'low': '3.0 cm or more: in the aneurysm range by the standard definition',
                      'ok': 'Under 3.0 cm: below the standard aneurysm definition'},
            caveat='Measured on the outline the model drew, as the short axis of each axial slice; a radiologist measures outer wall to outer wall perpendicular to the vessel. Renal level approximated by the kidney centres.',
            refs=['uspstf'], structure='aorta', cutoffs=[30]))

    # ---- 4. muscle quality at L3 (reported, no verdict) ----
    m3 = ts('vertebrae_L3')
    if m3 is not None:
        z3 = int(round(np.argwhere(m3)[:, 2].mean())); mus = ['autochthon_left', 'autochthon_right', 'iliopsoas_left', 'iliopsoas_right']
        a = l3_muscle(C, [ts(n) for n in mus], sp, z3); b = l3_muscle(C, [cads_masks(n) for n in mus], sp, z3)
        out.append(dict(id='l3_muscle', name='Back and psoas muscle at L3', unit='HU', ts=a, cads=b, verdict_ts=None, verdict_cads=None,
            caveat='Reported without a verdict: published myosteatosis cut-offs (41 HU, or 33 HU if BMI 25 or more) use every muscle in the L3 slice, and psoas runs denser than the whole slice. Muscle area needs height to become an index, and height is not in the scan.',
            refs=['psoas'], structure='autochthon_left'))

    for x in out:   # does the call survive swapping one model's outline for the other's?
        vt, vc = x['verdict_ts'], x['verdict_cads']
        x['robust'] = None if vt is None or vc is None else bool(vt == vc)
        for k in ('ts', 'cads'):
            if x[k]: x[k]['value'] = round(x[k]['value'], 1)
        # decision margin: how far the value sits from the nearest cut-off, against how much the two outlines disagree.
        # A call is "solid" when the margin is several times the outline-to-outline spread.
        cs = x.get('cutoffs') or []
        if x['ts'] and cs:
            v = x['ts']['value']; m_ = min(abs(v - c) for c in cs); sp_ = abs(v - x['cads']['value']) if x['cads'] else None
            x['margin'] = round(m_, 1); x['spread'] = None if sp_ is None else round(sp_, 1)
            x['stability'] = ('unknown' if sp_ is None else 'solid' if m_ >= 3 * max(sp_, 1) else 'fragile' if m_ < max(sp_, 1) else 'moderate')
    return dict(measures=out, phase=phase, refs=REFS,
                note='Screening flags computed automatically from a scan taken for another reason. They are not diagnoses and have not been checked by a radiologist.')
