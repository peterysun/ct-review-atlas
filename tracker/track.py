"""Certified change for lung nodules between two CT scans.

The question a follow-up scan asks is "did this nodule really change?" Volume measured by a segmentation model wobbles
even when nothing changed: breathing depth, reconstruction, partial volume and the model itself. This module

  1. finds nodules in each scan (TotalSegmentator lung_nodules masks) and measures them (volume; Lung-RADS-style mean
     axial diameter = average of long and short axis on the largest axial cross-section),
  2. aligns the two scans (lung-centroid translation, refined by the median offset of provisional matches) and
     matches nodules one-to-one (Hungarian assignment, distance gate),
  3. calibrates a split-conformal threshold on SAME-DAY REPEAT scans (RIDER), where the true change is zero by design:
     score s = |log(V2/V1)|; threshold q = the ceil((n+1)(1-alpha))-th smallest calibration score, per size bin
     (Mondrian conformal, bins at the Lung-RADS 6 mm / 10 mm volumes, merged until each holds enough nodules),
  4. certifies a change only if |log(V2/V1)| > q.

Guarantee, stated exactly: if a new nodule pair is exchangeable with the calibration pairs of its size bin and its
true volume did not change, the probability that it is flagged as changed is at most alpha. This controls FALSE
ALARMS. It is marginal (averaged over nodules like the calibration set), not a per-patient promise; nodules from the
same patient are not independent, so leave-one-patient-out checks are reported alongside; and it holds only for scans
like the calibration scans (same-protocol repeat chest CT). The +- interval on the true change additionally assumes
the measurement noise is the same when the nodule did change, and is labelled approximate.
"""
import json, math
import numpy as np, nibabel as nib, scipy.ndimage as nd
from scipy.optimize import linear_sum_assignment

ALPHA = 0.10
BINS = [113.0, 524.0]          # mm3, Lung-RADS volumes for 6 mm and 10 mm mean diameter
MIN_VOL = 15.0                 # mm3 (~3 mm sphere); smaller components are model noise


def world(aff, ijk): return (aff[:3, :3] @ np.asarray(ijk, float).T).T + aff[:3, 3]


def nodules(mask_path, ct_path=None):
    """Connected nodule components with volume, centroid (scanner mm), equivalent and Lung-RADS mean diameters."""
    img = nib.load(mask_path); m = np.asarray(img.dataobj) > 0; aff = img.affine; sp = np.array(img.header.get_zooms()[:3], float)
    ct = np.asarray(nib.load(ct_path).dataobj) if ct_path else None
    lab, n = nd.label(m, structure=np.ones((3, 3, 3)))
    out = []
    for i, sl in enumerate(nd.find_objects(lab)):
        c = lab[sl] == i + 1; vol = float(c.sum() * sp.prod())
        if vol < MIN_VOL: continue
        idx = np.argwhere(c) + [s.start for s in sl]
        # largest axial cross-section: long axis = farthest pair of points; short axis = extent perpendicular to it
        zc = np.bincount(np.argwhere(c)[:, 2]).argmax(); p = np.argwhere(c[:, :, zc]) * sp[:2]
        if len(p) > 1:
            d2 = ((p[:, None] - p[None]) ** 2).sum(-1); a, b = np.unravel_index(d2.argmax(), d2.shape)
            u = (p[b] - p[a]) / max(np.sqrt(d2[a, b]), 1e-6); v = np.array([-u[1], u[0]])
            long_ = float(np.sqrt(d2[a, b]) + sp[0]); short = float(np.ptp(p @ v) + sp[0])
        else:
            long_ = short = float(sp[0])
        rec = dict(vol_mm3=round(vol, 1), centroid=world(aff, idx.mean(0)[None])[0].round(2).tolist(),
                   d_eq=round((6 * vol / math.pi) ** (1 / 3), 2), d_mean=round((long_ + short) / 2, 2),
                   long=round(long_, 2), short=round(short, 2), voxels=int(c.sum()))
        if ct is not None: rec['hu'] = round(float(np.median(ct[sl][c])))
        out.append(rec)
    return out, aff


def lung_centroid(ct_path):
    """Centroid of the air-filled lungs (largest internal air regions), in scanner mm, for coarse alignment."""
    img = nib.load(ct_path); a = np.asarray(img.dataobj)[::2, ::2, ::2]
    lab, n = nd.label(a < -400)
    edge = set(np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel()])))
    sz = nd.sum(np.ones_like(lab), lab, range(1, n + 1)); keep = [i + 1 for i in np.argsort(sz)[::-1][:4] if i + 1 not in edge and sz[i] > 2000]
    ijk = np.argwhere(np.isin(lab, keep)).mean(0) * 2
    return world(img.affine, ijk[None])[0]


def match(A, B, shift):
    """One-to-one matching of nodules A (scan 1) to B (scan 2) after shifting A by `shift`; gate = max(10 mm, larger diameter)."""
    if not A or not B: return []
    ca = np.array([x['centroid'] for x in A]) + shift; cb = np.array([x['centroid'] for x in B])
    D = np.linalg.norm(ca[:, None] - cb[None], axis=-1)
    gate = np.maximum(10.0, np.maximum.outer([x['d_eq'] for x in A], [x['d_eq'] for x in B]))
    C = np.where(D <= gate, D, 1e6); r, c = linear_sum_assignment(C)
    return [(int(i), int(j), float(D[i, j])) for i, j in zip(r, c) if C[i, j] < 1e6]


def pair(nA, nB, shift0):
    """Coarse shift from the lungs, then refine with the median offset of confident matches (handles breathing shift)."""
    sh = np.asarray(shift0, float); M = match(nA, nB, sh)
    for _ in range(2):
        if len(M) >= 2:
            off = np.median([np.subtract(nB[j]['centroid'], nA[i]['centroid']) for i, j, _ in M], 0)
            if np.linalg.norm(off - sh) < 30: sh = off
        M = match(nA, nB, sh)
    return M, sh


def bin_of(v, edges): return int(np.searchsorted(edges, v))


def calibrate(records, alpha=ALPHA):
    """records: matched nodule pairs from same-day repeats [{patient, v1, v2, d1, d2}]. Returns per-bin thresholds.
    Bins are merged (from the small end) until each holds enough nodules for a finite conformal quantile."""
    need = math.ceil((1 - alpha) / alpha)            # n >= this makes ceil((n+1)(1-alpha)) <= n
    edges = list(BINS)
    while True:
        groups = [[r for r in records if bin_of((r['v1'] + r['v2']) / 2, edges) == b] for b in range(len(edges) + 1)]
        small = [b for b, g in enumerate(groups) if len(g) < need]
        if not small or not edges: break
        b = small[0]; edges.pop(min(b, len(edges) - 1))
    bins = []
    for b, g in enumerate(groups):
        s = np.sort([abs(math.log(r['v2'] / r['v1'])) for r in g]); n = len(s)
        k = math.ceil((n + 1) * (1 - alpha))
        q = float(s[k - 1]) if n and k <= n else float('inf')
        lo = 0 if b == 0 else edges[b - 1]; hi = edges[b] if b < len(edges) else None
        bins.append(dict(lo_mm3=lo, hi_mm3=hi, n=n, patients=len({r['patient'] for r in g}), q_log=round(q, 4),
                         q_pct=round(100 * (math.exp(q) - 1), 1) if q < float('inf') else None))
    return dict(alpha=alpha, edges=edges, bins=bins)


def threshold(cal, v):
    b = cal['bins'][bin_of(v, cal['edges'])]; return b['q_log'], b


def verdict(cal, n1, n2):
    """Certified-change verdict for one matched nodule."""
    v1, v2 = n1['vol_mm3'], n2['vol_mm3']; s = math.log(v2 / v1); q, b = threshold(cal, (v1 + v2) / 2)
    out = dict(v1=v1, v2=v2, change_pct=round(100 * (v2 / v1 - 1), 1), q_pct=b['q_pct'], bin_n=b['n'],
               d1=n1['d_mean'], d2=n2['d_mean'], dd=round(n2['d_mean'] - n1['d_mean'], 2))
    out['call'] = 'grew' if s > q else 'shrank' if s < -q else 'within_noise'
    # approximate interval for the true change (assumes the same noise when the nodule did change)
    out['true_change_pct'] = None if not math.isfinite(q) else [round(100 * (math.exp(s - q) - 1), 1), round(100 * (math.exp(s + q) - 1), 1)]
    out['rads2022_growth'] = bool(out['dd'] > 1.5); out['rads2026_growth'] = bool(out['dd'] >= 2.0)
    return out


def lopo(records, alpha=ALPHA):
    """Leave-one-patient-out: calibrate without patient p, then count how often p's (truly unchanged) nodules are flagged.
    Also counts the diameter rules on the same unchanged nodules, which is the comparison that matters clinically."""
    pats = sorted({r['patient'] for r in records}); flags = rule22 = rule26 = tot = 0; per = []
    for p in pats:
        cal = calibrate([r for r in records if r['patient'] != p], alpha)
        mine = [r for r in records if r['patient'] == p]
        f = 0
        for r in mine:
            q, _ = threshold(cal, (r['v1'] + r['v2']) / 2); f += abs(math.log(r['v2'] / r['v1'])) > q
            rule22 += abs(r['d2'] - r['d1']) > 1.5; rule26 += abs(r['d2'] - r['d1']) >= 2.0
        flags += f; tot += len(mine); per.append(dict(patient=p, n=len(mine), flagged=int(f)))
    wilson = lambda k, n: [round(100 * x, 1) for x in _wilson(k, n)]
    # One-sided "grew" calls, averaged over both scan orders (which scan is "first" in a same-day pair is arbitrary):
    # a change beyond a two-sided threshold counts as a false "grew" in exactly one of the two orders, so rate = count/(2n).
    g = lambda k: dict(pct=round(100 * k / max(2 * tot, 1), 1), ci=wilson(k, 2 * tot))
    return dict(nodules=tot, patients=len(pats),
                certified_any_change_pct=round(100 * flags / max(tot, 1), 1), certified_any_change_ci=wilson(flags, tot),
                false_grew=dict(certified=g(flags), rads2022=g(rule22), rads2026=g(rule26)),
                note='All nodules here are unchanged (same-day repeat scans), so every "grew" call is false.', per_patient=per)


def _wilson(k, n, z=1.96):
    if n == 0: return (0.0, 1.0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))
