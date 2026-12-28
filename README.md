# Self-Auditing CT Review Atlas

A browser-based 3D CT viewer that checks its own AI. Two segmentation models (TotalSegmentator and CADS) label every organ in a CT scan, the results are mapped onto a 3D body, and a voxel-level map shows where the models disagree, so likely errors are flagged for a person to review instead of being trusted blindly.

- **3D viewer** (JavaScript, WebGL2): click an organ to open its CT slices and the disagreement map.
- **Pipeline** (Python, PyTorch): one CT in (NIfTI, DICOM folder or DICOM .zip), one review package out.
- **Self-audit checks**: model-failure, vertebra-numbering and outline-topology checks, ranked into a review queue.
- **Upload server** (FastAPI): runs one job at a time on a GPU machine.
- **Validation**: tests whether two-model disagreement predicts real segmentation errors.

Research and portfolio code. Not for clinical use. Use de-identified or public scans only.

Reference anatomy: BodyParts3D, licensed under CC BY 4.0 (attribution shown in the app).

## What is here

| Folder / file | What it does |
|---|---|
| `app/index.html` | The atlas: reference body, patient mode, slices, two-model agreement, **Review first** queue, **screening with verdict stress test**, scan coverage planes, **Open a package from this computer**, **Upload a CT** (when served by `server.py`) |
| `app/followup.html` | **Certified nodule follow-up**: did a lung nodule really change? Reads `tracker.json` |
| `pipeline/scan2atlas.py` | One CT in (NIfTI, DICOM folder or DICOM .zip), one patient package out. Checks, TotalSegmentator, contrast phase, CADS, packaging. Resumable; writes `status.json` |
| `pipeline/export_patient.py` | Meshes, slices, agreement, model-failure and numbering checks, screening, alignment to the reference body |
| `pipeline/screen.py` | Opportunistic screening (L1 bone density, liver fat, infrarenal aorta, L3 muscle), computed inside both models' outlines, with cited cut-offs, decision margin and stability |
| `pipeline/compare.py`, `cohort.py`, `batch_build.py`, `rescreen.py` | Agreement metrics, cross-patient ranges, batch builds, screening-only refresh |
| `pipeline/server.py` | Upload server for a GPU machine: serves the atlas and runs one job at a time |
| `tracker/track.py` | Nodule measurement, alignment, matching, Mondrian split-conformal calibration, leave-one-patient-out check, Lung-RADS 2022/2026 comparison |
| `tracker/build_tracker.py` | Turns the GPU run (`codex_rider.py` output) into `app/tracker.json` |
| `tracker/codex_rider.py` | GPU job: lung nodules + anatomy on all RIDER Lung CT series |
| `validate/validate.py` | Does two-model disagreement predict real errors? (needs reference labels) |

## Run the upload server on the lab GPU machine

```bash
pip install TotalSegmentator xgboost dicom2nifti pydicom nibabel scikit-image scipy fastapi uvicorn python-multipart
# CADS: clone it and install it into its own environment, then
export CADS_HOME=~/CADS CADS_PYTHON=~/cadsenv/bin/python
export ATLAS_TOKEN=$(python3 -c "import secrets;print(secrets.token_urlsafe(32))"); echo $ATLAS_TOKEN
python3 pipeline/server.py --app app --data ~/atlas_jobs --host 127.0.0.1 --port 8000
```

From your laptop: `ssh -L 8000:localhost:8000 <labserver>`, then open `http://localhost:8000/?token=<ATLAS_TOKEN>` once (the token is then kept in a cookie). Press **Upload a CT**.

- **Privacy.** Everything runs on that machine and nothing is sent elsewhere. Use **de-identified** scans unless your institution has approved this machine for patient data. Uploads are deleted after processing, and jobs after 72 hours (`--keep-hours`).
- **Don't expose it publicly.** Keep `--host 127.0.0.1` and use the SSH tunnel unless IT has put proper authentication and TLS in front.

## Run the pipeline without the server

```bash
python3 pipeline/scan2atlas.py scan.nii.gz out/ --id mycase            # full: TotalSegmentator + phase + CADS (GPU)
python3 pipeline/scan2atlas.py dicom_folder/ out/ --fast                # about a minute; no second opinion
```

Open `out/patient_mycase.json` together with `out/patient_mycase_grid.json` using **Open a package from this computer** in the atlas.

## Build the nodule follow-up data

```bash
python3 tracker/codex_rider.py RIDER_NODULES            # GPU, about 1 min per series
python3 tracker/build_tracker.py RIDER_NODULES app/tracker.json
```

## What the guarantees mean

- **Follow-up.** If a nodule did not change, it is flagged as changed at most 10% of the time. That rate is averaged over nodules and scans like the calibration set (same-protocol, same-day repeat chest CT). It is not a per-patient promise. Nodules from one patient are correlated, which is why the leave-one-patient-out rate is reported next to it. The "true change" range additionally assumes the noise is the same when a nodule does change.
- **Screening.** The cut-offs are copied from cited studies and are screening flags only. "Stable across outlines" means the verdict does not change when the other model's outline is used. It says nothing about calibration or scanner effects.
- **Agreement.** Agreement between the two models is not accuracy. Whether disagreement predicts real errors is what `validate.py` tests.
