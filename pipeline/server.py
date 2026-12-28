#!/usr/bin/env python3
"""Living body atlas server: upload a CT, get it back in 3D. For a lab GPU machine.

    pip install fastapi uvicorn python-multipart
    ATLAS_TOKEN=<long random string> python3 server.py --app /path/to/app --data /path/to/jobs [--host 127.0.0.1 --port 8000]

Serves the atlas itself (same origin, so the browser needs no cross-site access) plus a small job API:
  POST /api/jobs            multipart file (.nii, .nii.gz or a .zip of DICOM), optional fields: fast=1, meta (JSON)
  GET  /api/jobs            this server's jobs (id, state, step, updated)
  GET  /api/jobs/{id}       status.json of one job (steps, log tail, error)
  GET  /api/jobs/{id}/files/{name}   the finished package files
  DELETE /api/jobs/{id}     remove a job and all its files
One job runs at a time (the GPU is the bottleneck); the rest queue. Every request needs the token, as an
"Authorization: Bearer <token>" header or, for the atlas page, ?token=<token> once (it is then kept in a cookie).

PRIVACY: this runs scans through models on this machine only; nothing is sent elsewhere. It is meant for de-identified
research scans. Do not upload identifiable patient data unless your institution has approved this machine for it.
Bind to 127.0.0.1 and reach it through SSH port forwarding (ssh -L 8000:localhost:8000 labserver) unless your IT
team has put it behind proper authentication and TLS.
"""
import argparse, json, os, queue, secrets, shutil, subprocess, sys, threading, time, uuid
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
import uvicorn

ap = argparse.ArgumentParser(); ap.add_argument('--app', required=True); ap.add_argument('--data', required=True)
ap.add_argument('--host', default='127.0.0.1'); ap.add_argument('--port', type=int, default=8000)
ap.add_argument('--keep-hours', type=float, default=72, help='delete finished jobs after this long')
ap.add_argument('--max-mb', type=int, default=2048)
ap.add_argument('--device', default='gpu', choices=['gpu', 'cpu']); ap.add_argument('--skip-phase', action='store_true', help='skip the contrast-phase model (slow without a GPU)')
A = ap.parse_args()
TOKEN = os.environ.get('ATLAS_TOKEN') or sys.exit('set ATLAS_TOKEN to a long random string first')
HERE = os.path.dirname(os.path.abspath(__file__)); os.makedirs(A.data, exist_ok=True)
Q = queue.Queue(); app = FastAPI(docs_url=None, redoc_url=None)


def auth(req: Request):
    h = req.headers.get('authorization', ''); c = req.cookies.get('atlas_token', ''); q = req.query_params.get('token', '')
    if not any(secrets.compare_digest(x, TOKEN) for x in (h.removeprefix('Bearer '), c, q) if x):
        raise HTTPException(401, 'token required')


def jdir(jid):
    if not all(ch.isalnum() or ch == '-' for ch in jid): raise HTTPException(400, 'bad id')
    d = os.path.join(A.data, jid)
    if not os.path.isdir(d): raise HTTPException(404, 'no such job')
    return d


def worker():
    """One GPU job at a time: run scan2atlas into the job folder; its status.json is the progress record."""
    while True:
        jid, scan, fast, meta = Q.get(); d = os.path.join(A.data, jid)
        cmd = [sys.executable, os.path.join(HERE, 'scan2atlas.py'), scan, d, '--id', 'case', '--device', A.device] + (['--skip-phase'] if A.skip_phase else [])
        if fast: cmd.append('--fast')
        if meta: cmd += ['--meta', meta]
        with open(os.path.join(d, 'run.log'), 'w') as log: subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        try: os.remove(scan)                 # the uploaded file is not kept once processed
        except OSError: pass


def janitor():
    while True:
        now = time.time()
        for j in os.listdir(A.data):
            f = os.path.join(A.data, j, 'case', 'status.json')
            if os.path.exists(f) and now - os.path.getmtime(f) > A.keep_hours * 3600: shutil.rmtree(os.path.join(A.data, j), ignore_errors=True)
        time.sleep(600)


@app.middleware('http')
async def gate(req: Request, call_next):
    try: auth(req)
    except HTTPException as e: return JSONResponse({'error': e.detail}, status_code=e.status_code)
    r = await call_next(req)
    if req.query_params.get('token'): r.set_cookie('atlas_token', TOKEN, httponly=True, samesite='strict')
    r.headers['Cache-Control'] = 'no-store'; r.headers['X-Content-Type-Options'] = 'nosniff'
    return r


@app.post('/api/jobs')
async def create(file: UploadFile = File(...), fast: str = Form('0'), meta: str = Form('')):
    name = os.path.basename(file.filename or 'scan')
    if not name.lower().endswith(('.nii', '.nii.gz', '.zip')): raise HTTPException(400, 'send a .nii, .nii.gz or a .zip of DICOM files')
    jid = time.strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:6]; d = os.path.join(A.data, jid); os.makedirs(d)
    dst = os.path.join(d, 'upload' + ('.nii.gz' if name.lower().endswith('.nii.gz') else os.path.splitext(name)[1].lower()))
    size = 0
    with open(dst, 'wb') as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > A.max_mb << 20: f.close(); shutil.rmtree(d); raise HTTPException(413, f'larger than {A.max_mb} MB')
            f.write(chunk)
    mf = ''
    if meta:
        try: m = json.loads(meta); assert isinstance(m, dict)
        except Exception: raise HTTPException(400, 'meta must be a JSON object')
        mf = os.path.join(d, 'meta.json'); json.dump({k: str(v)[:200] for k, v in m.items()}, open(mf, 'w'))
    os.makedirs(os.path.join(d, 'case'), exist_ok=True)
    json.dump(dict(id='case', state='queued', steps={}, log=[], position=Q.qsize() + 1), open(os.path.join(d, 'case', 'status.json'), 'w'))
    Q.put((jid, dst, fast == '1', mf)); return {'id': jid, 'queued_behind': Q.qsize() - 1}


@app.get('/api/jobs')
def jobs():
    out = []
    for j in sorted(os.listdir(A.data), reverse=True):
        f = os.path.join(A.data, j, 'case', 'status.json')
        if os.path.exists(f):
            s = json.load(open(f)); out.append(dict(id=j, state=s.get('state'), step=s.get('step'), updated=s.get('updated')))
    return out


@app.get('/api/jobs/{jid}')
def status(jid: str):
    return json.load(open(os.path.join(jdir(jid), 'case', 'status.json')))


@app.get('/api/jobs/{jid}/files/{name}')
def files(jid: str, name: str):
    d = jdir(jid); name = os.path.basename(name)
    if not (name.startswith('patient_') and name.endswith('.json')) and name != 'cases.json': raise HTTPException(404, 'not a package file')
    f = os.path.join(d, name)
    if not os.path.exists(f): raise HTTPException(404, 'not ready')
    return FileResponse(f, media_type='application/json')


@app.delete('/api/jobs/{jid}')
def delete(jid: str):
    shutil.rmtree(jdir(jid)); return {'deleted': jid}


@app.get('/')
def root(): return RedirectResponse('/index.html')


@app.get('/{path:path}')
def static(path: str):
    f = os.path.realpath(os.path.join(A.app, path)); root_ = os.path.realpath(A.app)
    if not f.startswith(root_ + os.sep) or not os.path.isfile(f): raise HTTPException(404)
    return FileResponse(f)


threading.Thread(target=worker, daemon=True).start(); threading.Thread(target=janitor, daemon=True).start()
if __name__ == '__main__':
    print(f'atlas on http://{A.host}:{A.port}/?token=...  (jobs in {A.data})'); uvicorn.run(app, host=A.host, port=A.port, log_level='warning')
