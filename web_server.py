"""Flask/Waitress local web server for mobile and LAN video watermarking."""

from __future__ import annotations

import io
import json
import os
import secrets
import shutil
import tempfile
import threading
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any

import torch
from flask import Flask, Response, jsonify, redirect, request, send_file, session
from waitress import serve

from src.config import DEVICE, MODEL_PATH, PROFILES, VIDEO_EXTENSIONS
from src.gpu_pipeline import apply_watermark, init_upscale_model, upscale_and_watermark
from watermark_studio import get_next_output_index

# ============================ SETTINGS ============================
PIN: str = "1234"  # Leave empty ("") to disable PIN login.
PORT: int = 8000
WEB_QUALITIES: dict[str, int | None] = {"original": None, "720p": 720, "1080p": 1080}
# ==================================================================

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)

JOBS: dict[str, dict[str, Any]] = {}
GPU_LOCK = threading.Lock()

INDEX_HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Watermark AI Studio</title><style>
body{font-family:-apple-system,sans-serif;background:#111;color:#eee;padding:18px;max-width:460px;margin:auto}
h2{font-size:15px;color:#aaa;margin:18px 0 8px}
.opc{display:flex;gap:10px} .opc button{flex:1;padding:14px 6px;border-radius:12px;border:2px solid #444;background:#1c1c1c;color:#eee;font-size:15px}
.opc button.on{border-color:#2e7d32;background:#1f3a22}
input[type=file]{width:100%;padding:14px;border:2px dashed #555;border-radius:12px;background:#1c1c1c;color:#eee;box-sizing:border-box}
#btn{width:100%;padding:16px;margin-top:20px;border:0;border-radius:12px;background:#2e7d32;color:#fff;font-size:17px;font-weight:600}
#btn:disabled{background:#444}
progress{width:100%;height:14px;margin-top:16px} #msg{margin-top:8px;color:#bbb;min-height:20px}
a.f{display:block;padding:14px;margin-top:8px;background:#1c1c1c;border-radius:10px;color:#8ecbff;text-decoration:none;word-break:break-word}
.err{color:#ff8a80;margin-top:8px}
</style></head><body>
<h1>Watermark AI Studio</h1>
<h2>1. Page</h2><div class="opc" id="pags"></div>
<h2>2. Quality</h2><div class="opc" id="cals"></div>
<h2>3. Videos</h2><input type="file" id="f" accept="video/*" multiple>
<button id="btn" onclick="upload()">Process</button>
<progress id="bar" value="0" max="100"></progress><div id="msg"></div>
<div id="res"></div>
<script>
const $=id=>document.getElementById(id);
const PAGES=__PAGES__, QUALITIES=__QUALITIES__;
let page=PAGES.includes(localStorage.page)?localStorage.page:PAGES[0];
let quality=QUALITIES.includes(localStorage.quality)?localStorage.quality:QUALITIES[0];
function renderButtons(id,list,getCurr,setCurr){ $(id).innerHTML=''; list.forEach(p=>{const b=document.createElement('button');b.textContent=p;
  b.className=p===getCurr()?'on':'';b.onclick=()=>{setCurr(p);draw()};$(id).appendChild(b)}) }
function draw(){
  renderButtons('pags',PAGES,()=>page,p=>{page=p;localStorage.page=p});
  renderButtons('cals',QUALITIES,()=>quality,p=>{quality=p;localStorage.quality=p});
}
draw();
function upload(){
  const files=$('f').files; if(!files.length){alert('Select at least one video');return}
  const fd=new FormData(); fd.append('page',page); fd.append('quality',quality); for(const f of files) fd.append('videos',f);
  const x=new XMLHttpRequest(); x.open('POST','/api/upload'); $('btn').disabled=true; $('res').innerHTML='';
  x.upload.onprogress=e=>{if(e.lengthComputable){const p=Math.round(e.loaded/e.total*100);$('bar').value=p;$('msg').textContent='Uploading... '+p+'%'}};
  x.onload=()=>{ if(x.status==200){const j=JSON.parse(x.responseText);localStorage.job=j.job;poll(j.job)}
    else{$('msg').textContent='';$('res').innerHTML='<div class="err">'+x.responseText+'</div>';$('btn').disabled=false} };
  x.onerror=()=>{$('msg').textContent='Connection failed';$('btn').disabled=false};
  x.send(fd);
}
function renderResults(job,s){
  let h=''; s.files.forEach((n,i)=>{h+='<a class="f" href="/api/file/'+job+'/'+i+'">⬇ '+n+'</a>'});
  if(s.done&&s.files.length>1) h+='<a class="f" href="/api/zip/'+job+'">⬇ Download all (ZIP)</a>';
  s.errors.forEach(e=>{h+='<div class="err">Failed to process: '+e+'</div>'});
  $('res').innerHTML=h;
}
async function poll(job){
  $('btn').disabled=true;
  while(true){
    const r=await fetch('/api/status/'+job);
    if(r.status!=200){localStorage.removeItem('job');$('btn').disabled=false;return}
    const s=await r.json();
    $('bar').value=s.total?s.completed/s.total*100:0;
    $('msg').textContent=s.done?('Done: '+s.files.length+' of '+s.total+' video(s)'):(s.phase||'Processing...');
    renderResults(job,s);
    if(s.done){$('btn').disabled=false;return}
    await new Promise(r=>setTimeout(r,2000));
  }
}
if(localStorage.job) poll(localStorage.job);
</script></body></html>"""

LOGIN_HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{font-family:-apple-system,sans-serif;background:#111;color:#eee;padding:30px;max-width:360px;margin:auto}
input,button{width:100%;padding:14px;margin-top:12px;border-radius:10px;border:0;font-size:17px;box-sizing:border-box}
button{background:#2e7d32;color:#fff}</style></head><body><h2>Watermark AI Studio</h2>
<form method="post"><input type="password" name="pin" placeholder="PIN" autofocus><button>Sign In</button></form>__MSG__</body></html>"""


@app.before_request
def require_auth() -> Any:
    if not PIN or request.endpoint == "login":
        return None
    if request.path.startswith("/api/shortcut"):
        if request.values.get("pin") == PIN:
            return None
        return "Invalid PIN", 401
    if not session.get("ok"):
        return redirect("/login") if request.method == "GET" else ("Unauthorized", 401)
    return None


@app.after_request
def log_request(resp: Response) -> Response:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {request.method} {request.path} -> {resp.status_code}", flush=True)
    return resp


@app.route("/login", methods=["GET", "POST"])
def login() -> Any:
    if request.method == "POST":
        if request.form.get("pin") == PIN:
            session["ok"] = True
            session.permanent = True
            return redirect("/")
        return LOGIN_HTML.replace("__MSG__", "<p style='color:#ff8a80'>Invalid PIN</p>")
    return LOGIN_HTML.replace("__MSG__", "")


@app.route("/")
def index() -> Response:
    html = INDEX_HTML.replace("__PAGES__", json.dumps(list(PROFILES))).replace("__QUALITIES__", json.dumps(list(WEB_QUALITIES)))
    return Response(html, mimetype="text/html")


def _run_web_job(job_id: str, page: str, quality: str, temp_files: list[str], temp_dir: str) -> None:
    job = JOBS[job_id]
    profile = PROFILES[page]
    prefix = profile["prefix"]
    target_width = WEB_QUALITIES[quality]
    total_videos = len(temp_files)
    try:
        job["phase"] = "Queued..."
        with GPU_LOCK:
            dest_dir = os.path.join(profile["dest"], datetime.now().strftime("%d%m%Y"))
            os.makedirs(dest_dir, exist_ok=True)

            n = get_next_output_index(dest_dir, prefix)
            tasks = []
            for idx, in_path in enumerate(temp_files):
                out_path = os.path.join(dest_dir, f"{prefix}{n}.mp4")
                while os.path.exists(out_path):
                    n += 1
                    out_path = os.path.join(dest_dir, f"{prefix}{n}.mp4")
                tasks.append({"idx": idx, "input": in_path, "output": out_path, "number": n})
                n += 1

            results: list[str | None] = [None] * total_videos
            errors: list[str] = []
            job_lock = threading.Lock()

            def worker(t: dict[str, Any]) -> bool:
                idx = t["idx"]
                in_path = t["input"]
                out_path = t["output"]
                with job_lock:
                    job["phase"] = (
                        f"Upscaling to {quality} & watermarking (#{t['number']})..."
                        if target_width
                        else f"Watermarking (#{t['number']})..."
                    )
                try:
                    if target_width:
                        ok = upscale_and_watermark(in_path, out_path, profile, target_width)
                    else:
                        ok = apply_watermark(in_path, out_path, profile)
                except Exception as exc:
                    print(f"Error processing {in_path}: {exc}", flush=True)
                    ok = False

                with job_lock:
                    if ok and os.path.exists(out_path):
                        results[idx] = out_path
                    else:
                        errors.append(os.path.basename(in_path))
                        if os.path.exists(out_path):
                            try:
                                os.remove(out_path)
                            except Exception:
                                pass
                    job["completed"] += 1
                    job["phase"] = f"Processed {job['completed']} of {total_videos} video(s)..."
                return ok

            num_workers = 2 if total_videos >= 2 else 1
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Starting job {job_id}: {total_videos} video(s) ({num_workers} GPU workers)", flush=True)
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                futures = [executor.submit(worker, t) for t in tasks]
                for f in as_completed(futures):
                    _ = f.result()

            for r in results:
                if r is not None:
                    job["paths"].append(r)
                    job["files"].append(os.path.basename(r))
            job["errors"].extend(errors)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        job["done"] = True
        job["event"].set()
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Job {job_id} finished: {len(job['files'])} ok, {len(job['errors'])} errors", flush=True)


def create_job(page: str, quality: str, files: list[Any]) -> tuple[str | None, str | None]:
    """Save uploaded videos and spawn a background GPU processing job."""
    if page not in PROFILES:
        return None, "Invalid page"
    if quality not in WEB_QUALITIES:
        return None, "Invalid quality"
    if not files:
        return None, "No video files received"
    if not os.path.isfile(PROFILES[page]["logo"]):
        return None, f"Logo not found for {page}"
    if WEB_QUALITIES[quality] and not os.path.isfile(MODEL_PATH):
        return None, "AI model missing (check MODEL_PATH) or choose 'original' quality"

    temp_dir = tempfile.mkdtemp(prefix="wm_")
    temp_files = []
    for i, f in enumerate(files):
        ext = os.path.splitext(f.filename or "")[1].lower()
        if ext not in VIDEO_EXTENSIONS:
            ext = ".mp4"
        path = os.path.join(temp_dir, f"video_{i + 1}{ext}")
        f.save(path)
        temp_files.append(path)

    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {
        "total": len(temp_files),
        "completed": 0,
        "files": [],
        "paths": [],
        "errors": [],
        "done": False,
        "phase": "Queued...",
        "event": threading.Event(),
    }
    threading.Thread(target=_run_web_job, args=(job_id, page, quality, temp_files, temp_dir), daemon=True).start()
    return job_id, None


@app.route("/api/upload", methods=["POST"])
def upload() -> Any:
    job_id, error = create_job(request.form.get("page", ""), request.form.get("quality", "original"), request.files.getlist("videos"))
    if error:
        return error, 400
    return jsonify(job=job_id)


@app.route("/api/status/<job_id>")
def job_status(job_id: str) -> Any:
    job = JOBS.get(job_id)
    if not job:
        return "Not found", 404
    return jsonify({k: v for k, v in job.items() if k not in ("paths", "event")})


@app.route("/api/file/<job_id>/<int:idx>")
def download_file(job_id: str, idx: int) -> Any:
    job = JOBS.get(job_id)
    if not job or idx >= len(job["paths"]):
        return "Not found", 404
    path = job["paths"][idx]
    return send_file(path, as_attachment=True, download_name=os.path.basename(path), mimetype="video/mp4")


@app.route("/api/zip/<job_id>")
def download_zip(job_id: str) -> Any:
    job = JOBS.get(job_id)
    if not job or not job["paths"]:
        return "Not found", 404
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for path in job["paths"]:
            z.write(path, os.path.basename(path))
    buf.seek(0)
    return send_file(buf, as_attachment=True, download_name="watermarked_videos.zip", mimetype="application/zip")


@app.route("/api/shortcut/upload", methods=["POST"])
def shortcut_upload() -> Any:
    job_id, error = create_job(
        request.form.get("page", "").strip(),
        request.form.get("quality", "original").strip(),
        request.files.getlist("videos"),
    )
    if error:
        return error, 400
    return Response(job_id, mimetype="text/plain")


@app.route("/api/shortcut/wait/<job_id>")
def shortcut_wait(job_id: str) -> Any:
    """Wait up to 45s and return 'ready', 'error', or 'working'."""
    job = JOBS.get(job_id)
    if not job:
        return "error", 404
    job["event"].wait(45)
    if not job["done"]:
        return Response("working", mimetype="text/plain")
    return Response("ready" if job["paths"] else "error", mimetype="text/plain")


@app.route("/api/shortcut/video/<job_id>")
def shortcut_video(job_id: str) -> Any:
    job = JOBS.get(job_id)
    if not job or not job["paths"]:
        return "Not found", 404
    path = job["paths"][0]
    return send_file(path, as_attachment=True, download_name=os.path.basename(path), mimetype="video/mp4")


if __name__ == "__main__":
    init_upscale_model()
    print(f"Web server listening on port {PORT}. Keep this window open.")
    serve(app, host="0.0.0.0", port=PORT, threads=8, max_request_body_size=8 * 1024 ** 3)
