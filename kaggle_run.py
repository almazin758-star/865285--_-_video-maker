"""Runs the whole film on Kaggle's free GPU. Started from the notebook cell.
Env: STORY (text, or the word TEST for a 2-clip test), MINUTES.
"""
import os, shutil, subprocess, sys, time
from pathlib import Path

WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else ("/content" if os.path.isdir("/content") else os.getcwd())
os.environ.setdefault("VIDEO_BACKEND", "local")
os.environ.setdefault("BACKENDS", "local,hf")      # your GPU first, free Hugging Face next
os.environ.setdefault("CONCURRENCY", "1")
os.environ.setdefault("SHOT_SECONDS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PROJECTS_DIR", WORK + "/projects")
os.environ.setdefault("NARRATION", "1")

try:  # Kaggle "Secrets"
    from kaggle_secrets import UserSecretsClient
    for k in ("GEMINI_API_KEY", "HF_TOKEN"):
        try:
            os.environ.setdefault(k, UserSecretsClient().get_secret(k))
        except Exception:
            pass
except Exception:
    pass
try:  # Google Colab "Secrets"
    from google.colab import userdata
    for k_ in ("GEMINI_API_KEY", "HF_TOKEN"):
        try:
            os.environ.setdefault(k_, userdata.get(k_))
        except Exception:
            pass
except Exception:
    pass

if not (shutil.which("ffmpeg") and shutil.which("ffprobe") and os.path.exists("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")):
    subprocess.run("apt-get update -qq && apt-get install -y -qq ffmpeg fonts-dejavu-core", shell=True)
if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
    sys.exit("ffmpeg is missing and could not be installed.")

story = os.environ.get("STORY", "").strip()
minutes = float(os.environ.get("MINUTES", "10"))
t0 = time.time()

import video
from config import SHOT_SECONDS

if story.upper() == "TEST":
    for i in range(2):
        s = time.time()
        out = Path(f"{WORK}/test{i + 1}.mp4")
        video.generate("A woman in a simple blue sari walks through a rainy Dhaka street at dusk, "
                       "warm shop lights, camera follows from behind, realistic cinematic", None, out)
        print(f"test clip {i + 1} done in {(time.time() - s) / 60:.1f} minutes -> {out}", flush=True)
    sys.exit(0)

import pipeline

# continue an earlier run if its output was attached to this notebook as input
if not any(pipeline.ROOT.glob("*/state.json")) if pipeline.ROOT.exists() else True:
    for old in Path("/kaggle/input").glob("*/projects"):
        shutil.copytree(old, pipeline.ROOT, dirs_exist_ok=True)
pipeline.load_all()
todo = [s for s in pipeline.JOBS.values() if s["status"] != "done" and s.get("plan", {}).get("scenes")]
if todo:
    pid = sorted(todo, key=lambda s: s["id"])[-1]["id"]
    print("Continuing earlier film", pid, flush=True)
else:
    if not story:
        sys.exit("Write your story in the STORY variable.")
    pid = pipeline.new_project(story, minutes)
    while pipeline.JOBS[pid]["status"] == "planning":
        time.sleep(3)
    st = pipeline.JOBS[pid]
    print(st["message"], flush=True)
    if st["status"] != "planned":
        sys.exit("Planning failed.")

pipeline.start(pid)
last = ""
while True:
    time.sleep(60)
    j = pipeline.summary(pipeline.JOBS[pid])
    line = f"{j['status']}: {j['done']}/{j['total']} clips - {j['message']}"
    if line != last:
        print(time.strftime("%H:%M"), line, flush=True)
        last = line
    if j["status"] in ("done", "paused", "error"):
        break
    if time.time() - t0 > 11.3 * 3600:
        print("Session time is almost over. Stopping so your clips are saved. Run again to continue.", flush=True)
        break

st = pipeline.JOBS[pid]
if st["status"] == "done":
    shutil.copy(st["output"], WORK + "/movie.mp4")
    print("FINISHED. Download movie.mp4 from the Output tab (also saved in your private Hugging Face dataset).", flush=True)
else:
    print("Not finished. Last error:", pipeline.summary(st)["last_error"], flush=True)
    print("To continue: just run this notebook again (Kaggle or Colab). It picks up from the saved progress.", flush=True)
import sync
sync.push(pipeline.ROOT)
os._exit(0)
