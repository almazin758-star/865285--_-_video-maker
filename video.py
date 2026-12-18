import base64, json, os, shutil, subprocess, time
import requests
from config import *


def generate(prompt, image_path, out_path):
    """Make one clip at out_path. image_path = first frame to continue from (or None)."""
    if VIDEO_BACKEND == "mock":
        return _mock(prompt, image_path, out_path)
    if VIDEO_BACKEND == "hf":
        return _hf(prompt, image_path, out_path)
    if VIDEO_BACKEND == "fal":
        return _fal(prompt, image_path, out_path)
    raise RuntimeError("Unknown VIDEO_BACKEND " + VIDEO_BACKEND)


def _fal(prompt, image_path, out_path):
    key = os.environ["FAL_KEY"]
    head = {"Authorization": f"Key {key}", "Content-Type": "application/json"}
    body = {"prompt": prompt, "duration": f"{SHOT_SECONDS}s", "aspect_ratio": "16:9",
            "resolution": "720p", "generate_audio": False}
    if image_path:
        b64 = base64.b64encode(open(image_path, "rb").read()).decode()
        body["image_url"] = "data:image/jpeg;base64," + b64
    if FAL_EXTRA_JSON:
        body.update(json.loads(FAL_EXTRA_JSON))
    model = FAL_I2V if image_path else FAL_T2V
    r = requests.post(f"https://queue.fal.run/{model}", headers=head, json=body, timeout=180)
    if r.status_code >= 400:
        raise RuntimeError(f"fal submit {r.status_code}: {r.text[:300]}")
    job = r.json()
    status_url, response_url = job["status_url"], job["response_url"]
    deadline = time.time() + 20 * 60
    while time.time() < deadline:
        time.sleep(6)
        s = requests.get(status_url, headers=head, timeout=60)
        if s.status_code < 400 and s.json().get("status") == "COMPLETED":
            break
    else:
        raise RuntimeError("fal timed out")
    res = requests.get(response_url, headers=head, timeout=60)
    data = res.json()
    if res.status_code >= 400 or "video" not in data:
        raise RuntimeError(f"fal failed: {res.text[:300]}")
    clip = requests.get(data["video"]["url"], timeout=300)
    clip.raise_for_status()
    open(out_path, "wb").write(clip.content)


def _mock(prompt, image_path, out_path):
    time.sleep(0.2)
    inp = ["-loop", "1", "-i", image_path, "-t", str(SHOT_SECONDS)] if image_path else \
          ["-f", "lavfi", "-i", f"color=c=0x2d4a3e:s={W}x{H}:r={FPS}:d={SHOT_SECONDS}"]
    vf = f"scale={W}:{H},fps={FPS},drawtext=fontfile={FONT}:text='{prompt[:30]}':fontsize=48:fontcolor=white:x=40:y=40,format=yuv420p"
    p = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inp, "-vf", vf,
                        "-c:v", "libx264", "-preset", "ultrafast", "-an", out_path],
                       capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-300:])


def _hf(prompt, image_path, out_path):
    """Free: uses a public Hugging Face Space (ZeroGPU). Limited by your free daily quota."""
    from gradio_client import Client, handle_file
    token = os.environ.get("HF_TOKEN")
    try:
        client = Client(HF_SPACE, token=token)
    except TypeError:
        client = Client(HF_SPACE, hf_token=token)
    kwargs = {"prompt": prompt, "duration": float(SHOT_SECONDS), "enhance_prompt": True}
    if image_path:
        kwargs["input_image"] = handle_file(image_path)
    res = client.predict(api_name="/generate_video", **kwargs)
    clip = res[0] if isinstance(res, (list, tuple)) else res
    if isinstance(clip, dict):
        clip = clip.get("video") or clip.get("path")
    shutil.copy(clip, out_path)
