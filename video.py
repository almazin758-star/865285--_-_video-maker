import os, re, shutil, subprocess, threading, time
import requests
from config import *


WAITING = ""                 # shown in the app while every GPU source is waiting for its quota
_cool = {}                   # backend -> time when it may be tried again
QUOTA_WORDS = ("quota", "exceeded", "too many requests", "429", "rate limit", "zerogpu",
               "insufficient", "credit", "balance", "payment", "queue is full", "no gpu")
RECHECK_SECONDS = 30 * 60    # how often a "better" source is tried again after it ran out


def _usable(b):
    if b == "hf":
        return bool(os.environ.get("HF_TOKEN"))
    if b == "local":
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False
    return True              # mock


def _cooldown_from(msg):
    """Hugging Face says 'Try again in 0:12:34'. Use it if present, else re-check soon."""
    m = re.search(r"in (\d+):(\d{2}):(\d{2})", msg)
    if m:
        return int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) + 30
    return RECHECK_SECONDS


def generate(prompt, image_path, out_path):
    """Make one clip at out_path. Tries your GPU sources best-first (BACKENDS order).
    When one runs out of quota it is skipped until it resets, then used again first."""
    global WAITING
    order = [b.strip() for b in (BACKENDS or VIDEO_BACKEND).split(",") if b.strip()]
    runners = {"hf": _hf, "local": _local, "mock": _mock}
    errors = []
    while True:
        tried, hard = False, False
        for b in order:
            if b not in runners or not _usable(b) or _cool.get(b, 0) > time.time():
                continue
            tried = True
            try:
                runners[b](prompt, image_path, out_path)
                WAITING = ""
                return b
            except Exception as e:
                msg = str(e)
                errors.append(f"{b}: {msg[:150]}")
                if any(w in msg.lower() for w in QUOTA_WORDS):
                    _cool[b] = time.time() + _cooldown_from(msg)
                    print(f"[gpu] {b} is out of quota, switching. Will re-check later.", flush=True)
                else:
                    hard = True
        live = [t for b, t in _cool.items() if b in order and t > time.time() and _usable(b)]
        if hard or (tried and not live):
            raise RuntimeError("; ".join(errors[-3:]))          # real errors, not quota: let the clip retry logic handle it
        if not live:
            raise RuntimeError("No GPU source is set up. " + "; ".join(errors[-3:]))
        wait = max(5, min(live) - time.time())
        WAITING = f"All free GPU sources are used up. Waiting about {int(wait // 3600)}h {int(wait % 3600 // 60)}m for the first to reset."
        print("[gpu]", WAITING, flush=True)
        time.sleep(min(wait, 900))                              # check again at least every 15 minutes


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


_bad_spaces = {}


def _flatten(x):
    if isinstance(x, (list, tuple)):
        for i in x:
            yield from _flatten(i)
    elif isinstance(x, dict):
        for i in x.values():
            yield from _flatten(i)
    else:
        yield x


def _find_video(res):
    for x in _flatten(res):
        if isinstance(x, str) and x.lower().endswith((".mp4", ".webm", ".mov")) and os.path.exists(x):
            return x
    raise RuntimeError("the Space returned no video file")


def _pick(api, prompt, image_path, handle_file):
    """Finds the Space's generate function and fills in only the prompt and the start image."""
    for ep, info in api.items():
        kwargs, has_prompt = {}, False
        for p in info.get("parameters", []):
            n = p["parameter_name"]
            ln = n.lower()
            if "prompt" in ln and not any(w in ln for w in ("negative", "enhance", "upsample")):
                kwargs[n] = prompt
                has_prompt = True
            elif ("image" in ln or "img" in ln) and not any(w in ln for w in ("end", "last", "tail")):
                kwargs[n] = handle_file(image_path) if image_path else None
        if has_prompt:
            return ep, kwargs
    raise RuntimeError("no text-to-video function found")


def _hf(prompt, image_path, out_path):
    """Free: tries public Hugging Face Spaces one by one. Limited by your free daily quota."""
    from gradio_client import Client, handle_file
    token = os.environ.get("HF_TOKEN")
    errors = []
    for space in HF_SPACES:
        if _bad_spaces.get(space, 0) > time.time():
            continue
        try:
            try:
                client = Client(space, token=token)
            except TypeError:
                client = Client(space, hf_token=token)
            api = client.view_api(return_format="dict", print_info=False)["named_endpoints"]
            ep, kwargs = _pick(api, prompt, image_path, handle_file)
            res = client.predict(api_name=ep, **kwargs)
            shutil.copy(_find_video(res), out_path)
            return
        except Exception as e:
            msg = str(e)
            if any(w in msg.lower() for w in QUOTA_WORDS):
                raise                                   # your daily quota is shared by all Spaces
            errors.append(f"{space}: {msg[:120]}")
            _bad_spaces[space] = time.time() + 3600     # skip a broken Space for an hour
            print(f"[hf] {space} did not work, trying the next one: {msg[:100]}", flush=True)
    raise RuntimeError("No free Space worked. " + "; ".join(errors[-3:]))


_pipes = None
_gpu_lock = threading.Lock()
_embeds = {}            # prompt text -> (embeds, mask), kept on the CPU
NEG = "worst quality, inconsistent motion, blurry, jittery, distorted, text, watermark, logo"


def _encode(prompts):
    """Turns prompts into numbers with the big text model, then frees the GPU again.
    (The text model and the video model do not fit on a 15 GB T4 together.)"""
    import gc, torch
    from transformers import T5EncoderModel, BitsAndBytesConfig
    from diffusers import LTXPipeline
    todo = [p for p in dict.fromkeys([NEG] + list(prompts)) if p not in _embeds]
    if not todo:
        return
    dt = getattr(torch, LOCAL_DTYPE)
    print(f"[gpu] reading {len(todo)} prompt(s) with the text model...", flush=True)
    te = T5EncoderModel.from_pretrained(
        LOCAL_MODEL, subfolder="text_encoder", torch_dtype=dt, low_cpu_mem_usage=True,
        quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map={"": 0})
    enc = LTXPipeline.from_pretrained(LOCAL_MODEL, transformer=None, vae=None, text_encoder=te, torch_dtype=dt)
    with torch.no_grad():
        for i in range(0, len(todo), 8):
            chunk = todo[i:i + 8]
            pe, pm, _, _ = enc.encode_prompt(chunk, do_classifier_free_guidance=False, device="cuda")
            for p, e, m in zip(chunk, pe, pm):
                _embeds[p] = (e.unsqueeze(0).cpu(), m.unsqueeze(0).cpu())
    del enc, te
    gc.collect()
    torch.cuda.empty_cache()


def prepare(prompts):
    """Called once before generating: reads all prompts in one go so the text model loads only once."""
    order = [b.strip() for b in (BACKENDS or VIDEO_BACKEND).split(",") if b.strip()]
    if "local" in order and _usable("local"):
        with _gpu_lock:
            _encode(prompts)


def _load_local():
    """The video model alone (no text model) fits easily on a T4."""
    global _pipes
    if _pipes:
        return _pipes
    import torch
    from diffusers import LTXPipeline, LTXImageToVideoPipeline
    dt = getattr(torch, LOCAL_DTYPE)
    t2v = LTXPipeline.from_pretrained(LOCAL_MODEL, text_encoder=None, tokenizer=None,
                                      torch_dtype=dt, low_cpu_mem_usage=True)
    t2v.to("cuda")
    i2v = LTXImageToVideoPipeline.from_pipe(t2v)     # shares the same weights
    for f in ("enable_tiling", "enable_slicing"):
        try:
            getattr(t2v.vae, f)()
        except Exception:
            pass
    print("[gpu] video model loaded", flush=True)
    _pipes = (t2v, i2v)
    return _pipes


def _local(prompt, image_path, out_path):
    """Runs the open-source model on this computer's GPU. One clip at a time."""
    import numpy as np, torch
    from diffusers.utils import export_to_video, load_image
    with _gpu_lock:
        _encode([prompt])
        t2v, i2v = _load_local()
        # match the picture model's number format (fixes "Half and Float" mismatch)
        dt_model = t2v.transformer.dtype
        pe, pm = _embeds[prompt]
        ne, nm = _embeds[NEG]
        pe, ne = pe.to(dtype=dt_model), ne.to(dtype=dt_model)
        n = (SHOT_SECONDS * 24) // 8 * 8 + 1
        common = dict(prompt_embeds=pe.cuda(), prompt_attention_mask=pm.cuda(),
                      negative_prompt_embeds=ne.cuda(), negative_prompt_attention_mask=nm.cuda(),
                      width=LOCAL_WIDTH, height=LOCAL_HEIGHT, num_frames=n, num_inference_steps=LOCAL_STEPS)
        if image_path:
            frames = i2v(image=load_image(image_path).resize((LOCAL_WIDTH, LOCAL_HEIGHT)), **common).frames[0]
        else:
            frames = t2v(**common).frames[0]
        torch.cuda.empty_cache()
    arr = np.asarray(frames[len(frames) // 2])
    mean = arr.mean() / (255.0 if arr.dtype == np.uint8 else 1.0)
    if mean < 0.01:
        raise RuntimeError("The clip came out black. Set LOCAL_DTYPE=bfloat16 and run again.")
    export_to_video(frames, str(out_path), fps=24)
