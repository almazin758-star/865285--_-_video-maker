import concurrent.futures as cf, json, math, os, subprocess, sys, threading, time, traceback
from pathlib import Path
import llm, video, sync
from config import *

ROOT = Path(PROJECTS_DIR)
LOCK = threading.Lock()
JOBS = {}       # id -> state dict (also saved to projects/<id>/state.json)
RUNNING = set()

OUTLINE_SYS = """TASK:OUTLINE. You are a film director planning a realistic live-action short film that will be made with an AI video generator. Reply with JSON only:
{"title": str, "style": one sentence of cinematography, lighting and colour grade,
 "character_bible": fixed visual description of every recurring character and the main location (it is repeated in every shot so the look stays consistent),
 "end_text": website or text to show on the final shot, or "",
 "scenes": [{"name": str, "beat": 2-3 sentences of what happens, "shots": integer, "song": true only for the single music and dance scene}]}
Rules: realistic live action with ordinary realistic humans; never show brand names, logos, app names or on-screen text; story comes first and the song scene begins at roughly 40% of the film; the song scene is a meaningful dance and celebration sequence that people of every age connect with; the shots of the non-song scenes must add up to OTHER_SHOTS; the song scene must have exactly SONG_SHOTS shots (no song scene at all if SONG_SHOTS=0)."""

SCENE_SYS = f"""TASK:SCENE. Write shot prompts for one scene of a realistic live-action film made with an AI video generator. Reply with JSON only: {{"shots": [{{"prompt": str, "narration": str}}]}} with exactly N_SHOTS items.
Each prompt describes ONE continuous {SHOT_SECONDS}-second shot: subject, action, camera movement, lighting. Be concrete and visual. Continue the action from the previous shot. Do not repeat the character or style descriptions (they are added automatically). No text, logos or brand names.
narration is an optional short spoken line (max 15 words) or an empty string. Use it sparingly, only in story scenes, never in the song scene."""


# ---------- helpers ----------
def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-500:])
    return p.stdout


def duration(path):
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                      "-of", "default=nw=1:nk=1", str(path)]).strip())


def song_len():
    return duration(SONG) if os.path.exists(SONG) else 0.0


def save(st):
    with LOCK:
        d = ROOT / st["id"]
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "state.tmp"
        tmp.write_text(json.dumps(st, indent=1))
        tmp.replace(d / "state.json")


def say(st, msg):
    st["message"] = msg
    save(st)


def load_all():
    ROOT.mkdir(parents=True, exist_ok=True)
    if sync.enabled():
        if not any(ROOT.glob("*/state.json")):
            sync.pull(ROOT)
        sync.start_background(ROOT)
    for f in ROOT.glob("*/state.json"):
        st = json.loads(f.read_text())
        if st["status"] in ("planning", "running"):
            st["status"] = "paused"
            st["message"] = "Stopped (restart). Tap Resume."
        JOBS[st["id"]] = st


def summary(st):
    shots = [sh for sc in st.get("plan", {}).get("scenes", []) for sh in sc["shots"]]
    done = sum(1 for sh in shots if sh.get("done"))
    errs = [sh["error"] for sh in shots if sh.get("error") and not sh.get("done")]
    return {"id": st["id"], "title": st.get("plan", {}).get("title", ""), "prompt": st["prompt"][:200],
            "minutes": st["minutes"], "status": st["status"], "message": st["message"] + ((" | " + video.WAITING) if video.WAITING else ""),
            "done": done, "total": len(shots),
            "last_error": errs[-1] if errs else "", "has_video": bool(st.get("output"))}


# ---------- planning ----------
def new_project(prompt, minutes):
    pid = time.strftime("%Y%m%d-%H%M%S")
    st = {"id": pid, "prompt": prompt, "minutes": minutes, "status": "planning",
          "message": "Writing the story plan...", "plan": {}, "output": ""}
    JOBS[pid] = st
    save(st)
    threading.Thread(target=_plan, args=(st,), daemon=True).start()
    return pid


def _plan(st):
    try:
        total = max(4, round(st["minutes"] * 60 / SHOT_SECONDS))
        sl = song_len()
        song_shots = math.ceil(sl / SHOT_SECONDS) if sl else 0
        other = max(3, total - song_shots)
        outline = llm.ask_json(OUTLINE_SYS, f"BRIEF:\n{st['prompt']}\n\nOTHER_SHOTS={other} SONG_SHOTS={song_shots}")
        scenes = outline["scenes"]
        # force the shot counts to what the song and length need
        song_i = [i for i, s in enumerate(scenes) if s.get("song")]
        for i, s in enumerate(scenes):
            s["song"] = bool(song_shots) and i == (song_i[0] if song_i else -1)
        rest = [s for s in scenes if not s["song"]]
        tot = sum(max(1, int(s["shots"])) for s in rest) or 1
        left = other
        for j, s in enumerate(rest):
            n = max(1, round(max(1, int(s["shots"])) * other / tot)) if j < len(rest) - 1 else max(1, left)
            s["shots"] = n
            left -= n
        for s in scenes:
            if s["song"]:
                s["shots"] = song_shots
        say(st, f"Writing shots for {len(scenes)} scenes...")

        def expand(i):
            s = scenes[i]
            prev = scenes[i - 1]["beat"] if i else "(start of film)"
            user = (f"STORY BRIEF:\n{st['prompt']}\n\nFILM STYLE: {outline['style']}\nCHARACTERS: {outline['character_bible']}\n\n"
                    f"SCENE {i + 1} of {len(scenes)}: {s['name']}\nBEAT: {s['beat']}\nPREVIOUS SCENE: {prev}\n"
                    f"{'THIS IS THE SONG SCENE: dance and celebration.' if s['song'] else ''}\nN_SHOTS={s['shots']}")
            shots = llm.ask_json(SCENE_SYS, user)["shots"]
            while len(shots) < s["shots"]:
                shots.append({"prompt": shots[-1]["prompt"] + " The action continues.", "narration": ""})
            shots = shots[: s["shots"]]
            return [{"prompt": sh["prompt"], "narration": (sh.get("narration") or "").strip(),
                     "file": f"s{i:02d}_{k:03d}.mp4", "done": False, "error": ""} for k, sh in enumerate(shots)]

        with cf.ThreadPoolExecutor(4) as ex:
            all_shots = list(ex.map(expand, range(len(scenes))))
        for s, sh in zip(scenes, all_shots):
            s["shots"] = sh
        st["plan"] = {"title": outline.get("title", ""), "style": outline["style"],
                      "bible": outline["character_bible"], "end_text": outline.get("end_text", ""),
                      "scenes": scenes}
        n = sum(len(s["shots"]) for s in scenes)
        st["status"] = "planned"
        say(st, f"Plan ready: {len(scenes)} scenes, {n} clips, about {n * SHOT_SECONDS / 60:.1f} min. "
                f"All free GPU. Tap Start to begin.")
    except Exception as e:
        st["status"] = "error"
        say(st, f"Planning failed: {e}")


# ---------- generation ----------
def full_prompt(st, sh):
    p = st["plan"]
    return (f"{p['style']}. {p['bible']}. {sh['prompt']} Realistic live-action, natural motion, "
            f"no text, no logos, no brand names.")


def last_frame(video_file, jpg):
    run(["ffmpeg", "-y", "-loglevel", "error", "-sseof", "-0.15", "-i", str(video_file),
         "-frames:v", "1", "-q:v", "2", str(jpg)])
    return str(jpg)


def process_scene(st, si):
    d = ROOT / st["id"] / "shots"
    prev = None
    for sh in st["plan"]["scenes"][si]["shots"]:
        f = d / sh["file"]
        if not f.exists():
            for attempt in range(1, 5):
                try:
                    tmp = d / (sh["file"] + ".part.mp4")
                    video.generate(full_prompt(st, sh), prev, tmp)
                    tmp.replace(f)
                    sh["error"] = ""
                    break
                except Exception as e:
                    sh["error"] = str(e)[:300]
                    save(st)
                    time.sleep(6 * attempt)
            else:
                return False
        try:
            prev = last_frame(f, d / (sh["file"] + ".jpg"))
        except Exception:
            prev = None
        sh["done"] = True
        save(st)
    return True


def start(pid):
    st = JOBS[pid]
    if pid in RUNNING or st["status"] not in ("planned", "paused", "error", "running"):
        return False
    if not st.get("plan", {}).get("scenes"):
        return False
    RUNNING.add(pid)
    st["status"] = "running"
    say(st, "Generating clips...")
    threading.Thread(target=_run, args=(st,), daemon=True).start()
    return True


def _run(st):
    try:
        (ROOT / st["id"] / "shots").mkdir(parents=True, exist_ok=True)
        scenes = st["plan"]["scenes"]
        try:
            video.prepare([full_prompt(st, sh) for s in scenes for sh in s["shots"] if not sh["done"]])
        except Exception as e:
            print("[gpu] prepare skipped:", str(e)[:200], flush=True)
        for _ in range(3):
            pending = [i for i, s in enumerate(scenes) if not all(sh["done"] for sh in s["shots"])]
            if not pending:
                break
            with cf.ThreadPoolExecutor(CONCURRENCY) as ex:
                list(ex.map(lambda i: process_scene(st, i), pending))
        if all(sh["done"] for s in scenes for sh in s["shots"]):
            say(st, "All clips done. Joining them with sound...")
            assemble(st)
            st["status"] = "done"
            say(st, "Finished. Your movie is ready to download.")
        else:
            st["status"] = "paused"
            say(st, "Some clips failed. Check the error and tap Resume (finished clips are kept).")
    except Exception as e:
        traceback.print_exc()
        st["status"] = "paused"
        say(st, f"Stopped: {e}. Tap Resume.")
    finally:
        RUNNING.discard(st["id"])
        sync.push(ROOT)


# ---------- assembly ----------
def assemble(st):
    base = ROOT / st["id"]
    tmp = base / "work"
    tmp.mkdir(exist_ok=True)
    scenes = st["plan"]["scenes"]
    items = [(si, sh) for si, s in enumerate(scenes) for sh in s["shots"]]
    end_text = st["plan"].get("end_text", "")
    norm, durs, offsets, t = [], [], [], 0.0
    for g, (si, sh) in enumerate(items):
        out = tmp / f"n{g:04d}.mp4"
        vf = (f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
              f"fps={FPS}")
        if end_text and g == len(items) - 1:
            tf = tmp / "end.txt"
            tf.write_text(end_text, encoding="utf-8")
            vf += (f",drawtext=fontfile={FONT}:textfile={tf}:fontsize=64:fontcolor=white:borderw=4:"
                   f"bordercolor=black:x=(w-text_w)/2:y=h-140")
        vf += ",format=yuv420p"
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(base / "shots" / sh["file"]), "-vf", vf,
             "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", str(out)])
        d = duration(out)
        norm.append(out); durs.append(d); offsets.append(t); t += d
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{p.resolve()}'\n" for p in norm))
    vall = tmp / "video.mp4"
    run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(vall)])

    inputs, delays = [], []
    song_g = next((g for g, (si, _) in enumerate(items) if scenes[si].get("song")), None)
    if song_g is not None and os.path.exists(SONG):
        inputs.append(SONG); delays.append(offsets[song_g])
    if NARRATION:
        for g, (si, sh) in enumerate(items):
            if sh["narration"]:
                mp3 = tmp / f"v{g:04d}.mp3"
                txt = tmp / f"v{g:04d}.txt"
                txt.write_text(sh["narration"], encoding="utf-8")
                p = subprocess.run([sys.executable, "-m", "edge_tts", "--voice", VOICE, "--file", str(txt),
                                    "--write-media", str(mp3)], capture_output=True)
                if p.returncode == 0 and mp3.exists():
                    inputs.append(str(mp3)); delays.append(offsets[g] + 0.4)
    out = base / "movie.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(vall)]
    for f in inputs:
        cmd += ["-i", f]
    if inputs:
        parts = [f"[{i + 1}:a]adelay={int(d * 1000)}|{int(d * 1000)}[a{i}]" for i, d in enumerate(delays)]
        labels = "".join(f"[a{i}]" for i in range(len(inputs)))
        parts.append(f"{labels}amix=inputs={len(inputs)}:normalize=0:duration=longest[m]")
        cmd += ["-filter_complex", ";".join(parts), "-map", "0:v", "-map", "[m]"]
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-map", "0:v", "-map", f"{len(inputs) + 1}:a"]
    cmd += ["-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", f"{t:.2f}", str(out)]
    run(cmd)
    st["output"] = str(out)
