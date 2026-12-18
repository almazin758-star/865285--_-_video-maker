"""Story file -> movie MP4 with AI images, narration and your song.
Usage: python make_movie.py story.txt movie.mp4
Needs: ffmpeg, 'pip install edge-tts', and song.mp3 next to this file.
Set OFFLINE=1 to test without internet (plain color slides, silent voice).
"""
import hashlib, math, os, subprocess, sys, tempfile, time, urllib.parse, urllib.request

VOICE = os.environ.get("VOICE", "en-US-GuyNeural")
OFFLINE = os.environ.get("OFFLINE") == "1"
SONG = "song.mp3"
W, H, FPS = 1280, 720, 25
BED = 0.16          # song volume under narration
BED_SILENT = 0.5    # song volume in scenes with no narration
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
STYLE = ("cinematic film noir, 1930s, dramatic shadows, rain, golden streetlight, "
         "moody, high contrast, wide shot, no text, no letters")
COLORS = ["1b2a49", "2d4a3e", "4a2d3e", "3e3a2d", "23304f"]

TMP = tempfile.mkdtemp()


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        print("COMMAND FAILED:", " ".join(cmd[:6]), "...\n", p.stderr[-1500:])
        sys.exit(1)
    return p.stdout


def duration(path):
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "default=nw=1:nk=1", path])
    return float(out.strip())


def frames_for(seconds):
    return max(1, math.ceil(seconds * FPS))


# ---------- story parsing ----------
def parse(path):
    scenes = []
    for block in open(path, encoding="utf-8").read().split("\n\n"):
        lines = [l.strip() for l in block.strip().splitlines() if l.strip() and not l.startswith("#")]
        if not lines:
            continue
        sc = {"song": False, "images": [], "seconds": 6.0, "text": []}
        for l in lines:
            up = l.upper()
            if up == "SONG":
                sc["song"] = True
            elif up.startswith("IMAGE:"):
                img, _, over = l[6:].partition("||")
                sc["images"].append((img.strip(), over.strip()))
            elif up.startswith("SECONDS:"):
                sc["seconds"] = float(l[8:])
            else:
                sc["text"].append(l)
        sc["narration"] = " ".join(sc["text"])
        scenes.append(sc)
    return scenes


# ---------- images ----------
def get_image(prompt, n):
    if os.path.exists(prompt):
        return prompt
    if OFFLINE:
        return None
    full = f"{prompt}, {STYLE}"
    seed = int(hashlib.md5(prompt.encode()).hexdigest()[:6], 16)
    url = ("https://image.pollinations.ai/prompt/" + urllib.parse.quote(full) +
           f"?width={W}&height={H}&nologo=true&seed={seed}")
    out = os.path.join(TMP, f"img{n}.jpg")
    for attempt in range(1, 6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            data = urllib.request.urlopen(req, timeout=120).read()
            if len(data) > 5000:
                open(out, "wb").write(data)
                time.sleep(2)
                return out
        except Exception as e:
            print(f"  image try {attempt} failed: {e}")
        time.sleep(8 * attempt)
    print("  WARNING: using plain color instead of image for:", prompt[:60])
    return None


# ---------- voice ----------
def make_voice(text, n):
    mp3 = os.path.join(TMP, f"v{n}.mp3")
    if OFFLINE:
        secs = max(2.0, len(text.split()) / 2.6)
        run(["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
             "-t", str(secs), mp3])
        return mp3
    txt = os.path.join(TMP, f"v{n}.txt")
    open(txt, "w", encoding="utf-8").write(text)
    for attempt in range(3):
        p = subprocess.run([sys.executable, "-m", "edge_tts", "--voice", VOICE,
                            "--file", txt, "--write-media", mp3], capture_output=True)
        if p.returncode == 0 and os.path.exists(mp3):
            return mp3
        time.sleep(5)
    print("Voice failed for:", text[:60])
    sys.exit(1)


# ---------- clips ----------
def video_clip(img, nframes, idx, overlay, zoom_in, out):
    z = f"1+0.2*on/{nframes}" if zoom_in else f"1.2-0.2*on/{nframes}"
    chain = []
    if img:
        inp = ["-i", img]
        chain.append("scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080")
        chain.append(f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={nframes}:s={W}x{H}:fps={FPS}")
    else:
        inp = ["-f", "lavfi", "-i", f"color=c=0x{COLORS[idx % len(COLORS)]}:s={W}x{H}:r={FPS}"]
    if overlay:
        tf = os.path.join(TMP, f"o{idx}.txt")
        open(tf, "w", encoding="utf-8").write(overlay)
        chain.append(f"drawtext=fontfile={FONT}:textfile={tf}:fontsize=64:fontcolor=white:"
                     f"borderw=4:bordercolor=black:x=(w-text_w)/2:y=h-130")
    chain.append("format=yuv420p")
    run(["ffmpeg", "-y", *inp, "-vf", ",".join(chain), "-frames:v", str(nframes), "-r", str(FPS),
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-an", out])


def audio_clip(kind, seconds, voice, offset, out):
    common = ["-ar", "44100", "-ac", "2"]
    if kind == "song":
        run(["ffmpeg", "-y", "-i", SONG, "-t", f"{seconds:.3f}", *common, out])
    elif kind == "voice":
        run(["ffmpeg", "-y", "-i", voice, "-ss", f"{offset:.2f}", "-i", SONG,
             "-filter_complex",
             f"[0:a]volume=1.0[v];[1:a]volume={BED}[b];[v][b]amix=inputs=2:duration=longest:normalize=0",
             "-t", f"{seconds:.3f}", *common, out])
    else:  # bed only
        run(["ffmpeg", "-y", "-ss", f"{offset:.2f}", "-i", SONG, "-af", f"volume={BED_SILENT}",
             "-t", f"{seconds:.3f}", *common, out])


def main(story, out_path):
    scenes = parse(story)
    song_len = duration(SONG)
    vids, auds = [], []
    img_n = 0
    for i, sc in enumerate(scenes):
        print(f"scene {i + 1}/{len(scenes)}")
        if sc["song"]:
            total = frames_for(song_len)
            imgs = sc["images"] or [("", "")]
            per = total // len(imgs)
            for j, (p, over) in enumerate(imgs):
                nf = per if j < len(imgs) - 1 else total - per * (len(imgs) - 1)
                img_n += 1
                v = os.path.join(TMP, f"s{i}_{j}.mp4")
                video_clip(get_image(p, img_n) if p else None, nf, img_n, over, j % 2 == 0, v)
                vids.append(v)
            a = os.path.join(TMP, f"a{i}.wav")
            audio_clip("song", total / FPS, None, 0, a)
            auds.append(a)
        else:
            p, over = sc["images"][0] if sc["images"] else ("", "")
            if sc["narration"]:
                voice = make_voice(sc["narration"], i)
                nf = frames_for(duration(voice) + 0.9)
                kind = "voice"
            else:
                voice, nf, kind = None, frames_for(sc["seconds"]), "bed"
            img_n += 1
            v = os.path.join(TMP, f"s{i}.mp4")
            video_clip(get_image(p, img_n) if p else None, nf, img_n, over, i % 2 == 0, v)
            vids.append(v)
            a = os.path.join(TMP, f"a{i}.wav")
            offset = (i * 23) % max(1, int(song_len - 40))
            audio_clip(kind, nf / FPS, voice, offset, a)
            auds.append(a)

    def concat(files, name):
        lst = os.path.join(TMP, name + ".txt")
        open(lst, "w").write("".join(f"file '{f}'\n" for f in files))
        return lst

    vcat, acat = os.path.join(TMP, "all.mp4"), os.path.join(TMP, "all.wav")
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat(vids, "vl"), "-c", "copy", vcat])
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat(auds, "al"), "-c", "copy", acat])
    run(["ffmpeg", "-y", "-i", vcat, "-i", acat, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
         "-shortest", out_path])
    secs = duration(out_path)
    print(f"saved {out_path}  length {int(secs // 60)}:{int(secs % 60):02d}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "story.txt",
         sys.argv[2] if len(sys.argv) > 2 else "movie.mp4")
