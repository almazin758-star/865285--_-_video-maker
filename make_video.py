"""Text -> narrated MP4. Usage: python make_video.py script.txt out.mp4
Put images (jpg/png) in an 'images' folder. Without images, solid color slides are used.
Needs: ffmpeg installed, and 'pip install edge-tts'.
"""
import glob, os, subprocess, sys, tempfile

VOICE = "en-US-GuyNeural"
W, H = 1280, 720
COLORS = ["0x1b2a49", "0x2d4a3e", "0x4a2d3e", "0x3e3a2d"]


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main(script_path, out_path):
    text = open(script_path, encoding="utf-8").read()
    parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    images = sorted(glob.glob("images/*.jpg") + glob.glob("images/*.jpeg") + glob.glob("images/*.png"))
    tmp = tempfile.mkdtemp()
    segs = []
    scale = f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,format=yuv420p"

    for i, part in enumerate(parts):
        txt, mp3, seg = (os.path.join(tmp, f"{i}.{e}") for e in ("txt", "mp3", "mp4"))
        open(txt, "w", encoding="utf-8").write(part)
        run([sys.executable, "-m", "edge_tts", "--voice", VOICE, "--file", txt, "--write-media", mp3])
        if images:
            src = ["-loop", "1", "-i", images[i % len(images)]]
        else:
            src = ["-f", "lavfi", "-i", f"color=c={COLORS[i % len(COLORS)]}:s={W}x{H}:r=25"]
        run(["ffmpeg", "-y", *src, "-i", mp3, "-vf", scale, "-r", "25",
             "-c:v", "libx264", "-c:a", "aac", "-shortest", seg])
        segs.append(seg)
        print(f"part {i + 1}/{len(parts)} done")

    lst = os.path.join(tmp, "list.txt")
    open(lst, "w").write("".join(f"file '{s}'\n" for s in segs))
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out_path])
    print("saved", out_path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "script.txt",
         sys.argv[2] if len(sys.argv) > 2 else "out.mp4")
