# Video Maker

1. Install Python and ffmpeg.
2. `pip install -r requirements.txt`
3. Edit `script.txt` (blank line = new scene).
4. Put pictures in an `images/` folder (optional).
5. `python make_video.py script.txt out.mp4`

Change the voice in `make_video.py` (`VOICE`). List voices: `edge-tts --list-voices`.
