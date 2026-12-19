import os

E = os.environ.get

SHOT_SECONDS = int(E("SHOT_SECONDS", "6"))          # clip length (Veo accepts 4, 6 or 8)
CONCURRENCY = int(E("CONCURRENCY", "1"))             # scenes generated at the same time
VIDEO_BACKEND = E("VIDEO_BACKEND", "hf")             # hf | local (own GPU, e.g. Kaggle/Colab) | mock
HF_SPACES = [s.strip() for s in E("HF_SPACES", "Lightricks/ltx-2,KingNish/wan2-2-fast,AlekseyCalvin/FastWan2.2_5B_TI2V,luca115/wan2-2-5b-fast-t2v-i2v-t2i").split(",") if s.strip()]  # free Hugging Face Spaces, tried in order
LLM_PROVIDER = E("LLM_PROVIDER", "gemini")           # gemini | anthropic | mock
LLM_MODEL = E("LLM_MODEL", {"gemini": "gemini-2.5-flash", "anthropic": "claude-sonnet-5-5"}.get(E("LLM_PROVIDER", "gemini"), ""))


NARRATION = E("NARRATION", "1") == "1"
VOICE = E("VOICE", "en-US-GuyNeural")
SONG = E("SONG", "song.mp3")
W, H, FPS = 1280, 720, 25
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# Own-GPU backend (Kaggle / Colab). Open-source LTX-Video through diffusers.
LOCAL_MODEL = E("LOCAL_MODEL", "Lightricks/LTX-Video")
LOCAL_DTYPE = E("LOCAL_DTYPE", "float16")            # T4 GPUs: float16. Try bfloat16 if clips come out black.
LOCAL_STEPS = int(E("LOCAL_STEPS", "25"))
PROJECTS_DIR = E("PROJECTS_DIR", "projects")

# GPU sources in order of preference, e.g. "local,hf,fal". Empty = just VIDEO_BACKEND.
BACKENDS = E("BACKENDS", "")
SYNC_REPO = E("SYNC_REPO", "")                       # Hugging Face dataset used to share progress between computers
LOCAL_WIDTH = int(E("LOCAL_WIDTH", "640"))              # must be a multiple of 32 (smaller = less GPU memory)
LOCAL_HEIGHT = int(E("LOCAL_HEIGHT", "352"))
