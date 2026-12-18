import os

E = os.environ.get

SHOT_SECONDS = int(E("SHOT_SECONDS", "6"))          # clip length (Veo accepts 4, 6 or 8)
CONCURRENCY = int(E("CONCURRENCY", "4" if E("FAL_KEY") else "1"))             # scenes generated at the same time
VIDEO_BACKEND = E("VIDEO_BACKEND", "fal" if E("FAL_KEY") else "hf")   # fal (paid) | hf (free) | local (own GPU, e.g. Kaggle) | mock
HF_SPACE = E("HF_SPACE", "Lightricks/ltx-2")         # free Hugging Face Space that makes the clips
LLM_PROVIDER = E("LLM_PROVIDER", "gemini")           # gemini | anthropic | mock
LLM_MODEL = E("LLM_MODEL", {"gemini": "gemini-2.5-flash", "anthropic": "claude-sonnet-5-5"}.get(E("LLM_PROVIDER", "gemini"), ""))

# fal.ai model slugs. Copy the exact slug from the model's page on fal.ai if these change.
FAL_T2V = E("FAL_T2V", "fal-ai/veo3.1/fast")
FAL_I2V = E("FAL_I2V", "fal-ai/veo3.1/fast/image-to-video")
FAL_EXTRA_JSON = E("FAL_EXTRA_JSON", "")             # extra JSON fields merged into each request

PRICE_PER_SEC = float(E("PRICE_PER_SEC", "0.10"))    # only used for the cost estimate shown to you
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
