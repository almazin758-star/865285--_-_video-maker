"""Shares your progress between computers (Kaggle, Colab, Codespaces) through a private
Hugging Face dataset. Needs HF_TOKEN with WRITE access. Nothing else to set up."""
import os, threading, time
from config import SYNC_REPO

_started = False


def enabled():
    return bool(os.environ.get("HF_TOKEN")) and os.environ.get("SYNC", "1") == "1"


def _api():
    from huggingface_hub import HfApi
    return HfApi(token=os.environ["HF_TOKEN"])


def repo_id():
    return SYNC_REPO or (_api().whoami()["name"] + "/film-progress")


def pull(root):
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=repo_id(), repo_type="dataset", local_dir=str(root),
                          token=os.environ["HF_TOKEN"])
        print("[sync] loaded saved progress", flush=True)
    except Exception as e:
        print("[sync] no saved progress to load:", str(e)[:120], flush=True)


def push(root):
    if not enabled():
        return
    try:
        api = _api()
        rid = repo_id()
        api.create_repo(rid, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(folder_path=str(root), repo_id=rid, repo_type="dataset",
                          allow_patterns=["*/state.json", "*/shots/s*.mp4", "*/movie.mp4"],
                          ignore_patterns=["*.part.mp4"], commit_message="progress")
    except Exception as e:
        print("[sync] save failed (is HF_TOKEN a WRITE token?):", str(e)[:150], flush=True)


def start_background(root, every=180):
    global _started
    if _started or not enabled():
        return
    _started = True

    def loop():
        while True:
            time.sleep(every)
            push(root)

    threading.Thread(target=loop, daemon=True).start()
