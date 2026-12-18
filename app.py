import os
from flask import Flask, jsonify, request, send_file
import llm, pipeline

app = Flask(__name__, static_folder=None)
pipeline.load_all()

CHAT_SYS = ("You are Film Studio, a friendly assistant that helps the user shape a realistic live-action "
            "short film (about 10 minutes) that an AI video tool will generate. Keep replies short (under 120 words). "
            "Suggest story, characters, scenes and where their song fits. Never show brand logos. "
            "When the story is ready, tell the user to tap 'Make film'.")


@app.get("/")
def index():
    return send_file(os.path.abspath("index.html"))


@app.post("/api/chat")
def chat():
    msgs = request.json.get("messages", [])[-20:]
    try:
        return jsonify(reply=llm.ask(msgs, CHAT_SYS))
    except Exception as e:
        return jsonify(reply=f"Error: {e}"), 200


@app.post("/api/film")
def film():
    d = request.json
    prompt = (d.get("prompt") or "").strip()
    if not prompt:
        return jsonify(error="Write the story first."), 400
    minutes = max(1, min(30, float(d.get("minutes", 10))))
    return jsonify(id=pipeline.new_project(prompt, minutes))


@app.get("/api/jobs")
def jobs():
    return jsonify([pipeline.summary(s) for s in sorted(pipeline.JOBS.values(), key=lambda s: s["id"], reverse=True)])


@app.post("/api/jobs/<pid>/start")
def start(pid):
    if pid not in pipeline.JOBS:
        return jsonify(error="not found"), 404
    return jsonify(ok=pipeline.start(pid))


@app.get("/api/jobs/<pid>/video")
def video(pid):
    st = pipeline.JOBS.get(pid)
    if not st or not st.get("output") or not os.path.exists(st["output"]):
        return "not ready", 404
    return send_file(os.path.abspath(st["output"]), mimetype="video/mp4", as_attachment=request.args.get("dl") == "1",
                     download_name=f"{st.get('plan', {}).get('title') or 'movie'}.mp4")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), threaded=True)
