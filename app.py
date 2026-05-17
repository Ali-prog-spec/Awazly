import os
import tempfile
from flask import Flask, request, jsonify, render_template
from transcribe import transcribe_audio
from topics import extract_topics_with_ollama, make_titles

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100 MB

ALLOWED_EXTENSIONS = {"mp3", "wav", "m4a", "ogg", "flac", "webm"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    file = request.files["audio"]
    if not file.filename:
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "error": f"Unsupported format. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        }), 400

    ext = file.filename.rsplit(".", 1)[1].lower()

    with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    try:
        # Step 1: Transcribe (Urdu only)
        transcript, lang_code = transcribe_audio(tmp_path)

        if not transcript or not transcript.strip():
            return jsonify({
                "error": "Could not transcribe audio — file may be silent or corrupted."
            }), 422

        # Step 2: Extract Roman Urdu topics
        raw_topics = extract_topics_with_ollama(transcript.strip())
        topics = make_titles(raw_topics)

        return jsonify({
            "transcript": transcript.strip(),
            "topics": topics,
            "language": lang_code,
            "language_display": "Urdu → Roman Urdu",
        })

    except ConnectionError as e:
        return jsonify({"error": str(e)}), 503
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        os.unlink(tmp_path)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
