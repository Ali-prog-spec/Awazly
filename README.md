# AudioMind — Urdu Audio Topic Extractor

Upload an Urdu audio file and get **Roman Urdu topic suggestions** that accurately reflect what was spoken.

**Whisper** handles transcription locally. **Llama3 (via Ollama)** extracts topics.  
Everything runs 100% offline — no data leaves your machine.

---

## How it works

```
Urdu audio file
    ↓
Whisper (medium model) → Urdu transcript (Arabic script)
    ↓
Keyword extraction (built-in, no extra ML library needed)
    ↓
Keyword-grounded Ollama prompt (llama3 or qwen)
    ↓
Roman Urdu topic names (Latin letters only)
```

The keyword grounding step prevents the LLM from inventing topics not in the audio.

---

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com) with `llama3` pulled
- ffmpeg (required by Whisper)

---

## Setup

### 1. Install ffmpeg

```bash
# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt install ffmpeg

# Windows — download from https://ffmpeg.org and add to PATH
```

### 2. Install Ollama and pull a model

```bash
# Download Ollama from https://ollama.com, then:
ollama pull llama3

# Or use Qwen (also works well for Roman Urdu):
ollama pull qwen2.5:7b
```

### 3. Create a virtual environment and install Python deps

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

### 4. Start Ollama (in a separate terminal)

```bash
ollama serve
```

### 5. Run the app

```bash
python app.py
```

Open **http://localhost:5000** in your browser.

---

## Usage

1. Drop or click to upload an Urdu audio file
2. Click **⚡ Extract Topics**
3. Wait for Whisper to transcribe (a few minutes on CPU for long files)
4. See the Urdu transcript and Roman Urdu topic chips
5. Click any topic chip to copy it to clipboard

---

## Configuration (environment variables)

| Variable | Default | Description |
|---|---|---|
| `WHISPER_MODEL` | `medium` | Whisper model size: `tiny`, `base`, `small`, `medium`, `large-v3` |
| `OLLAMA_MODEL` | `llama3:latest` | Any Ollama model, e.g. `qwen2.5:7b` |
| `OLLAMA_TIMEOUT` | `180` | Seconds before Ollama request times out |
| `OLLAMA_NUM_GPU` | `0` | GPU layers for Ollama (0 = CPU only; avoids CUDA crashes) |

Example:
```bash
WHISPER_MODEL=large-v3 OLLAMA_MODEL=qwen2.5:7b python app.py
```

---

## Files

```
audio_topics_urdu/
├── app.py              # Flask server
├── transcribe.py       # Whisper transcription (Urdu locked)
├── topics.py           # Keyword extraction + Ollama topic naming
├── requirements.txt
├── README.md
└── templates/
    └── index.html      # Web UI
```

---

## Notes

- The app is locked to Urdu input. Topics are always returned in Roman Urdu (Latin letters).
- `medium` Whisper gives the best accuracy for Urdu. Use `large-v3` for maximum accuracy.
- If Whisper misdetects the language as Arabic, the app automatically corrects it to Urdu.
- Ollama runs on CPU by default to avoid CUDA runner crashes. Set `OLLAMA_NUM_GPU` to a positive number to use the GPU.
