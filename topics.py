"""
topics.py — Urdu audio topic extractor.

Pipeline:
  1. Extract key Urdu n-grams from the transcript (keyword grounding)
  2. Build a keyword-anchored prompt and send to Ollama
  3. Parse the JSON response
  4. Post-process: strip Arabic script, clean, deduplicate
  5. Return a list of Roman Urdu topic names
"""

import ast
import json
import os
import re
import time
import collections

import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = os.getenv("OLLAMA_MODEL", "llama3:latest")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "600"))   # 10 min — CPU is slow
OLLAMA_NUM_GPU = int(os.getenv("OLLAMA_NUM_GPU", "0"))

# Truncate transcript sent to Ollama to keep prompt short and fast.
# 1800 chars ≈ 3–4 minutes of Urdu speech; enough for good topic coverage.
TRANSCRIPT_MAX_CHARS = int(os.getenv("TRANSCRIPT_MAX_CHARS", "1800"))

# ---------------------------------------------------------------------------
# Urdu stop words (both script forms and common Roman Urdu spellings)
# ---------------------------------------------------------------------------
URDU_STOP_WORDS = {
    # Roman Urdu
    "a", "an", "and", "are", "about", "for", "from", "how", "in", "is", "of",
    "on", "the", "to", "why", "aur", "hai", "hain", "he", "ka", "ke", "ki",
    "ga", "ge", "gi", "hota", "hote", "ko", "mein", "me", "par", "se", "ye",
    "yeh", "jo", "jab", "tab", "bhi", "nahi", "nahin", "na", "kya", "kuch",
    "ek", "do", "teen", "woh", "woh", "ap", "aap", "hum", "tum", "main",
    "lekin", "magar", "phir", "tha", "thi", "the", "bas", "sirf", "sab",
    "koi", "kisi", "jis", "us", "is", "iss", "un", "in", "unka", "unki",
    "iska", "iski", "wala", "wali", "walay",
    # Arabic/Urdu script stop words (common)
    "اور", "ہے", "ہیں", "کا", "کے", "کی", "کو", "میں", "سے", "پر",
    "یہ", "وہ", "جو", "بھی", "نہیں", "کہ", "تھا", "تھی", "تھے",
    "ایک", "دو", "تین", "ہم", "آپ", "تم",
}

# Urdu-like language codes
URDU_LIKE_LANGS = {"ur", "pa", "ps", "hi"}


# ---------------------------------------------------------------------------
# Keyword extraction (lightweight, no ML dependency)
# ---------------------------------------------------------------------------

def _extract_keywords(text: str, top_n: int = 12) -> list[str]:
    """
    Extract the most frequent meaningful n-grams (1- and 2-grams) from the
    transcript. Works on both Arabic script and Roman Urdu.

    Per-token frequency is capped at 10 so that any single word repeated by a
    Whisper hallucination loop cannot dominate the keyword list.
    """
    tokens = re.findall(r"[\w\u0600-\u06FF]+", text.lower())

    content_tokens = [
        t for t in tokens
        if t not in URDU_STOP_WORDS and len(t) > 2
    ]

    # Raw counts
    raw_uni = collections.Counter(content_tokens)

    # Cap each token at 10 occurrences before ranking
    CAP = 10
    unigrams = collections.Counter({w: min(c, CAP) for w, c in raw_uni.items()})

    bigrams = collections.Counter(
        f"{content_tokens[i]} {content_tokens[i+1]}"
        for i in range(len(content_tokens) - 1)
    )
    # Cap bigrams too
    bigrams = collections.Counter({bg: min(c, CAP) for bg, c in bigrams.items()})

    # Combine: bigrams weighted x1.5
    combined: dict[str, float] = {}
    for w, c in unigrams.items():
        combined[w] = c
    for bg, c in bigrams.items():
        combined[bg] = c * 1.5

    top = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return [kw for kw, _ in top]


# ---------------------------------------------------------------------------
# Arabic / Urdu script stripping (for Roman Urdu enforcement)
# ---------------------------------------------------------------------------

def _strip_arabic_script(text: str) -> str:
    """Remove Arabic/Urdu script characters; keep Latin letters and punctuation."""
    cleaned = re.sub(
        r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+",
        " ", text
    )
    return re.sub(r" {2,}", " ", cleaned).strip()


def _force_roman_urdu(topics: list[str]) -> list[str]:
    """Strip Arabic script from titles; discard any title that becomes too short."""
    result = []
    for t in topics:
        cleaned = _strip_arabic_script(t)
        cleaned = re.sub(r"[^A-Za-z0-9\s'':,-]", " ", cleaned)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" -,:")
        if len(cleaned) > 3:
            result.append(cleaned)
    return result


# ---------------------------------------------------------------------------
# Title cleaning
# ---------------------------------------------------------------------------

def _clean_title(title: str) -> str:
    title = str(title).replace("\u200f", "").replace("\u200e", "")
    title = re.sub(r"<think>.*?</think>", "", title, flags=re.DOTALL)
    title = title.strip().strip("-•*0123456789.). \"'")
    title = re.sub(
        r"^(topic|title|name|suggestion|موضوع|عنوان)\s*\d*\s*[:.-]\s*",
        "", title, flags=re.I
    )
    title = re.sub(r"\s{2,}", " ", title)
    return title.strip()


# ---------------------------------------------------------------------------
# Parse LLM JSON output
# ---------------------------------------------------------------------------

def _coerce_topic_list(parsed) -> list[str]:
    if isinstance(parsed, list):
        return [_clean_title(t) for t in parsed if _clean_title(t)]
    if isinstance(parsed, dict):
        for key in ("topics", "titles", "suggestions", "names"):
            val = parsed.get(key)
            if isinstance(val, list):
                return [_clean_title(t) for t in val if _clean_title(t)]
        for val in parsed.values():
            if isinstance(val, list):
                return [_clean_title(t) for t in val if _clean_title(t)]
    return []


def _parse_topic_text(text: str) -> list[str]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"```(?:json|[a-z]+)?\n?", "", text, flags=re.I).strip()

    # Try direct parse
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(text)
            topics = _coerce_topic_list(parsed)
            if topics:
                return topics
        except (ValueError, SyntaxError, json.JSONDecodeError):
            pass

    # Try to find JSON array/object inside the text
    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        try:
            start = text.index(open_ch)
            end = text.rindex(close_ch) + 1
            snippet = text[start:end]
        except ValueError:
            continue
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(snippet)
                topics = _coerce_topic_list(parsed)
                if topics:
                    return topics
            except (ValueError, SyntaxError, json.JSONDecodeError):
                pass

    # Fallback: treat each non-empty line as a topic
    topics = []
    for line in text.splitlines():
        line = _clean_title(line)
        if len(line) > 3:
            topics.append(line)
    return topics


# ---------------------------------------------------------------------------
# Deduplication (word-overlap based)
# ---------------------------------------------------------------------------

def _normalize_for_dedup(t: str) -> set:
    words = re.sub(r"[^\w\s]", "", t.lower()).split()
    filtered = [w for w in words if w not in URDU_STOP_WORDS]
    return set(filtered or words)


def _deduplicate(topics: list[str]) -> list[str]:
    seen: list[set] = []
    result = []
    for topic in topics:
        words = _normalize_for_dedup(topic)
        if not words:
            continue
        is_dup = False
        for s in seen:
            shared = len(words & s)
            overlap = shared / len(words)
            containment = shared / min(len(words), len(s)) if s else 0
            if overlap >= 0.6 or containment >= 0.67 or (shared >= 2 and containment >= 0.4):
                is_dup = True
                break
        if not is_dup:
            result.append(topic)
            seen.append(words)
    return result


# ---------------------------------------------------------------------------
# Hallucination loop stripper (mirrors transcribe.py — belt-and-suspenders)
# ---------------------------------------------------------------------------

_MAX_REPEATS = 6

def _strip_loops(text: str) -> str:
    """Remove Whisper hallucination loops (e.g. 'کہا کہا کہا…') from transcript."""
    tokens = text.split()
    if not tokens:
        return text
    good_end = len(tokens)
    run_token, run_len = tokens[0], 1
    for i in range(1, len(tokens)):
        if tokens[i] == run_token:
            run_len += 1
            if run_len > _MAX_REPEATS:
                good_end = i - _MAX_REPEATS
                break
        else:
            run_token, run_len = tokens[i], 1
    return " ".join(tokens[:good_end]).strip()


# ---------------------------------------------------------------------------
# Ollama call
# ---------------------------------------------------------------------------

def extract_topics_with_ollama(transcript: str) -> str:
    """
    Send the Urdu transcript to Ollama and return the raw JSON string.
    Uses keyword grounding to keep the LLM focused on actual content.

    The transcript is truncated to TRANSCRIPT_MAX_CHARS before sending so
    that the prompt stays short and Ollama finishes quickly even on CPU.
    Keywords are extracted from the FULL transcript first so nothing is lost.
    """
    # Safety net: strip any hallucination loops that may have survived
    transcript = _strip_loops(transcript)

    # Extract keywords from full (cleaned) transcript BEFORE truncation
    keywords = _extract_keywords(transcript, top_n=12)
    keywords_str = ", ".join(keywords) if keywords else "(none detected)"

    # Truncate transcript to keep the prompt lean (faster on CPU)
    short_transcript = transcript[:TRANSCRIPT_MAX_CHARS]
    if len(transcript) > TRANSCRIPT_MAX_CHARS:
        short_transcript += "\n[... transcript truncated for speed ...]"

    system_prompt = (
        "You suggest concise Roman Urdu names for audio recordings. "
        "You are literal: only use what the speaker actually says. "
        "Roman Urdu means Urdu words written in Latin/English letters. "
        "NEVER use Urdu script (Arabic letters). "
        "Return valid JSON only — a JSON array of strings, nothing else."
    )

    user_prompt = f"""Create suggested names for this Urdu audio recording.

KEY CONCEPTS FROM THE AUDIO (use these as anchors — do not invent others):
{keywords_str}

STRICT LANGUAGE RULE:
- Write EVERY name in ROMAN URDU only.
- Roman Urdu = Urdu words spelled with English/Latin letters.
- Example of correct Roman Urdu: "Taleem Ka Ahmiyat Aur Faida"
- Example of correct Roman Urdu: "Sehat Mand Zindagi Ke Usool"
- NEVER use Urdu/Arabic script (e.g. احمیت, تعلیم are WRONG).
- Do NOT translate into English (e.g. "Importance of Education" is WRONG).

NAMING RULES:
- Suggest 5 to 8 names; return fewer only if the transcript does not support more.
- Each name: 4 to 10 words long.
- Each name must describe one specific point actually discussed in the audio.
- Merge overlapping ideas into one name.
- Ignore filler phrases, greetings, and repeated words.
- No vague names like "Aham Baat", "Audio Goftagu", or "Mukhtalif Mauzooat".

OUTPUT FORMAT:
Return ONLY a JSON array, example:
["Taleem Ka Ahmiyat Aur Faida", "Sehat Mand Zindagi Ke Usool", "Waqt Ki Qadar Aur Istemal"]

TRANSCRIPT:
{short_transcript}"""

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "top_p": 0.8,
            "num_ctx": 4096,    # reduced from 8192 — keeps RAM low, speeds up CPU inference
            "num_predict": 384, # enough for 8 topic names
            "num_gpu": OLLAMA_NUM_GPU,
        },
    }
    # Disable thinking mode for Qwen models
    if MODEL.lower().startswith("qwen"):
        payload["think"] = False

    for attempt in range(2):
        try:
            response = requests.post(OLLAMA_URL, json=payload, timeout=OLLAMA_TIMEOUT)
            response.raise_for_status()
            return response.json()["message"]["content"]
        except requests.exceptions.HTTPError as e:
            detail = (e.response.text.strip()[:300] if e.response is not None else "")
            if attempt == 0 and (
                "runner process has terminated" in detail or "CUDA error" in detail
            ):
                time.sleep(3)
                continue
            status = e.response.status_code if e.response is not None else "unknown"
            raise RuntimeError(
                f"Ollama error {status} — check that model '{MODEL}' is available. "
                "If CUDA error, restart Ollama and set OLLAMA_NUM_GPU=0. "
                f"{detail}"
            )
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                "Cannot connect to Ollama. Start it with: ollama serve"
            )
        except requests.exceptions.Timeout:
            raise RuntimeError(
                f"Ollama timed out after {OLLAMA_TIMEOUT}s with model '{MODEL}'.\n"
                "Fix options (pick one):\n"
                "  1. Use a smaller model:  OLLAMA_MODEL=llama3.2:3b python app.py\n"
                "  2. Raise the timeout:    OLLAMA_TIMEOUT=900 python app.py\n"
                "  3. Enable GPU layers:    OLLAMA_NUM_GPU=99 python app.py\n"
                "  4. Shorten transcript:   TRANSCRIPT_MAX_CHARS=800 python app.py"
            )

    raise RuntimeError(f"Ollama did not return a response with model '{MODEL}'.")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def make_titles(raw_llm_output: str) -> list[str]:
    """
    Parse, clean, enforce Roman Urdu, deduplicate, and return final titles.
    """
    topics = [_clean_title(t) for t in _parse_topic_text(raw_llm_output)]
    topics = _force_roman_urdu(topics)
    topics = _deduplicate(topics)
    return topics[:8]


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from transcribe import transcribe_audio

    path = sys.argv[1] if len(sys.argv) > 1 else "audio.mp3"
    text, lang = transcribe_audio(path)
    print(f"\nDetected language: {lang}")
    print(f"Transcript preview:\n{text[:400]}\n")
    print("Extracted keywords:", _extract_keywords(text))
    raw = extract_topics_with_ollama(text)
    print("\nRaw LLM output:\n", raw)
    print("\nFinal Roman Urdu topics:")
    for t in make_titles(raw):
        print(" -", t)
