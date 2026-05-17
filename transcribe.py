import os
import re
from functools import lru_cache

import whisper

# Whisper uses Arabic script for both Arabic and Urdu, so it often
# misdetects Urdu as Arabic. We fix this by checking for Urdu-specific
# characters that never appear in pure Arabic.
URDU_SPECIFIC_CHARS = set("ٹڈڑژگپچ")

DEFAULT_WHISPER_MODEL = os.getenv("WHISPER_MODEL", "medium")

# Urdu initial prompt: tells Whisper what language and style to expect
URDU_INITIAL_PROMPT = (
    "یہ اردو آڈیو ہے۔ بات کو واضح اردو الفاظ میں نقل کریں۔"
)

# If a single word or short phrase repeats more than this many times
# in a row, Whisper has hallucinated — strip the looped tail.
MAX_CONSECUTIVE_REPEATS = 6


@lru_cache(maxsize=2)
def _load_model(model_name: str):
    return whisper.load_model(model_name)


def _fix_lang(detected: str, text: str) -> str:
    """Correct 'ar' → 'ur' when Urdu-specific characters are present."""
    if detected == "ar" and any(ch in URDU_SPECIFIC_CHARS for ch in text):
        return "ur"
    return detected


def _remove_hallucination_loops(text: str) -> str:
    """
    Whisper sometimes gets stuck repeating the same word or short phrase
    hundreds of times (e.g. 'کہا کہا کہا کہا…').  Detect the first position
    where a token repeats more than MAX_CONSECUTIVE_REPEATS times consecutively
    and truncate the text at that point, keeping the good content before it.
    """
    # Split on whitespace — work token by token
    tokens = text.split()
    if not tokens:
        return text

    good_end = len(tokens)  # index of first bad token (exclusive)
    run_token = tokens[0]
    run_len = 1

    for i in range(1, len(tokens)):
        if tokens[i] == run_token:
            run_len += 1
            if run_len > MAX_CONSECUTIVE_REPEATS:
                # Back up to just before the run started
                good_end = i - MAX_CONSECUTIVE_REPEATS
                break
        else:
            run_token = tokens[i]
            run_len = 1

    clean = " ".join(tokens[:good_end]).strip()

    # Also collapse any leftover duplicate sentences (secondary guard)
    # e.g. "X Y Z. X Y Z. X Y Z." → "X Y Z."
    sentences = re.split(r"(?<=[۔.؟!])\s*", clean)
    deduped: list[str] = []
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if deduped and deduped[-1] == s:
            continue  # skip exact duplicate consecutive sentence
        deduped.append(s)

    return " ".join(deduped).strip()


def transcribe_audio(file_path: str) -> tuple[str, str]:
    """
    Transcribe Urdu audio using OpenAI Whisper.
    Returns (transcript_text, language_code).

    Uses tighter hallucination-prevention settings and post-processes
    the output to strip any repetition loops Whisper may produce.
    """
    model = _load_model(DEFAULT_WHISPER_MODEL)

    result = model.transcribe(
        file_path,
        task="transcribe",
        language="ur",
        # temperature sequence: try 0.0 first; if compression ratio too high,
        # Whisper will automatically fall back to higher temperatures
        temperature=(0.0, 0.2, 0.4),
        fp16=False,
        no_speech_threshold=0.4,
        condition_on_previous_text=False,   # KEY: prevents looping on previous hallucinated tokens
        compression_ratio_threshold=1.8,    # tighter than default 2.4 — cuts off loops sooner
        logprob_threshold=-1.0,
        initial_prompt=URDU_INITIAL_PROMPT,
    )

    raw_text = result["text"]

    # Strip hallucination loops from the raw transcript
    text = _remove_hallucination_loops(raw_text)

    raw_lang = result.get("language", "ur")
    lang = _fix_lang(raw_lang, text)
    if lang not in {"ur", "pa", "ps", "hi"}:
        lang = "ur"

    return text, lang


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "audio.mp3"
    text, lang = transcribe_audio(path)
    print(f"Language: {lang}")
    print(f"Transcript ({len(text)} chars):")
    print(text[:800])
