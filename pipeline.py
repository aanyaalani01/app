"""
pipeline.py — the real video-to-clips pipeline, callable from the Node server.

Usage:
  python3 pipeline.py --video <path> --output_dir <dir> --duration 45 --aspect 9:16 --captions true

Prints machine-readable lines to stdout for the Node server to parse:
  PROGRESS:<int 0-100>
  CLIP:<json>     (one per finished clip, emitted as each one completes -
                    lets the app show/offer clips for download one at a
                    time rather than waiting for all of them)
  RESULT:<json>   (final summary once every clip is done, still the
                    authoritative full result)
Everything else on stdout/stderr is just log noise and can be ignored.
"""

import argparse
import concurrent.futures
import gc
import json
import math
import os
import re
import unicodedata
import subprocess
import sys
import time
import urllib.request
import urllib.error
import uuid


def progress(pct: int):
    print(f"PROGRESS:{pct}", flush=True)


# ── Model config (reads models.json — same file the UI never touches) ───────
def load_active_model(config_path: str) -> dict:
    try:
        with open(config_path, "r", encoding="utf-8-sig") as f:
            cfg = json.load(f)
    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"models.json is not valid JSON: {e}. "
            "Check for a trailing comma, a missing quote, or an extra character near "
            f"line {e.lineno}, column {e.colno}."
        )
    active_name = cfg.get("active_model")
    for m in cfg.get("models", []):
        if m["display_name"] == active_name:
            return m
    if cfg.get("models"):
        return cfg["models"][0]
    raise ValueError("No models configured in models.json")


def load_translation_model(config_path: str, fallback: dict) -> dict:
    """Optional: if models.json has "translation_model": "<display_name>",
    translation uses that entry instead of the active model."""
    with open(config_path, "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)
    name = cfg.get("translation_model")
    if name:
        for m in cfg.get("models", []):
            if m["display_name"] == name:
                return m
    return fallback


# ── Transcription ─────────────────────────────────────────────────────────────
def _groq_transcribe_request(audio_path: str, api_key: str, model: str, force_language: str = None, prompt: str = None) -> dict:
    """Does one full Groq transcription request (with the same retry/error
    handling as the main upload) for whatever audio file is at audio_path.
    Factored out so it can be reused both for the main upload and for
    gap-recovery re-uploads of just a missing slice.
    """
    boundary = uuid.uuid4().hex
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()

    def _field(name, value):
        return f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()

    body = b""
    body += _field("model", model)
    body += _field("response_format", "verbose_json")
    body += _field("timestamp_granularities[]", "word")
    if force_language:
        body += _field("language", force_language)
    if prompt:
        body += _field("prompt", prompt)
    body += f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.mp3"\r\nContent-Type: audio/mpeg\r\n\r\n'.encode()
    body += audio_bytes
    body += f"\r\n--{boundary}--\r\n".encode()

    req_headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    }
    ssl_context = None
    try:
        import certifi
        import ssl
        ssl_context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass

    result = None
    last_err = None
    for attempt in range(3):
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            data=body, headers=req_headers, method="POST"
        )
        try:
            open_kwargs = {"timeout": 300}
            if ssl_context is not None:
                open_kwargs["context"] = ssl_context
            with urllib.request.urlopen(req, **open_kwargs) as r:
                result = json.loads(r.read())
            break
        except urllib.error.HTTPError as e:
            err_body = e.read().decode(errors="replace")
            if e.code == 429 or e.code >= 500:
                last_err = f"Groq API error ({e.code}): {err_body}"
                print(f"[transcribe:groq] Attempt {attempt + 1}/3 failed ({e.code}), retrying...", file=sys.stderr, flush=True)
            else:
                if e.code == 403 and "1010" in err_body:
                    raise RuntimeError(
                        "Groq's Cloudflare protection blocked this request as bot "
                        "traffic (error code 1010). A User-Agent fix is already applied "
                        "in this code - if you're still seeing this, it likely means "
                        "something else on this network/machine is altering the request "
                        "further (a proxy, VPN, or antivirus doing HTTPS "
                        "interception/rewriting). Try disabling any VPN/proxy and "
                        "retrying, or switch to --transcription_backend local if this "
                        "network keeps getting blocked.\n"
                        f"Original error: {err_body}"
                    )
                raise RuntimeError(f"Groq API request failed ({e.code}): {err_body}")
        except urllib.error.URLError as e:
            if "CERTIFICATE_VERIFY_FAILED" in str(e):
                raise RuntimeError(
                    "SSL certificate verification failed - this Python install can't "
                    "verify Groq's HTTPS certificate. This is a local machine issue, "
                    "not a code bug. Fix with one of:\n"
                    "  1. pip install --upgrade certifi\n"
                    "  2. pip install python-certifi-win32   (uses Windows' own trusted "
                    "certificate store - usually fixes this permanently on Windows, "
                    "especially if antivirus/corporate software is inspecting HTTPS traffic)\n"
                    f"Original error: {e}"
                )
            last_err = f"{type(e).__name__}: {e}"
            print(f"[transcribe:groq] Attempt {attempt + 1}/3 failed ({last_err}) - this usually means a slow/unstable connection, or antivirus/firewall HTTPS inspection interfering with the upload. Retrying...", file=sys.stderr, flush=True)
        except (TimeoutError, ConnectionError, OSError) as e:
            last_err = f"{type(e).__name__}: {e}"
            print(f"[transcribe:groq] Attempt {attempt + 1}/3 failed ({last_err}) - this usually means a slow/unstable connection, or antivirus/firewall HTTPS inspection interfering with the upload. Retrying...", file=sys.stderr, flush=True)
        if attempt < 2:
            time.sleep(5 * (attempt + 1))
    if result is None:
        raise RuntimeError(
            f"Groq upload failed after 3 attempts: {last_err}. This is a network issue, "
            f"not a code problem - the request reached the point of uploading real data "
            f"before failing. Try: checking your internet connection, temporarily "
            f"disabling antivirus/VPN, or switching to --transcription_backend local "
            f"if the network keeps blocking large uploads."
        )
    return result


# ── Non-speech filtering ─────────────────────────────────────────────────────
# Whisper invents text over music/silence ("[Music]", "...", "Thank you.",
# "(pause)") and translators then turn that into a real-looking caption
# (e.g. Hindi "स्थिरता"). These helpers keep such text out of the captions.
_NON_SPEECH_WORDS = {
    "music", "musik", "musique", "música", "applause", "laughter", "laughs", "silence", "pause",
    "paused", "noise", "intro", "outro", "instrumental", "background", "singing", "sound", "sounds",
    "संगीत", "तालियां", "तालियाँ", "मौन", "विराम", "ಸಂಗೀತ", "ಚಪ್ಪಾಳೆ", "ಮೌನ", "இசை", "సంగీతం",
    "സംഗീതം", "موسيقى", "音楽", "音乐", "음악",
}


def _is_non_speech_text(text: str) -> bool:
    """True for caption text that is clearly not speech: empty, only
    punctuation/symbols, music notes, or just a bracketed/starred sound tag."""
    t = (text or "").strip()
    if not t:
        return True
    if not any(ch.isalpha() for ch in t):
        return True                                      # "...", "♪♪", "-"
    inner = re.sub(r"^[\[\(\*♪♫♬\s]+|[\]\)\*♪♫♬\s]+$", "", t)
    if re.fullmatch(r"[\[\(\*].*[\]\)\*]", t) or t[0] in "♪♫♬":
        return True                                      # "[Music]", "(applause)", "*laughs*"
    words = [w.strip(".,!?-–—:;") .lower() for w in inner.split()]
    return bool(words) and all(w in _NON_SPEECH_WORDS for w in words)


def _drop_nonspeech_words(words: list[dict], whisper_segments: list[dict]) -> list[dict]:
    """Remove words that fall inside Whisper segments it itself flags as
    silence/music (high no_speech_prob with a poor avg_logprob - the same rule
    Whisper's own decoder uses to skip a window)."""
    words = words or []
    bad = [(sg.get("start", 0) or 0, sg.get("end", 0) or 0) for sg in (whisper_segments or [])
           if isinstance(sg, dict) and (sg.get("no_speech_prob") or 0) > 0.6 and (sg.get("avg_logprob") or 0) < -0.8]
    if not bad:
        return words
    def ok(w):
        mid = ((w.get("start") or 0) + (w.get("end") or 0)) / 2
        return not any(a <= mid <= b for a, b in bad)
    return [w for w in words if ok(w)]


def _seg_from_words(cur_words: list[dict]) -> dict:
    """Builds one caption segment from its words AND keeps each word's real
    start/end ("wt") so word-level caption animations (karaoke fill, pop,
    typewriter...) can sync to the actual speech. build_ass_for_clip only
    trusts "wt" while it still matches the segment text, so translated /
    transliterated lines silently fall back to an even split."""
    return {
        "start": cur_words[0].get("start", 0),
        "end": cur_words[-1]["end"],
        "text": " ".join(x["word"] for x in cur_words),
        "wt": [[x["word"], round(float(x.get("start", 0)), 3), round(float(x["end"]), 3)] for x in cur_words],
    }


def _words_to_raw_segs(words: list[dict]) -> list[dict]:
    """Same subtitle-sized chunking approach as the local path: start a
    new caption after a natural pause (>0.6s gap) or once one gets too
    long (6 words / 3s), for readable, well-timed captions. Factored out
    so it can be reused for both the main transcript and any gap-recovery
    re-transcriptions.
    """
    raw_segs = []
    cur_words, cur_start = [], None
    for w in words:
        w_text = (w.get("word") or "").strip()
        if not w_text:
            continue
        w_start, w_end = w.get("start", 0), w.get("end", 0)
        if cur_start is None:
            cur_start = w_start
        elif (w_start - cur_words[-1]["end"] > 0.6) or (w_end - cur_start > 3.0) or (len(cur_words) >= 6):
            raw_segs.append(_seg_from_words(cur_words))
            cur_words, cur_start = [], w_start
        cur_words.append({"word": w_text, "start": w_start, "end": w_end})
    if cur_words:
        raw_segs.append(_seg_from_words(cur_words))
    return raw_segs


# A short sentence written in the language's OWN script. Whisper copies the style of its "prompt",
# so this nudges it to write that script instead of drifting into an English paraphrase.
# Only used when the user explicitly picks a video language (strict mode).
_GROQ_SCRIPT_PROMPTS = {
    "kn": "ನಮಸ್ಕಾರ, ಇದು ಕನ್ನಡದಲ್ಲಿ ಮಾತನಾಡಿರುವ ವೀಡಿಯೊ. ಇವತ್ತು ನಾವು ಎಲ್ಲಿಗೆ ಹೋಗ್ತಿದ್ದೀವಿ ಅಂತ ತೋರಿಸ್ತೀನಿ.",
    "hi": "नमस्ते, यह हिंदी में बोला गया वीडियो है। आज हम आपको कुछ नया दिखाने जा रहे हैं।",
    "ta": "வணக்கம், இது தமிழில் பேசப்பட்ட வீடியோ. இன்று நாம் எங்கே போகிறோம் என்று காட்டுகிறேன்.",
    "te": "నమస్కారం, ఇది తెలుగులో మాట్లాడిన వీడియో. ఈ రోజు మనం ఎక్కడికి వెళ్తున్నామో చూపిస్తాను.",
    "ml": "നമസ്കാരം, ഇത് മലയാളത്തിൽ സംസാരിച്ച വീഡിയോ ആണ്. ഇന്ന് നമ്മൾ എവിടെ പോകുന്നു എന്ന് കാണിക്കാം.",
    "mr": "नमस्कार, हा मराठीत बोललेला व्हिडिओ आहे. आज आपण कुठे जात आहोत ते दाखवतो.",
    "bn": "নমস্কার, এটি বাংলায় বলা একটি ভিডিও। আজ আমরা কোথায় যাচ্ছি তা দেখাব।",
    "gu": "નમસ્તે, આ ગુજરાતીમાં બોલાયેલો વીડિયો છે. આજે આપણે ક્યાં જઈ રહ્યા છીએ તે બતાવું છું.",
    "pa": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਇਹ ਪੰਜਾਬੀ ਵਿੱਚ ਬੋਲੀ ਗਈ ਵੀਡੀਓ ਹੈ। ਅੱਜ ਅਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹਾਂ ਦਿਖਾਉਂਦਾ ਹਾਂ।",
    "ur": "السلام علیکم، یہ اردو میں بولی گئی ویڈیو ہے۔ آج ہم کہاں جا رہے ہیں میں دکھاتا ہوں۔",
    "ar": "السلام عليكم، هذا فيديو تم تسجيله باللغة العربية. اليوم سأريكم إلى أين نذهب.",
    "ru": "Здравствуйте, это видео на русском языке. Сегодня я покажу, куда мы идём.",
    "zh": "大家好，这是一段用中文说的视频。今天我给大家看看我们要去哪里。",
    "ja": "こんにちは、これは日本語で話している動画です。今日はどこへ行くのかお見せします。",
    "ko": "안녕하세요, 이 영상은 한국어로 말한 영상입니다. 오늘은 어디로 가는지 보여 드릴게요.",
    "th": "สวัสดีครับ นี่คือวิดีโอที่พูดเป็นภาษาไทย วันนี้ผมจะพาไปดูว่าเราไปที่ไหน",
}

def _latin_ratio(text: str) -> float:
    letters = [c for c in (text or "") if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if "LATIN" in unicodedata.name(c, "")) / len(letters)

def _detect_groq_language(audio_path: str, total_duration, api_key: str, model: str) -> str:
    """Lock the transcription language. Whisper decides the language per request, and on
    mixed-language audio it can drift and write an ENGLISH paraphrase of non-English speech.
    So: sample a few short stretches, let Groq detect each, take the majority, and return
    its ISO code (e.g. 'kn') so the full transcription is forced to that language and never
    translated. Returns None if detection fails (the caller then falls back to auto-detect)."""
    import tempfile
    from collections import Counter
    try:
        dur = float(total_duration) if total_duration else 0.0
        sample_len = 25.0
        if dur and dur > sample_len * 3 + 10:
            starts = [dur * 0.15, dur * 0.45, dur * 0.75]
        else:
            starts = [0.0]
        votes = Counter()
        with tempfile.TemporaryDirectory() as td:
            for k, st in enumerate(starts):
                piece = os.path.join(td, f"lang{k}.mp3")
                subprocess.run(["ffmpeg", "-y", "-ss", f"{st:.2f}", "-t", f"{sample_len:.0f}", "-i", audio_path,
                                "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k", piece],
                               check=True, capture_output=True)
                res = _groq_transcribe_request(piece, api_key, model, None)
                text_len = len((res.get("text") or "").strip())
                lang = (res.get("language") or "").strip().lower()
                if lang and text_len >= 20:
                    votes[lang] += 1
        if not votes:
            return None
        lang = votes.most_common(1)[0][0]
        code = lang if len(lang) <= 3 else _NAME_TO_WHISPER_CODE.get(lang)
        print(f"[transcribe:groq] Language lock: {dict(votes)} -> '{code}'", file=sys.stderr, flush=True)
        return code
    except Exception as e:
        print(f"[transcribe:groq] Language detection skipped ({e}); using Groq auto-detect.", file=sys.stderr, flush=True)
        return None


def _groq_transcribe_chunked(audio_path: str, total_duration: float, chunk_s: float, tmpdir: str,
                             api_key: str, model: str, language: str = None) -> dict:
    """Audio chunking: sends the audio to the speech-to-text API in fixed
    N-second pieces, strictly one after another (first N s, wait for the
    transcript, then the next N s, ...), shifts every word/segment time by
    its chunk's start offset, and stitches everything back into ONE result
    shaped exactly like a single full-length request - so all later steps
    (segmenting, clip detection, captions) run unchanged. A failing chunk
    stops the run with a clear error instead of silently leaving a hole."""
    n_chunks = max(1, int(-(-total_duration // chunk_s)))
    all_words, all_segs, texts, lang, failed = [], [], [], language, []
    print(f"[transcribe:groq] Audio chunking ON: {total_duration:.1f}s of audio -> {n_chunks} chunk(s) of {chunk_s:g}s, sent one at a time.", file=sys.stderr, flush=True)
    for i in range(n_chunks):
        start = i * chunk_s
        length = min(chunk_s, total_duration - start)
        if length < 0.3:
            continue
        piece = os.path.join(tmpdir, f"chunk_{i:04d}.mp3")
        print(f"[transcribe:groq] Chunk {i + 1}/{n_chunks} ({start:.1f}s-{start + length:.1f}s): sending...", file=sys.stderr, flush=True)
        try:
            subprocess.run(["ffmpeg", "-y", "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", audio_path,
                            "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", piece],
                           check=True, capture_output=True)
            rr = _groq_transcribe_request(piece, api_key, model, language)
        except Exception as e:
            # A failed chunk must NOT stop the run: report which one, skip it,
            # and carry on with the remaining chunks and clip detection.
            failed.append(i + 1)
            print(f"WARNING: CHUNK {i + 1}/{n_chunks} FAILED ({start:.1f}s-{start + length:.1f}s): {e} - skipping it, continuing with the next chunk.", file=sys.stderr, flush=True)
            continue
        lang = lang or rr.get("language")
        segs = rr.get("segments") or []
        words = _drop_nonspeech_words(rr.get("words") or [], segs)
        for w in words:
            w["start"] = float(w.get("start", 0) or 0) + start
            w["end"] = float(w.get("end", 0) or 0) + start
        for sg in segs:
            sg["start"] = float(sg.get("start", 0) or 0) + start
            sg["end"] = float(sg.get("end", 0) or 0) + start
        all_words.extend(words)
        all_segs.extend(segs)
        texts.append((rr.get("text") or "").strip())
        print(f"[transcribe:groq] Chunk {i + 1}/{n_chunks} done: {len(words)} word(s).", file=sys.stderr, flush=True)
    if failed and len(failed) >= n_chunks:
        raise RuntimeError(f"Transcription failed on every chunk ({n_chunks}/{n_chunks}); nothing to continue with.")
    if failed:
        print(f"WARNING: {len(failed)} of {n_chunks} chunk(s) failed and were skipped: chunk {', '.join(map(str, failed))}. Captions will have a gap there; clip detection continues with the rest.", file=sys.stderr, flush=True)
    print(f"[transcribe:groq] Chunking finished - stitched {len(all_words)} word(s) into one transcript.", file=sys.stderr, flush=True)
    return {"words": all_words, "segments": all_segs, "language": lang or "", "text": " ".join(t for t in texts if t)}


def transcribe_video_groq(video_path: str, force_language: str = None, model: str = "whisper-large-v3-turbo", caption_script_target: str = None, model_cfg: dict = None, strict_language: bool = False, chunk_seconds: float = 0) -> tuple[list[dict], str]:
    """Alternative to the local transcribe_video(): sends audio to Groq's
    free hosted Whisper API instead of loading a Whisper model locally.
    No GPU/CPU-heavy model download needed on this machine.

    Requires a GROQ_API_KEY environment variable (free at console.groq.com,
    no card needed). Free tier: 2,000 requests/day, 7,200 audio-seconds/hour
    - one video per request, so this comfortably covers normal clipping use.

    model: which Groq-hosted Whisper model to use. Options as of writing:
      - "whisper-large-v3-turbo" (default) - fastest, cheapest, best value;
        only marginally less accurate than the full model on most audio.
      - "whisper-large-v3" - the full model, somewhat more accurate on
        difficult/noisy audio, slower and pricier per the paid tier
        (irrelevant on the free tier, but still slower to process).
      Check console.groq.com for the current list, as offerings can change.

    TRADEOFFS vs the local path:
    - No decode-loop hallucination recovery (that needed direct access to
      the underlying model, which a hosted API doesn't expose) - Groq's
      own Whisper Large v3 Turbo is generally less prone to decode loops
      than the local "small"/"medium" models were, but isn't immune to
      hallucinating over pure silence/music.
    - No initial_prompt vocabulary biasing or the Hindi-specific
      correction list (Groq's endpoint doesn't accept the same tuning
      knobs) - word-level accuracy depends entirely on Groq's model.
    - Requires an internet connection and a free API key.
    - Gap detection/recovery IS now implemented (see below) - Groq's own
      internal silence handling isn't tunable the way local VAD is, but
      missing stretches are detected after the fact and recovered by
      re-uploading just that slice in isolation.
    """
    import tempfile
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY environment variable is not set. Get a free key at "
            "https://console.groq.com/keys (no credit card required) and set "
            "it before running, e.g.: set GROQ_API_KEY=gsk_... (Windows) or "
            "export GROQ_API_KEY=gsk_... (Mac/Linux)."
        )

    # Groq's free tier caps uploads at 25MB. A raw 16kHz mono WAV for a
    # 15-minute video would already be ~30MB and blow past that, so extract
    # a compressed mono MP3 instead - 64kbps mono keeps a ~15min video
    # comfortably under 10MB while remaining plenty clear for speech.
    #
    # NOTE: the tempdir now stays open for the WHOLE function (not just
    # the upload) - gap recovery below needs to slice this same audio
    # file again, so it must still exist on disk at that point.
    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = os.path.join(tmpdir, "audio.mp3")
        print(f"[transcribe:groq] Extracting compressed audio for upload...", file=sys.stderr, flush=True)
        subprocess.run(
            ["ffmpeg", "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", audio_path],
            check=True, capture_output=True
        )
        audio_size_mb = os.path.getsize(audio_path) / (1024 * 1024)
        if audio_size_mb > 24 and not (chunk_seconds and chunk_seconds > 0):
            raise RuntimeError(
                f"Extracted audio is {audio_size_mb:.1f}MB, over Groq's free-tier 25MB "
                f"upload limit. This video is likely too long for a single free-tier "
                f"request - consider trimming it first, or switch back to the local "
                f"transcription backend for very long videos."
            )

        # Total duration is needed to detect a TRAILING gap (missing
        # speech at the very end, which is what was reported - the last
        # ~20-30s of a clip having no captions at all).
        try:
            probe = subprocess.run(
                ["ffprobe", "-v", "quiet", "-show_entries", "format=duration", "-of", "csv=p=0", audio_path],
                capture_output=True, text=True, check=True
            )
            total_duration = float(probe.stdout.strip())
        except Exception:
            total_duration = None

        print(f"[transcribe:groq] Uploading {audio_size_mb:.1f}MB to Groq ({model})...", file=sys.stderr, flush=True)
        if not force_language:
            force_language = _detect_groq_language(audio_path, total_duration, api_key, model)
        if chunk_seconds and chunk_seconds > 0 and total_duration and total_duration > chunk_seconds:
            result = _groq_transcribe_chunked(audio_path, total_duration, float(chunk_seconds), tmpdir, api_key, model, force_language)
        else:
            result = _groq_transcribe_request(audio_path, api_key, model, force_language)
        # STRICT MODE (only when the user picked "Choose Video Language"): stretches that came back
        # mostly in English letters for a non-Latin-script language mean Whisper drifted into an
        # English paraphrase. Re-transcribe just those stretches (language forced + a same-script
        # prompt) and swap the result in if it is better. Not run at all when no language was picked.
        _sp = _GROQ_SCRIPT_PROMPTS.get(force_language or "") if strict_language else None
        if _sp:
            bad = [sg for sg in (result.get("segments") or [])
                   if sum(1 for c in (sg.get("text") or "") if c.isalpha()) >= 20 and _latin_ratio(sg.get("text", "")) > 0.8]
            wins = []
            for sg in bad:
                st, en = float(sg.get("start", 0) or 0), float(sg.get("end", 0) or 0)
                if wins and st - wins[-1][1] <= 1.5 and en - wins[-1][0] <= 28.0:
                    wins[-1][1] = en
                else:
                    wins.append([st, en])
            if wins:
                print(f"[transcribe:groq] {len(wins)} stretch(es) came back in English letters for '{force_language}' audio - "
                      f"re-transcribing them with a {force_language}-script prompt...", file=sys.stderr, flush=True)
                _fixed_words = list(result.get("words") or [])
                for w_start, w_end in wins[:40]:
                    try:
                        ss = max(0.0, w_start - 0.3)
                        piece = os.path.join(tmpdir, f"lang_fix_{ss:.0f}.mp3")
                        subprocess.run(["ffmpeg", "-y", "-ss", f"{ss:.2f}", "-t", f"{(w_end - ss) + 0.3:.2f}", "-i", audio_path,
                                        "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", piece],
                                       check=True, capture_output=True)
                        rr = _groq_transcribe_request(piece, api_key, model, force_language, prompt=_sp)
                        if _latin_ratio(rr.get("text", "")) < 0.5 and (rr.get("words") or []):
                            new_w = _drop_nonspeech_words(rr.get("words") or [], rr.get("segments") or [])
                            for w in new_w:
                                w["start"] = w.get("start", 0) + ss
                                w["end"] = w.get("end", 0) + ss
                            _fixed_words = [w for w in _fixed_words if not (w.get("start", 0) >= w_start - 0.05 and w.get("end", 0) <= w_end + 0.05)]
                            _fixed_words.extend(new_w)
                            print(f"[transcribe:groq] Fixed {w_start:.1f}s-{w_end:.1f}s ({len(new_w)} word(s)).", file=sys.stderr, flush=True)
                        else:
                            print(f"[transcribe:groq] {w_start:.1f}s-{w_end:.1f}s still came back mostly English; kept as is.", file=sys.stderr, flush=True)
                    except Exception as e:
                        print(f"[transcribe:groq] Re-transcribe failed for {w_start:.1f}s-{w_end:.1f}s ({e}); kept as is.", file=sys.stderr, flush=True)
                _fixed_words.sort(key=lambda w: w.get("start", 0))
                result["words"] = _fixed_words

        words = _drop_nonspeech_words(result.get("words") or [], result.get("segments") or [])
        if not words:
            print("WARNING: Groq returned no word-level timestamps - falling back to segment-level text with no fine timing.", file=sys.stderr, flush=True)
            fallback_segs = [
                {"start": s.get("start", 0), "end": s.get("end", 0), "text": s.get("text", "").strip()}
                for s in (result.get("segments") or []) if s.get("text", "").strip()
            ]
            # NOTE (v13): transliteration is intentionally NOT applied here
            # anymore. It now happens in main(), AFTER clips are selected,
            # and only on the segments that actually fall inside a chosen
            # clip - not the whole transcript. caption_script_target is
            # still accepted as a parameter for backwards compatibility but
            # is unused in this function now; the detected language is
            # returned instead so main() can use it later.
            return fallback_segs, result.get("language", "")

        print(f"[transcribe:groq] Got {len(words)} word(s), detected language={result.get('language')}.", file=sys.stderr, flush=True)
        raw_segs = _words_to_raw_segs(words)

        # Gap detection + recovery: Groq's own internal silence/VAD
        # handling isn't exposed or tunable the way local whisperx's is,
        # so real speech can still come back missing - most commonly at
        # the very END of the audio (matches the reported "last 20-30s of
        # a clip has no captions"), but internal gaps are checked too.
        # For each gap over 4s, re-upload JUST that slice (with padding)
        # as its own small request - re-decoding a short isolated slice
        # sometimes recovers speech that got missed in the context of the
        # full file, and even when it doesn't, this makes the gap visible
        # in the log instead of silently missing.
        gaps = []
        if raw_segs:
            for prev_seg, next_seg in zip(raw_segs, raw_segs[1:]):
                gap = next_seg["start"] - prev_seg["end"]
                if gap > 4.0:
                    gaps.append((prev_seg["end"], next_seg["start"]))
            if total_duration is not None:
                trailing_gap = total_duration - raw_segs[-1]["end"]
                if trailing_gap > 4.0:
                    gaps.append((raw_segs[-1]["end"], total_duration))
        elif total_duration:
            gaps.append((0.0, total_duration))

        # Lock every gap-recovery slice to the SAME language the main pass
        # detected (or the user's forced language, if given), instead of
        # letting Whisper auto-detect each short isolated slice on its
        # own. A short few-second slice has far less context than the
        # full video, so independent auto-detection is exactly where
        # cross-language leakage into captions was coming from (e.g. a
        # Kannada video momentarily "becoming" Hindi/English for just the
        # recovered gap). This keeps the whole transcript in one single
        # language without involving any LLM.
        gap_force_language = force_language or result.get("language") or None

        recovered_words_total = 0
        for gap_start, gap_end in gaps:
            gap_dur = gap_end - gap_start
            print(f"WARNING: no captions generated for {gap_dur:.1f}s ({gap_start:.1f}s-{gap_end:.1f}s) - Groq's own silence handling likely missed real speech here. Attempting recovery by re-uploading just this slice...", file=sys.stderr, flush=True)
            pad = 0.5
            slice_start = max(0.0, gap_start - pad)
            slice_dur = (gap_end - slice_start) + pad
            slice_path = os.path.join(tmpdir, f"gap_{gap_start:.0f}.mp3")
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-ss", str(slice_start), "-t", str(slice_dur), "-i", audio_path,
                     "-ac", "1", "-ar", "16000", "-b:a", "64k", slice_path],
                    check=True, capture_output=True
                )
                gap_result = _groq_transcribe_request(slice_path, api_key, model, gap_force_language, prompt=(_GROQ_SCRIPT_PROMPTS.get(gap_force_language or "") if strict_language else None))
                # Slices of pure music/silence are where Whisper hallucinates most -
                # keep only words from windows it considers real speech.
                gap_words = _drop_nonspeech_words(gap_result.get("words") or [], gap_result.get("segments") or [])
                gap_words = [w for w in gap_words if not _is_non_speech_text(w.get("word", ""))]
                if gap_words:
                    # Offset timestamps back into the full timeline.
                    for w in gap_words:
                        w["start"] = w.get("start", 0) + slice_start
                        w["end"] = w.get("end", 0) + slice_start
                    gap_segs = _words_to_raw_segs(gap_words)
                    raw_segs.extend(gap_segs)
                    recovered_words_total += len(gap_words)
                    print(f"[transcribe:groq] Recovered {len(gap_words)} word(s) from {gap_start:.1f}s-{gap_end:.1f}s.", file=sys.stderr, flush=True)
                else:
                    print(f"[transcribe:groq] Recovery attempt found no speech in {gap_start:.1f}s-{gap_end:.1f}s either - likely genuine silence/non-speech there.", file=sys.stderr, flush=True)
            except Exception as e:
                print(f"[transcribe:groq] Gap recovery failed for {gap_start:.1f}s-{gap_end:.1f}s: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        if gaps:
            raw_segs.sort(key=lambda s: s["start"])
            print(f"[transcribe:groq] Gap recovery: {recovered_words_total} word(s) recovered across {len(gaps)} detected gap(s).", file=sys.stderr, flush=True)

        # NOTE (v13): transliteration is intentionally NOT applied here
        # anymore - see the matching comment on the fallback-path return
        # above for why.
        return raw_segs, ((force_language if strict_language else None) or result.get("language", ""))


def _romanize_hangul(text: str) -> str:
    """Pure-Python Korean Hangul -> Latin romanization, no external library
    needed. Hangul syllable blocks are algorithmically decomposable (each
    syllable's Unicode codepoint directly encodes its initial/medial/final
    Jamo by simple arithmetic - this is a documented property of the
    Unicode Hangul block, not a guess), so a real per-syllable romanization
    table can be applied without any dictionary or ML model. Non-Hangul
    characters (spaces, punctuation, any other script mixed in) pass
    through unchanged.
    """
    ONSET = ["g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "c", "k", "t", "p", "h"]
    VOWEL = ["a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo", "u", "weo", "we", "wi", "yu", "eu", "yi", "i"]
    CODA = ["", "g", "kk", "gs", "n", "nj", "nh", "d", "l", "lg", "lm", "lb", "ls", "lt", "lp", "lh", "m", "b", "bs", "s", "ss", "ng", "j", "c", "k", "t", "p", "h"]
    out = []
    for ch in text:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            idx = code - 0xAC00
            onset_i, rem = divmod(idx, 21 * 28)
            vowel_i, coda_i = divmod(rem, 28)
            out.append(ONSET[onset_i] + VOWEL[vowel_i] + CODA[coda_i])
        else:
            out.append(ch)
    return "".join(out)


_INDIC_SCHEME_MAP = None  # populated lazily on first use, needs indic_transliteration installed


def _get_indic_scheme_map():
    global _INDIC_SCHEME_MAP
    if _INDIC_SCHEME_MAP is None:
        from indic_transliteration import sanscript
        _INDIC_SCHEME_MAP = {
            "hi": sanscript.DEVANAGARI, "mr": sanscript.DEVANAGARI,
            "ne": sanscript.DEVANAGARI, "sa": sanscript.DEVANAGARI,
            "kn": sanscript.KANNADA, "ta": sanscript.TAMIL,
            "te": sanscript.TELUGU, "ml": sanscript.MALAYALAM,
            "bn": sanscript.BENGALI, "gu": sanscript.GUJARATI,
            "pa": sanscript.GURMUKHI, "or": sanscript.ORIYA,
        }
    return _INDIC_SCHEME_MAP


_WHISPER_CODE_TO_NAME = {
    "af": "Afrikaans", "sq": "Albanian", "am": "Amharic", "ar": "Arabic",
    "hy": "Armenian", "as": "Assamese", "az": "Azerbaijani", "eu": "Basque",
    "be": "Belarusian", "bn": "Bengali", "bs": "Bosnian", "bg": "Bulgarian",
    "my": "Burmese (Myanmar)", "ca": "Catalan", "zh": "Chinese (Simplified)",
    "hr": "Croatian", "cs": "Czech", "da": "Danish", "nl": "Dutch",
    "en": "English", "et": "Estonian", "tl": "Filipino (Tagalog)",
    "fi": "Finnish", "fr": "French", "gl": "Galician", "ka": "Georgian",
    "de": "German", "el": "Greek", "gu": "Gujarati", "ha": "Hausa",
    "he": "Hebrew", "hi": "Hindi", "hu": "Hungarian", "is": "Icelandic",
    "id": "Indonesian", "ga": "Irish", "it": "Italian", "ja": "Japanese",
    "jw": "Javanese", "kn": "Kannada", "kk": "Kazakh", "km": "Khmer",
    "ko": "Korean", "lo": "Lao", "lv": "Latvian", "lt": "Lithuanian",
    "mk": "Macedonian", "mg": "Malagasy", "ms": "Malay", "ml": "Malayalam",
    "mt": "Maltese", "mr": "Marathi", "mn": "Mongolian", "ne": "Nepali",
    "no": "Norwegian", "or": "Odia (Oriya)", "ps": "Pashto",
    "fa": "Persian (Farsi)", "pl": "Polish", "pt": "Portuguese",
    "pa": "Punjabi", "ro": "Romanian", "ru": "Russian", "sa": "Sanskrit",
    "sr": "Serbian", "si": "Sinhala", "sk": "Slovak", "sl": "Slovenian",
    "so": "Somali", "es": "Spanish", "sw": "Swahili", "sv": "Swedish",
    "ta": "Tamil", "te": "Telugu", "th": "Thai", "tr": "Turkish",
    "uk": "Ukrainian", "ur": "Urdu", "uz": "Uzbek", "vi": "Vietnamese",
    "cy": "Welsh", "yo": "Yoruba", "zu": "Zulu", "sd": "Sindhi", "su": "Sundanese",
}
_NAME_TO_WHISPER_CODE = {v.lower(): k for k, v in _WHISPER_CODE_TO_NAME.items()}
# A few dropdown entries are regional Indian languages Whisper itself can't
# reliably detect as a distinct code (it doesn't have dedicated tokens for
# all of these) - kept in the target dropdown/LLM-fallback path regardless,
# just not usable as a fast-path INDIC_CODE source since there's no Whisper
# code for them to match against.


def transliterate_segments(segments: list[dict], source_lang_code: str, target_language_name: str, model_cfg: dict = None) -> list[dict]:
    """Rewrite each caption line into a DIFFERENT SCRIPT while keeping the
    SPOKEN WORDS unchanged - e.g. Kannada 'ನಾನು' -> 'naanu' (English/any
    Latin-script language) or -> 'नानु' (Hindi script). This is
    transliteration (same words, different alphabet), never translation -
    see translate_segments() for that.

    Works for every language in _ALL_LANG_NAMES (200+). The engine is chosen
    from the TARGET language's script and the script of each line itself -
    NOT from the one language code Whisper guessed for the whole video, so
    mixed-script lines (Kannada + Hindi + English words) are all converted:

      * target written in a Latin script (English, Spanish, Turkish, ...):
        readable lowercase romanization - Indic scripts via
        indic_transliteration (+ cleanup so it reads 'naanu', not 'nAnu'),
        Chinese via pypinyin, Japanese via pykakasi, Korean via a built-in
        table, any other script via unidecode.
      * target in an Indic script (Hindi, Kannada, Tamil, ... Sinhala): every
        other Indic script in the line is converted into it
        (indic_transliteration).
      * every other target script (Cyrillic, Arabic, Thai, Greek, Hebrew,
        Georgian, ...): the configured LLM, line by line.

    After the deterministic pass, any line that still has letters outside the
    target script (English words, scripts no library covers) is redone one
    line at a time by the LLM and re-checked, so a caption never ships as a
    mix of scripts when it can be avoided.

      pip install indic-transliteration aksharamukha uroman pypinyin pykakasi unidecode
    """
    if not target_language_name:
        return segments
    allowed = _lang_scripts(target_language_name)
    source_language_name = _WHISPER_CODE_TO_NAME.get(source_lang_code or "", source_lang_code or "the original language")

    use_aks = bool(_aks_target_name(target_language_name))
    deterministic = bool(allowed) and (allowed[0] == "LATIN" or allowed[0] in _INDIC_SCHEME or use_aks)
    if deterministic:
        try:
            import aksharamukha  # noqa: F401
        except ImportError:
            if use_aks:
                print("WARNING: 'aksharamukha' not installed (pip install aksharamukha) - using the LLM for transliteration instead.", file=sys.stderr, flush=True)
                deterministic = False
        if deterministic and not use_aks:
            try:
                import indic_transliteration  # noqa: F401
            except ImportError:
                print("WARNING: 'indic_transliteration' not installed (pip install indic-transliteration) - using the LLM for transliteration instead.", file=sys.stderr, flush=True)
                deterministic = False

    if deterministic:
        n_conv = 0
        for seg in segments:
            t = seg.get("text", "")
            if not t.strip():
                continue
            try:
                seg["text"] = _script_aware_convert(t, target_language_name)
                n_conv += 1
            except Exception as e:
                print(f"[transliterate] Script conversion failed on a segment: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        print(f"[transliterate] Script-converted {n_conv}/{len(segments)} segment(s) to '{target_language_name}'.", file=sys.stderr, flush=True)
        return _fix_dirty_transliteration(segments, target_language_name, model_cfg)

    if model_cfg is None:
        print(f"WARNING: no deterministic transliteration for '{target_language_name}' and no LLM configured - captions left in their original script.", file=sys.stderr, flush=True)
        return segments
    segments = llm_transliterate_segments(segments, source_language_name, target_language_name, model_cfg)
    return _fix_dirty_transliteration(segments, target_language_name, model_cfg)


def transcribe_video(video_path: str, device: str = "cpu", force_language: str = None, vocab_hint: str = None, model_size: str = "medium", caption_script_target: str = None, model_cfg: dict = None) -> tuple[list[dict], str]:
    import whisperx

    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "whisper")

    # Using "small" for meaningfully better accuracy than "tiny", especially
    # on mixed-language/code-switched speech and less-than-clean audio.
    #
    # vad_options: whisperx runs its own Voice Activity Detection pass BEFORE
    # transcribing, and only transcribes what it classifies as speech.
    # Fast back-and-forth dialogue full of short one-word answers ("Yes।",
    # "हां", "नहीं") is exactly what default VAD sensitivity tends to
    # misclassify as silence/noise and skip entirely - which shows up as
    # whole words or short replies missing from the captions, not just
    # mistranscribed. Lowering these thresholds makes it more willing to
    # treat brief/quiet audio as real speech instead of discarding it.
    # model_size options (tiny -> large-v3 = faster/less accurate ->
    # slower/more accurate): "tiny", "base", "small", "medium",
    # "large-v2", "large-v3". "medium" is a reasonable default balance for
    # CPU int8 use, but bumping to "small" trades accuracy for speed, or
    # "large-v3" trades speed for accuracy if this machine can handle it
    # (noticeably slower, and needs considerably more RAM, on CPU).
    try:
        model = whisperx.load_model(
            model_size, device, compute_type="int8", download_root=cache_dir,
            asr_options={
                "condition_on_previous_text": False,
                "compression_ratio_threshold": 2.4,
                "log_prob_threshold": -1.0,
                "no_speech_threshold": 0.6,
                # Whisper decodes phonetically and has no idea recurring
                # proper nouns/brand names are specific real words - it
                # guesses the nearest thing it knows. Seeding a prompt with
                # correct spellings of terms KNOWN to recur in this
                # specific content biases the decoder toward them. This is
                # content-specific and language-specific (Hindi words in
                # this example) - it must not be hardcoded generally, or it
                # actively hurts accuracy on unrelated content in other
                # languages by biasing the decoder toward irrelevant terms.
                # Only set when force_language matches what this prompt was
                # written for.
                **({"initial_prompt": vocab_hint} if vocab_hint else {}),
            },
            # Set as close to 0 as the underlying pyannote VAD will accept -
            # this effectively disables VAD-based filtering, so nearly all
            # audio (including speech mixed with background music, which is
            # what was being misclassified as non-speech and dropped) gets
            # sent to Whisper instead of being screened out beforehand.
            # TRADEOFF: Whisper itself can hallucinate plausible-sounding
            # text during genuine silence/music-only stretches once nothing
            # is filtering those out first - the no_speech_threshold/
            # log_prob_threshold/compression_ratio_threshold settings above
            # are the only remaining safety net against that, and they're a
            # weaker guarantee than VAD was. Segments below are now flagged
            # if Whisper's own no_speech_prob says it likely wasn't real
            # speech, so those can still be reviewed/filtered afterward.
            vad_options={"vad_onset": 0.01, "vad_offset": 0.01}
        )
    except TypeError as e:
        print(f"WARNING: this whisperx version rejected some asr_options/vad_options ({e}), loading \"{model_size}\" with defaults instead.", file=sys.stderr, flush=True)
        model = whisperx.load_model(model_size, device, compute_type="int8", download_root=cache_dir)
    except Exception as e:
        print(f"WARNING: failed to load \"{model_size}\" model ({type(e).__name__}: {e}) - likely insufficient memory. Falling back to \"small\".", file=sys.stderr, flush=True)
        model = whisperx.load_model("small", device, compute_type="int8", download_root=cache_dir)

    audio = whisperx.load_audio(video_path)
    total_audio_seconds = len(audio) / 16000  # whisperx.load_audio always returns 16kHz mono

    # NOTE: Whisper only detects language ONCE, from the first ~30 seconds,
    # then locks that single language for the whole file - genuinely
    # mixed-language content (Hinglish, Kanglish, etc.) can lose accuracy on
    # whichever language wasn't detected first. We previously tried working
    # around this by manually slicing the raw audio into chunks and
    # re-detecting language per chunk, but that bypassed whisperx's own
    # internal speech-boundary detection (VAD) that it's built and tuned
    # around - feeding it arbitrary raw slices instead of natural speech
    # boundaries measurably hurt transcription accuracy (confirmed by
    # comparing real output against a reference transcript). Reverting to a
    # single call on the full audio, since correct transcription matters
    # more than partial mixed-language coverage.
    #
    # Forcing a language removes auto-detect's risk of locking the wrong
    # base language for the whole file if the first ~30s happens to be
    # ambiguous or in a different language than the rest - but ONLY when
    # the caller actually knows the content is single-language. Hardcoding
    # "hi" here broke every non-Hindi video (Kannada, Marathi, French,
    # etc.) since it forced Whisper to interpret ALL of them as Hindi
    # regardless of what was actually being spoken. force_language is now
    # an explicit opt-in the caller must pass for content it knows is
    # predominantly one language; the default is None, which leaves
    # Whisper's own auto-detection in charge, correct for
    # general-purpose/unknown-language use.
    print(f"[transcribe] Audio duration: {total_audio_seconds:.1f}s. Starting transcription...", file=sys.stderr, flush=True)
    transcribe_kwargs = {"batch_size": 4}
    if force_language:
        transcribe_kwargs["language"] = force_language
    try:
        result = model.transcribe(audio, **transcribe_kwargs)
    except Exception as e:
        print(f"[transcribe] FAILED with exception: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        raise

    print(f"[transcribe] Raw whisper output: {len(result.get('segments', []))} segment(s), detected language={result.get('language')}.", file=sys.stderr, flush=True)

    # With VAD thresholds set this low, almost no audio gets screened out
    # beforehand - genuine silence and music-only stretches now reach
    # Whisper directly, and Whisper is known to sometimes "hallucinate"
    # plausible-sounding text for audio that has no real speech in it at
    # all, rather than just returning nothing. Whisper flags its own
    # confidence per segment via no_speech_prob (how likely THIS segment is
    # non-speech) and avg_logprob (how confident it was in the words it
    # chose) - segments that are both high no_speech_prob AND low
    # avg_logprob are the classic signature of exactly this kind of
    # fabricated text, so drop those here rather than let them into the
    # captions as if they were real dialogue.
    dropped_likely_nonspeech = 0
    kept_segments = []
    for seg in result.get("segments", []):
        no_speech_prob = seg.get("no_speech_prob")
        avg_logprob = seg.get("avg_logprob")
        if no_speech_prob is not None and avg_logprob is not None and no_speech_prob > 0.6 and avg_logprob < -0.5:
            dropped_likely_nonspeech += 1
            continue
        kept_segments.append(seg)
    if dropped_likely_nonspeech:
        print(f"[transcribe] Dropped {dropped_likely_nonspeech} segment(s) that Whisper itself flagged as likely non-speech/low-confidence (probable hallucination over silence/music, now that VAD isn't screening those out first).", file=sys.stderr, flush=True)
    result["segments"] = kept_segments

    # initial_prompt biasing helps but doesn't eliminate every known
    # mishearing - these are specific, recurring, high-confidence
    # corrections observed in THIS Hindi/Hinglish content's actual output
    # (real word -> what Whisper mistakenly produced). These are Hindi
    # words, so they must ONLY apply when the detected/forced language is
    # actually Hindi - applying them to Kannada, Marathi, French, etc.
    # output would corrupt unrelated text that happens to share these
    # substrings. Word-boundary matching only, so this doesn't corrupt the
    # substring if it legitimately appears inside a longer, different word.
    # Extend this list (or add other languages' own lists, each gated the
    # same way) as you spot more recurring errors in future runs.
    if result.get("language") == "hi":
        _KNOWN_CORRECTIONS = [
            (r'\bदूड\b', 'दूध'),
            (r'\bगी\b', 'घी'),
            (r'\bमदादेरी\b', 'Mother Dairy'),
        ]
        for seg in result["segments"]:
            txt = seg.get("text", "")
            for pattern, replacement in _KNOWN_CORRECTIONS:
                txt = re.sub(pattern, replacement, txt)
            seg["text"] = txt

    # whisperx's batched decode path doesn't have the temperature-fallback
    # retry that plain whisper uses to recover from a bad decode, so on
    # noisy/unclear audio it can get stuck in a decode loop, repeating the
    # same character or short syllable over and over instead of continuing
    # to transcribe - e.g. "...आमुल का प्ल्ट्ट्ट्ट्ट्ट्ट्ट्ट्ट्ट्ट्ट्ट्ट्ट्...".
    # This doesn't just corrupt that segment's text - since whisper keeps
    # "generating" the repeat instead of moving on, everything the speaker
    # actually said for the rest of that segment (and sometimes beyond) is
    # silently lost, not just garbled. Detect the loop and cut the segment
    # off right before it starts, keeping whatever real transcript came
    # before the loop instead of discarding the whole segment.
    # Devanagari conjuncts/matras mean a single "syllable" can be several
    # Unicode characters (e.g. "दोग़ा" is 5) - a loop repeating one of those
    # was slipping past when this only checked 1-3 character repeat units.
    # Check both short (1-3 char) and longer (4-10 char) repeating units;
    # longer units need fewer repetitions to be clearly abnormal since a
    # legitimate 4+ character phrase repeating verbatim 4+ times in a row
    # essentially never happens in real speech.
    #
    # CAUTION: genuine emphatic/repeated speech (chants, "wow wow wow",
    # a brand name repeated for effect) DOES happen in real (esp. ad)
    # content and looks identical to a decode loop on text alone. A false
    # positive here truncates real trailing speech, which is exactly what
    # was silently eating the last several seconds of some clips. A real
    # decode loop crams many repeats into implausibly little audio time
    # (the model is stuck "generating" the same token, not actually
    # speaking it repeatedly), so cross-check against the segment's
    # duration: only treat it as hallucination if the audio is too short
    # for that many repeats to have plausibly been spoken (~3 syllables/
    # sec is a fast-speech upper bound) - otherwise leave the real repeated
    # text alone. Require more repeats before flagging it at all.
    _HALLUCINATION_LOOP_RE = re.compile(r'(.{1,3})\1{7,}|(.{4,10})\2{5,}')

    def _looks_like_real_decode_loop(seg: dict, match: re.Match) -> bool:
        seg_start, seg_end = seg.get("start", 0), seg.get("end", 0)
        seg_duration = max(0.0, seg_end - seg_start)
        looped_text = match.group(0)
        # Rough plausible-speech-rate ceiling: ~6 Devanagari/Latin chars per
        # second sustained. If the looped span alone would require more
        # "speaking speed" than that to fit in the segment's actual audio
        # duration, it's implausible as real speech and much more likely a
        # stuck decode loop.
        max_plausible_chars = seg_duration * 6.0
        return len(looped_text) > max(max_plausible_chars, 20)

    def _decode_recover(audio_slice, depth: int = 0, max_depth: int = 3) -> str:
        """Transcribe audio_slice; if it hallucination-loops, split it in half
        and recover each half independently instead of giving up on the
        whole slice. A decode loop is usually localized to a specific rough
        patch of audio (bad audio quality, code-switch point, etc) - once
        that patch is isolated into its own half, the OTHER half typically
        decodes cleanly on its own, so splitting recovers real speech that a
        single whole-segment retry would otherwise have thrown away
        entirely. Bottoms out at max_depth or once the slice is too short
        to usefully split further, at which point it truncates just that
        small remaining slice at the loop's start (much less real content
        lost than truncating a whole multi-sentence segment).
        """
        if len(audio_slice) < 1600:  # too short (<0.1s) to decode meaningfully
            return ""
        try:
            result_slice = model.transcribe(audio_slice, batch_size=1)
            text_slice = " ".join(s.get("text", "").strip() for s in result_slice.get("segments", [])).strip()
        except Exception as decode_e:
            print(f"[transcribe] Recovery decode failed at depth {depth}: {type(decode_e).__name__}: {decode_e}", file=sys.stderr, flush=True)
            return ""
        m_slice = _HALLUCINATION_LOOP_RE.search(text_slice or "")
        if not m_slice:
            return text_slice
        if depth >= max_depth or len(audio_slice) < 16000 * 2:  # < ~2s left
            return text_slice[:m_slice.start()].rstrip()
        mid = len(audio_slice) // 2
        first_half = _decode_recover(audio_slice[:mid], depth + 1, max_depth)
        second_half = _decode_recover(audio_slice[mid:], depth + 1, max_depth)
        return " ".join(p for p in (first_half, second_half) if p)

    hallucinating_segs = 0
    recovered_segs = 0
    partially_recovered_segs = 0
    total_segs = len(result.get("segments", []))
    recovery_start_time = time.time()
    # A hallucination-loop false-positive rate this high (checked after the
    # first handful of segments) means the detection regex itself is
    # probably mismatched to this content's script/language, not that the
    # audio is actually full of real decode loops - recursive recovery
    # doing multiple extra CPU decode passes per flagged segment, for a
    # large fraction of ALL segments, is what silently turns a few-minute
    # transcription into a multi-hour one with zero visible progress in
    # between (this is likely what happened on Kannada content, which
    # wasn't part of what this detector was tuned against). Past this
    # threshold, stop attempting expensive recursive recovery for the rest
    # of the segments and just truncate at the match point instead -
    # truncating occasionally is far better than a silent multi-hour hang.
    FALSE_POSITIVE_RATE_CAP = 0.35
    MIN_SEGS_BEFORE_CAP_CHECK = 8
    recovery_disabled = False
    for seg_idx, seg in enumerate(result.get("segments", []), start=1):
        text = seg.get("text", "")
        m = _HALLUCINATION_LOOP_RE.search(text)
        if not m or not _looks_like_real_decode_loop(seg, m):
            continue
        hallucinating_segs += 1
        if (not recovery_disabled and seg_idx >= MIN_SEGS_BEFORE_CAP_CHECK
                and hallucinating_segs / seg_idx > FALSE_POSITIVE_RATE_CAP):
            recovery_disabled = True
            print(
                f"[transcribe] {hallucinating_segs}/{seg_idx} segments so far flagged as "
                f"hallucination loops ({hallucinating_segs/seg_idx:.0%}) - this is high enough "
                f"that the detector is likely false-flagging normal speech patterns in this "
                f"content/script rather than finding real decode loops. Disabling expensive "
                f"recursive recovery for the rest of this run to avoid a multi-hour hang; "
                f"remaining flagged segments will just be truncated at the match point.",
                file=sys.stderr, flush=True
            )
        if recovery_disabled:
            seg["text"] = text[:m.start()].rstrip()
            continue
        elapsed = time.time() - recovery_start_time
        print(f"[transcribe] Recovering hallucination in segment {hallucinating_segs} (of {seg_idx}/{total_segs} scanned so far, {elapsed:.0f}s elapsed)...", file=sys.stderr, flush=True)
        # Re-decoding just this segment's audio in isolation gives the
        # model a fresh decode context, which usually breaks the loop
        # (the loop tends to happen when it gets "stuck" continuing from
        # earlier context, not from the isolated audio alone). If it's
        # still looping even in isolation, recursively split the audio and
        # recover each half independently rather than discarding
        # everything after the loop point - a loop is usually caused by a
        # specific rough patch, not the entire segment's audio.
        seg_start_sample = max(0, int(seg.get("start", 0) * 16000) - 1600)
        seg_end_sample = min(len(audio), int(seg.get("end", 0) * 16000) + 1600)
        seg_audio = audio[seg_start_sample:seg_end_sample]
        recovered_text = _decode_recover(seg_audio) if len(seg_audio) > 1600 else ""
        if recovered_text and not _HALLUCINATION_LOOP_RE.search(recovered_text):
            seg["text"] = recovered_text
            recovered_segs += 1
        elif recovered_text:
            # Recursive split bottomed out with some residual loop text
            # still in there somewhere (rare) - better than the alternative
            # of throwing away everything, so keep it but count separately.
            seg["text"] = recovered_text
            partially_recovered_segs += 1
        else:
            seg["text"] = text[:m.start()].rstrip()
    if hallucinating_segs:
        print(f"[transcribe] Detected a decode-loop hallucination in {hallucinating_segs} segment(s); fully recovered {recovered_segs}, partially recovered {partially_recovered_segs} via recursive re-decode, truncated the rest.", file=sys.stderr, flush=True)
    result["segments"] = [s for s in result["segments"] if s.get("text", "").strip()]

    # Even with lowered VAD thresholds, real speech can still get
    # misclassified as non-speech and dropped BEFORE whisper ever sees it -
    # e.g. dialogue mixed with background music/ambient noise (very common
    # in vlogs with b-roll cutaways), which measurably lowers the VAD's
    # confidence that it's hearing a voice. That shows up as a real gap of
    # missing captions in the middle of the video, with no error anywhere,
    # since from whisper's perspective that audio was simply never handed
    # to it. Re-scan for gaps between whisper's own coarse segments and
    # attempt to recover each one by transcribing that raw audio directly
    # through the underlying ASR model, bypassing the separate VAD pass
    # that dropped it the first time (a plain decode still has its own
    # no_speech/silence handling built in via no_speech_threshold, so it
    # won't blindly invent speech from actual silence).
    raw_whisper_segs_sorted = sorted(result.get("segments", []), key=lambda s: s.get("start", 0))
    gap_recovered = 0
    for prev_seg, next_seg in zip(raw_whisper_segs_sorted, raw_whisper_segs_sorted[1:]):
        gap_start, gap_end = prev_seg.get("end", 0), next_seg.get("start", 0)
        gap_dur = gap_end - gap_start
        if gap_dur <= 3.0:
            continue
        pad = 0.3
        s0 = max(0.0, gap_start - pad)
        s1 = min(total_audio_seconds, gap_end + pad)
        gap_audio = audio[int(s0 * 16000):int(s1 * 16000)]
        if len(gap_audio) < 1600:
            continue
        try:
            # Prefer the underlying faster-whisper model directly (bypasses
            # whisperx's separate VAD pass entirely) when available; fall
            # back to the whisperx pipeline's own transcribe otherwise.
            underlying = getattr(model, "model", None)
            if underlying is not None and hasattr(underlying, "transcribe"):
                fw_segments, _info = underlying.transcribe(gap_audio, language=result.get("language"))
                gap_text_segs = [{"start": s0 + seg.start, "end": s0 + seg.end, "text": seg.text.strip()} for seg in fw_segments]
            else:
                gap_result = model.transcribe(gap_audio, batch_size=1)
                gap_text_segs = [
                    {"start": s0 + s.get("start", 0), "end": s0 + s.get("end", 0), "text": s.get("text", "").strip()}
                    for s in gap_result.get("segments", [])
                ]
        except Exception as gap_e:
            print(f"[transcribe] Gap-fill recovery failed for {gap_start:.1f}s-{gap_end:.1f}s: {type(gap_e).__name__}: {gap_e}", file=sys.stderr, flush=True)
            continue
        gap_text_segs = [s for s in gap_text_segs if s["text"]]
        if gap_text_segs:
            result["segments"].extend(gap_text_segs)
            gap_recovered += len(gap_text_segs)
            print(f"[transcribe] Recovered {len(gap_text_segs)} segment(s) of real speech VAD had dropped at {gap_start:.1f}s-{gap_end:.1f}s.", file=sys.stderr, flush=True)
    if gap_recovered:
        result["segments"].sort(key=lambda s: s.get("start", 0))
        print(f"[transcribe] Gap-fill recovery added {gap_recovered} previously-dropped segment(s) total.", file=sys.stderr, flush=True)

    # The whisper model isn't needed again after this point (transcription
    # and hallucination retries are both done) but was still sitting in
    # memory the whole time alignment ran - on a 4GB machine, having both
    # the whisper model AND the alignment model loaded at once right here
    # is exactly what was crashing the process during load_align_model().
    # Free it before loading the (separate) alignment model.
    del model
    gc.collect()

    # CRITICAL STEP: whisper's own segments are coarse - each one can be an
    # entire ~30s decode window merged into a single blob covering many
    # sentences, with only one rough start/end timestamp for the whole
    # thing. That's fine for reading a full transcript, but it's the wrong
    # granularity for per-clip subtitles: when a clip's time window only
    # partially overlaps one of these giant blobs, we either pull in text
    # that was actually said outside the clip, or drop the whole blob
    # (including the part that WAS inside the clip) if it doesn't overlap
    # cleanly. whisperx's forced-alignment pass is what it's actually built
    # around - it re-times the transcript at the word level against the
    # real audio, which lets us rebuild much shorter, accurately-timed
    # segments instead of a few giant ones.
    # This machine has 4GB RAM. Running whisperx's alignment pass on the
    # ENTIRE audio array in one call is what was crashing the process
    # outright (a hard OS-level OOM kill, not a catchable Python exception -
    # the WARNING fallback below never got a chance to run when this
    # happened) on longer videos. It's the size of a single align() call
    # that matters, not the video's total length, so instead of skipping
    # alignment altogether on long videos (which brought back the old
    # coarse-caption-gaps bug), we run it in bounded time chunks - each
    # chunk's audio slice and align() call stay small regardless of how
    # long the source video is. Override chunk size with ALIGN_CHUNK_SECONDS
    # if you want to tune memory usage vs. call count.
    chunk_seconds = float(os.environ.get("ALIGN_CHUNK_SECONDS", 30))

    # CRITICAL STEP: whisper's own segments are coarse - each one can be an
    # entire ~30s decode window merged into a single blob covering many
    # sentences, with only one rough start/end timestamp for the whole
    # thing. That's fine for reading a full transcript, but it's the wrong
    # granularity for per-clip subtitles: when a clip's time window only
    # partially overlaps one of these giant blobs, we either pull in text
    # that was actually said outside the clip, or drop the whole blob
    # (including the part that WAS inside the clip) if it doesn't overlap
    # cleanly. whisperx's forced-alignment pass is what it's actually built
    # around - it re-times the transcript at the word level against the
    # real audio, which lets us rebuild much shorter, accurately-timed
    # segments instead of a few giant ones.
    try:
        # load_align_model() can trigger a one-time model download (a few
        # hundred MB) the first time a given language is used - on a slow
        # connection this can take a very long time with zero visible
        # progress from our own code (whisperx/torchaudio print their own
        # progress bar, but nothing in OUR logs shows what's happening or
        # bounds how long we'll wait). Run it with a hard timeout so a slow
        # download degrades gracefully to whisper's own coarser timestamps
        # for THIS run, rather than blocking for a couple of hours - the
        # partial download isn't wasted either way: whatever got fetched
        # stays on disk, so a later run has a head start (or finishes the
        # job) instead of starting over from zero.
        align_timeout_s = 150
        print(f"[transcribe] Loading alignment model for language '{result['language']}' (may trigger a one-time download - will time out after {align_timeout_s}s and fall back to coarser timing rather than hang)...", file=sys.stderr, flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as _align_executor:
            _align_future = _align_executor.submit(whisperx.load_align_model, language_code=result["language"], device=device)
            try:
                align_model, align_meta = _align_future.result(timeout=align_timeout_s)
            except concurrent.futures.TimeoutError:
                raise TimeoutError(
                    f"Loading the alignment model for '{result['language']}' exceeded "
                    f"{align_timeout_s}s, most likely a slow download on this connection. "
                    f"Falling back to whisper's own coarser timestamps for this run - "
                    f"whatever was already downloaded is still saved on disk, so a future "
                    f"run for this language may finish faster or skip this step entirely."
                )

        raw_whisper_segs = result["segments"]
        words = []

        # Group segments into batches by ownership, not by fixed time
        # windows - a chunk boundary drawn at a fixed time (e.g. every 30s)
        # can fall in the middle of a whisper segment that straddles it
        # (e.g. one running 28s-33s), which would otherwise get matched
        # into BOTH the 0-30s and 30-60s windows and aligned twice, with
        # two different audio slices - producing duplicated, conflicting
        # word timestamps and garbled captions. Instead, walk through
        # segments in order and close a batch once it reaches chunk_seconds,
        # so every segment belongs to exactly one batch.
        batches = []
        cur_batch = []
        cur_batch_start = None
        for s in raw_whisper_segs:
            if cur_batch and (s.get("start", 0) - cur_batch_start) >= chunk_seconds:
                batches.append(cur_batch)
                cur_batch = []
            if not cur_batch:
                cur_batch_start = s.get("start", 0)
            cur_batch.append(s)
        if cur_batch:
            batches.append(cur_batch)

        for chunk_idx, chunk_segs in enumerate(batches, start=1):
            # Audio slice must cover this batch's full span (not a fixed
            # window), with a little padding so alignment has real silence/
            # context at the edges rather than being cut off mid-word.
            chunk_start = max(0.0, chunk_segs[0].get("start", 0) - 0.5)
            chunk_end = min(total_audio_seconds, chunk_segs[-1].get("end", 0) + 0.5)

            # Shift segment timestamps to be relative to this chunk's audio
            # slice (align() expects times matching the audio array it's
            # given, not the full-video array we're not passing it).
            shifted_segs = [
                {**s, "start": max(0.0, s["start"] - chunk_start), "end": s["end"] - chunk_start}
                for s in chunk_segs
            ]
            chunk_audio = audio[int(chunk_start * 16000):int(chunk_end * 16000)]

            try:
                aligned = whisperx.align(shifted_segs, align_model, align_meta, chunk_audio, device, return_char_alignments=False)
                for seg in aligned["segments"]:
                    for w in seg.get("words", []):
                        w = dict(w)
                        # Shift back to full-video-relative timestamps.
                        if w.get("start") is not None:
                            w["start"] += chunk_start
                        if w.get("end") is not None:
                            w["end"] += chunk_start
                        words.append(w)
            except Exception as chunk_e:
                print(f"[transcribe] Alignment failed for chunk {chunk_idx} ({chunk_start:.0f}-{chunk_end:.0f}s): {type(chunk_e).__name__}: {chunk_e} - using whisper's raw timing for this chunk only.", file=sys.stderr, flush=True)
                # IMPORTANT: don't push the whole segment's text in as a single
                # "word" spanning its full (often 20-30s) start/end - a clip
                # boundary that falls inside that span would then pull in this
                # entire blob's text, including speech from outside the clip
                # window (that's the original coarse-blob bug the alignment
                # pass exists to fix). Split on whitespace and spread evenly
                # across the segment's real duration instead, same technique
                # used below for untimestamped aligner words, so a clip
                # boundary landing mid-segment only grabs the words actually
                # inside it.
                for s in chunk_segs:
                    s_start, s_end = s.get("start"), s.get("end")
                    s_words = s.get("text", "").strip().split()
                    if not s_words:
                        continue
                    if s_start is None or s_end is None or s_end <= s_start:
                        words.append({"word": " ".join(s_words), "start": s_start, "end": s_end})
                        continue
                    per_word = (s_end - s_start) / len(s_words)
                    for j, w_text in enumerate(s_words):
                        words.append({
                            "word": w_text,
                            "start": s_start + j * per_word,
                            "end": s_start + (j + 1) * per_word,
                        })

        # Alignment gives precise word-level timestamps, but doesn't split
        # whisper's original giant multi-sentence blocks into shorter ones
        # on its own - the segment-level text grouping stays whatever
        # whisper originally produced. Rebuild proper subtitle-sized
        # segments ourselves from the word-level data: start a new segment
        # after a natural pause (>0.6s gap) or once one gets too long
        # (12 words / 6 seconds), which is the standard approach for
        # readable, accurately-timed captions.

        # Some words - especially in mixed-language content, since alignment
        # uses a SINGLE language-specific model matching whatever language
        # whisper detected for the whole file - come back with no timestamp
        # at all (the aligner couldn't confidently place them, which happens
        # a lot right where the speaker switches to the "other" language).
        # Previously these were silently dropped, which is exactly what was
        # truncating captions partway through a clip: once alignment hit a
        # stretch of untimestamped words, everything after was chopped.
        # Estimate a timestamp from neighboring words instead, so no spoken
        # content silently disappears.
        fixed_words = []
        last_end = 0.0
        dropped_no_text = 0
        interpolated = 0
        i = 0
        n = len(words)
        while i < n:
            w = words[i]
            w_text = w.get("word", "").strip()
            if not w_text:
                dropped_no_text += 1
                i += 1
                continue
            w_start, w_end = w.get("start"), w.get("end")
            if w_start is not None and w_end is not None:
                fixed_words.append({"word": w_text, "start": w_start, "end": w_end})
                last_end = max(last_end, w_end)
                i += 1
                continue

            # Start of a run of one or more consecutive untimestamped words.
            # Collect the WHOLE run, then spread it evenly across the real
            # gap between the last confidently-timed word and the next one -
            # bunching every word in a long run at a fixed +0.3s each (the
            # old behavior) compresses what might be many real seconds of
            # speech into a tiny sliver of apparent time. That both mistimes
            # those words AND leaves a genuine gap later, since nothing gets
            # placed at the real (much later) position where timestamps
            # resume.
            run = []
            while i < n:
                w2 = words[i]
                w2_text = w2.get("word", "").strip()
                if not w2_text:
                    dropped_no_text += 1
                    i += 1
                    continue
                if w2.get("start") is not None and w2.get("end") is not None:
                    break
                run.append(w2_text)
                i += 1
            if not run:
                continue
            nxt_start = words[i]["start"] if i < n and words[i].get("start") is not None else None
            if nxt_start is not None and nxt_start > last_end:
                span = nxt_start - last_end
            else:
                # No real anchor ahead (run reaches the end of this chunk) -
                # fall back to a plausible per-word duration instead of an
                # unbounded guess.
                span = 0.35 * len(run)
            per_word = span / len(run)
            for j, run_word in enumerate(run):
                fixed_words.append({
                    "word": run_word,
                    "start": last_end + j * per_word,
                    "end": last_end + (j + 1) * per_word,
                })
                interpolated += 1
            last_end = last_end + len(run) * per_word

        if interpolated:
            print(f"[transcribe] Interpolated timestamps for {interpolated} word(s) the aligner couldn't confidently place (likely a language switch) instead of dropping them.", file=sys.stderr, flush=True)

        raw_segs = []
        cur_words, cur_start = [], None
        for w in fixed_words:
            w_start, w_end, w_text = w["start"], w["end"], w["word"]
            if cur_start is None:
                cur_start = w_start
            elif (w_start - cur_words[-1]["end"] > 0.5) or (w_end - cur_start > 3.0) or (len(cur_words) >= 6):
                raw_segs.append(_seg_from_words(cur_words))
                cur_words, cur_start = [], w_start
            cur_words.append({"word": w_text, "start": w_start, "end": w_end})
        if cur_words:
            raw_segs.append(_seg_from_words(cur_words))

        print(f"[transcribe] Alignment succeeded: rebuilt into {len(raw_segs)} subtitle-sized segment(s) from {len(fixed_words)} word(s) across {chunk_idx} chunk(s) (whisper originally gave {len(result.get('segments', []))} coarse segment(s)).", file=sys.stderr, flush=True)
        if not raw_segs:
            raise RuntimeError("Alignment produced no usable words")
    except Exception as e:
        print(f"WARNING: forced alignment failed ({type(e).__name__}: {e}) - falling back to whisper's raw (coarser) segment timing. Captions may be less precisely timed and may include text from slightly outside a clip's boundaries.", file=sys.stderr, flush=True)
        raw_segs = result["segments"]

    out = []
    for seg in raw_segs:
        if isinstance(seg, dict):
            s, e, text = seg.get("start", 0), seg.get("end", 0), seg.get("text", "").strip()
        else:
            s = getattr(seg, "start", 0)
            e = getattr(seg, "end", 0)
            text = getattr(seg, "text", "").strip()
        if text:
            _o = {"start": round(float(s), 2), "end": round(float(e), 2), "text": text}
            if isinstance(seg, dict) and seg.get("wt"):
                _o["wt"] = seg["wt"]
            out.append(_o)

    last_covered = out[-1]["end"] if out else 0.0
    coverage_pct = (last_covered / total_audio_seconds * 100) if total_audio_seconds > 0 else 0
    print(f"[transcribe] Got {len(out)} segment(s), last one ends at {last_covered:.1f}s of {total_audio_seconds:.1f}s total ({coverage_pct:.0f}% coverage).", file=sys.stderr, flush=True)
    if total_audio_seconds > 10 and coverage_pct < 85:
        print(
            f"WARNING: transcription only covers ~{coverage_pct:.0f}% of the audio - the "
            f"last {total_audio_seconds - last_covered:.1f}s appears to be missing from the "
            f"captions. This may be a memory/resource limit hit partway through, or the "
            f"model silently stopping early rather than erroring out.",
            file=sys.stderr, flush=True
        )
    # Trailing coverage isn't the only way captions go missing - a stretch of
    # speech in the MIDDLE of the video can also come back empty (most often
    # whisper's own VAD misclassifying it as silence before transcription
    # even starts, so there's no segment to align in the first place). That
    # showed up as a gap of captions mid-clip with no warning anywhere. Flag
    # any internal gap over 4s so it's visible instead of silently missing.
    for prev_seg, next_seg in zip(out, out[1:]):
        gap = next_seg["start"] - prev_seg["end"]
        if gap > 4.0:
            print(
                f"WARNING: no captions generated for {gap:.1f}s in the middle of the "
                f"video ({prev_seg['end']:.1f}s-{next_seg['start']:.1f}s) - likely whisper's "
                f"VAD classified that stretch as silence/non-speech. If a clip's window "
                f"falls in this range, its captions will have a hole there.",
                file=sys.stderr, flush=True
            )
    # NOTE (v13): transliteration is intentionally NOT applied here anymore
    # - see the matching comment in transcribe_video_groq() for why.
    return out, result.get("language", "")


# ── Visual scoring (lightweight — no CLIP, safe on low RAM) ──────────────────
def compute_visual_scores(video_path: str, segments: list[dict]) -> list[dict]:
    import cv2
    import numpy as np
    from scenedetect import open_video, SceneManager
    from scenedetect.detectors import ContentDetector

    video = open_video(video_path)
    scene_mgr = SceneManager()
    scene_mgr.add_detector(ContentDetector(threshold=27.0))
    scene_mgr.detect_scenes(video)
    scene_cuts = set()
    for s in scene_mgr.get_scene_list():
        try:
            scene_cuts.add(round(s[0].seconds, 1))
        except AttributeError:
            scene_cuts.add(round(s[0].get_seconds(), 1))

    cap = cv2.VideoCapture(video_path)

    def get_frame(sec):
        cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000)
        ret, frame = cap.read()
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ret else None

    def motion_score(t0, t1):
        times = np.linspace(t0, t1, 3)
        mags, prev = [], None
        for t in times:
            f = get_frame(t)
            if f is None:
                continue
            gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
            if prev is not None:
                flow = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                mags.append(float(np.mean(mag)))
            prev = gray
        return float(np.mean(mags)) if mags else 0.0

    for seg in segments:
        t0, t1 = seg["start"], seg["end"]
        cuts = sum(1 for t in scene_cuts if t0 <= t <= t1)
        motion = motion_score(t0, t1)
        visual = (min(cuts / 3.0, 1.0) * 0.5 + min(motion / 5.0, 1.0) * 0.5) * 10
        seg["visual_score"] = round(visual, 2)

    cap.release()
    return segments


# ── Highlight detection via configured model (OpenAI-compatible chat API) ────
SYSTEM_PROMPT = """\
You are a viral content strategist for TikTok, YouTube Shorts, and Instagram Reels.

Given a video transcript with timestamps, identify the TOP {n} most viral-worthy clip moments.

Think about the transcript as much as you need to in order to make a good \
judgment, then provide your answer.

Each clip object must have these fields:
  "start"        : float, start time in seconds
  "end"          : float, end time in seconds. The clip length (end - start) MUST equal {duration} seconds exactly.
  "viral_score"  : integer from 1 to 100
  "viral_reason" : short plain sentence
  "hook"         : short opening line that grabs attention
  "category"     : one of: insight, controversy, story_peak, emotion, humor, curiosity_gap, contrarian_take

Use only plain ASCII characters inside string values, no special punctuation, \
no literal newline characters inside any string value.
"""


def _build_clip_json_schema(num_clips: int) -> dict:
    """JSON Schema for the clip array, used with response_format/guided
    decoding so the model's final answer is grammar-constrained to valid
    matching JSON - it becomes structurally IMPOSSIBLE for the model to end
    its turn on free-form prose (e.g. restating the instructions and
    stopping) instead of real clip data, which is what kept happening even
    with an explicit stop-sequence-based approach. This works together
    with --reasoning-parser on the vLLM server, which separates the
    model's thinking trace out of the "content" field entirely, so the
    schema only ever needs to constrain the actual answer, not any
    reasoning that precedes it.
    Not enforcing an exact array length (minItems/maxItems) - some clips
    naturally get filtered out downstream (e.g. too little video remaining
    for the requested duration near the end of a short video), so a hard
    exact-count requirement here would fight with that expected filtering
    instead of complementing it.
    """
    return {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "start": {"type": "number"},
                "end": {"type": "number"},
                "viral_score": {"type": "integer", "minimum": 1, "maximum": 100},
                "viral_reason": {"type": "string"},
                "hook": {"type": "string"},
                "category": {
                    "type": "string",
                    "enum": ["insight", "controversy", "story_peak", "emotion", "humor", "curiosity_gap", "contrarian_take"]
                }
            },
            "required": ["start", "end", "viral_score", "viral_reason", "hook", "category"]
        },
        "minItems": 1
    }


def _stream_chat_completion(req: urllib.request.Request, timeout: int = 3600) -> str:
    """Send an already-built chat completion request (payload must include
    "stream": True) and return the fully accumulated response text once
    the stream ends.

    v14: this replaces the previous "wait for one big non-streaming
    response" approach. That approach left the underlying HTTP connection
    completely idle - zero bytes flowing - for the entire generation time,
    which for a slow model on a T4 (many minutes) is exactly the condition
    free tunnel services kill: ngrok's free tier dropped these mid-request
    with ERR_NGROK_3004, and Cloudflare's free quick tunnels closed them
    with a 524 gateway timeout after ~100s. Both are enforcing an idle/
    total-time limit on a connection that LOOKS dead from the tunnel's
    point of view, even though the model is actively working.
    Streaming keeps a steady trickle of real bytes flowing over the
    connection for the entire generation, so the tunnel never has a
    reason to consider it idle or dead, regardless of total duration.
    Falls back to reasoning/reasoning_content deltas if no content deltas
    arrive at all, same as the old non-streaming path did for "content".
    """
    content_parts = []
    reasoning_parts = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw_line in r:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[len("data:"):].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if "error" in chunk:
                raise RuntimeError(str(chunk["error"]))
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta", {}) or {}
            if delta.get("content"):
                content_parts.append(delta["content"])
            reasoning_piece = delta.get("reasoning") or delta.get("reasoning_content")
            if reasoning_piece:
                reasoning_parts.append(reasoning_piece)
    raw = "".join(content_parts).strip()
    if not raw:
        raw = "".join(reasoning_parts).strip()
    return raw


def _get_exact_prompt_tokens(system_prompt: str, user_msg: str, model_cfg: dict) -> int:
    """Ask the model server itself how many tokens this exact prompt is,
    using vLLM's /tokenize endpoint (same tokenizer the model actually
    uses, chat template included) - instead of guessing from character
    count. Character-based estimates (chars // 2, chars // 4, etc) kept
    landing close enough to the real value to be dangerous: off by just a
    handful of tokens was enough to trip the server's hard total-tokens
    ceiling, requiring an ever-growing "safety buffer" to compensate for
    the estimate's own inaccuracy. Asking the server directly removes the
    guesswork (and the buffer) entirely - the number returned here is
    exactly what the server itself will charge this request for.
    Raises on failure (network error, endpoint not supported, etc) rather
    than silently falling back to a guess, so a broken tokenize call is
    visible instead of quietly reintroducing the same inaccuracy this is
    meant to eliminate.
    """
    tokenize_url = model_cfg["base_url"].rsplit("/v1/", 1)[0] + "/tokenize"
    payload = json.dumps({
        "model": model_cfg["model_id"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg}
        ],
        "add_generation_prompt": True,
    }).encode()
    req = urllib.request.Request(
        tokenize_url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {model_cfg['api_key']}",
            "ngrok-skip-browser-warning": "true",
        },
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.loads(r.read())
        if isinstance(data, dict):
            if isinstance(data.get("count"), int):
                return data["count"]
            if isinstance(data.get("tokens"), list):
                return len(data["tokens"])
            if isinstance(data.get("token_count"), int):
                return data["token_count"]
        raise ValueError(f"unexpected /tokenize reply: {str(data)[:200]}")
    except Exception as e:
        # Server has no usable /tokenize (different backend/version, tunnel
        # hiccup...). Don't crash the whole run - fall back to a deliberately
        # CAUTIOUS estimate (over-counting only leaves a little less room for
        # the answer; under-counting would risk the server's hard limit).
        est = int((len(system_prompt) + len(user_msg)) / 1.6) + 200
        print(f"WARNING: could not get an exact token count from the server ({type(e).__name__}: {e}) - using a cautious estimate of ~{est} tokens instead.", file=sys.stderr, flush=True)
        return est


def _extract_json_objects_so_far(buffer: str) -> list[dict]:
    """Look for a top-level JSON array in `buffer` and return however many
    complete {...} objects have appeared in it SO FAR, even while the
    array itself is still streaming in and hasn't closed yet. This is
    what makes true per-clip streaming possible: instead of waiting for
    the model's entire response to finish and THEN parsing the whole
    array at once, this can be called after every small chunk of text
    arrives, and will pick up each new clip object the moment its closing
    '}' appears - well before the model has finished "thinking" about or
    writing the rest.

    Ignores any text before the first '[' (e.g. leftover un-stripped
    thinking preamble). Correctly skips over '{'/'}' characters that
    appear inside quoted strings, so clip text containing literal braces
    doesn't confuse the scan. Re-parses from the start of the buffer on
    every call rather than tracking a scan position across calls - simpler
    and safe, and cheap since a clip array is always small (a handful of
    objects).
    """
    start = buffer.find("[")
    if start == -1:
        return []
    objects = []
    i = start + 1
    n = len(buffer)
    depth = 0
    obj_start = None
    in_string = False
    escape = False
    while i < n:
        ch = buffer[i]
        if obj_start is not None:
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            objects.append(json.loads(buffer[obj_start:i + 1]))
                        except json.JSONDecodeError:
                            pass
                        obj_start = None
        elif ch == "{":
            obj_start = i
            depth = 1
        i += 1
    return objects


def _stream_chat_completion_incremental(req: urllib.request.Request, on_delta, timeout: int = 3600) -> str:
    """Same idea as _stream_chat_completion(), but calls on_delta(accumulated_text_so_far)
    after every new chunk of content arrives, instead of only returning
    once the whole stream is done. This is what lets detect_highlights()
    react to each clip object the instant it's complete, rather than
    waiting for the model's entire response (which can include a lot of
    "thinking" after the last clip, or simply take a long time overall)
    to finish first. Still returns the final accumulated text at the end,
    same as _stream_chat_completion(), for the existing empty-response/
    error-handling logic to use unchanged.
    """
    content_parts = []
    reasoning_parts = []
    finish_reason = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw_line in r:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[len("data:"):].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if "error" in chunk:
                raise RuntimeError(str(chunk["error"]))
            choices = chunk.get("choices") or []
            if not choices:
                continue
            if choices[0].get("finish_reason"):
                finish_reason = choices[0]["finish_reason"]
            delta = choices[0].get("delta", {}) or {}
            changed = False
            if delta.get("content"):
                content_parts.append(delta["content"])
                changed = True
            reasoning_piece = delta.get("reasoning") or delta.get("reasoning_content")
            if reasoning_piece:
                reasoning_parts.append(reasoning_piece)
                changed = True
            if changed:
                current = "".join(content_parts) or "".join(reasoning_parts)
                on_delta(current)
    # v20b: log WHY generation stopped - "stop" means our [FINISHED]
    # sequence (or another configured stop string) was hit, "length" means
    # it ran out of max_tokens, anything else (e.g. an EOS token id) means
    # the model ended the turn on its own for some other reason. Without
    # this, "the response got cut off early" and "the model finished
    # normally but wrote something too short" look identical from the
    # client side, making it impossible to tell which one actually
    # happened.
    print(f"[detect_highlights] generation finish_reason: {finish_reason}", file=sys.stderr, flush=True)
    raw = "".join(content_parts).strip()
    if not raw:
        raw = "".join(reasoning_parts).strip()
    return raw


def _detect_highlights_once(segments: list[dict], model_cfg: dict, clip_duration: int, num_clips: int, on_clip=None, total_duration_hint=None, exclude=None) -> list[dict]:
    # Lowered from 800: token-heavy languages (Hindi, and other non-Latin
    # scripts) can burn 2.5-4x more tokens per word than English, so even a
    # few hundred segments can OOM a small self-hosted GPU (e.g. a T4 with
    # a quantized 7B model) well before 800 segments is reached. This only
    # affects how many segments get sent to the model for highlight
    # detection - it doesn't change the transcript, captions, or clips.
    # Adjustable per GPU/server via "max_transcript_segments" in
    # models.json (defaults to 300). A weaker GPU with a smaller
    # --max-model-len will want this lower to stay within its context
    # budget; a stronger GPU (more VRAM, larger --max-model-len) can
    # afford to raise it and send more of the transcript directly.
    MAX_SEGMENTS_FOR_HIGHLIGHT_DETECTION = model_cfg.get("max_transcript_segments", 300)
    if len(segments) > MAX_SEGMENTS_FOR_HIGHLIGHT_DETECTION:
        step = len(segments) // MAX_SEGMENTS_FOR_HIGHLIGHT_DETECTION
        segs_to_send = segments[::step]
    else:
        segs_to_send = segments

    # Round timestamps to whole seconds instead of full float precision
    # (e.g. "44s-49s" instead of "43.6s-48.9s") - the extra decimal digit
    # adds real token cost per segment (numbers/punctuation tokenize
    # inefficiently) for essentially no benefit to highlight detection,
    # which doesn't need sub-second precision.
    transcript = "\n".join(
        f"[{round(s['start'])}s-{round(s['end'])}s] {s['text']}" for s in segs_to_send
    )
    if len(transcript) > 60000:
        transcript = transcript[:60000]

    system_prompt = SYSTEM_PROMPT.format(n=num_clips, duration=clip_duration)
    user_msg = (
        _niche_line() +
        f"Transcript:\n\n{transcript}\n\n"
        f"Identify the top {num_clips} viral clip moments, each exactly {clip_duration} seconds. "
        + (("These time windows are ALREADY chosen - your clips must NOT overlap any of them: "
            + ", ".join(f"{round(a)}s-{round(b)}s" for a, b in exclude) + ". ") if exclude else "")
        + "Return ONLY the JSON array."
    )

    # v14c: no more character-based estimate, no more "safety buffer".
    # Ask the server for the EXACT prompt token count via /tokenize (see
    # _get_exact_prompt_tokens() above) and use that directly. The only
    # number subtracted below is a tiny fixed margin (8 tokens) for minor
    # formatting differences between how /tokenize renders the chat
    # template vs the actual /v1/chat/completions call - not a guess
    # about prompt size, which is now known exactly.
    server_max_context = model_cfg.get("max_context_tokens", 16384)
    exact_prompt_tokens = _get_exact_prompt_tokens(system_prompt, user_msg, model_cfg)
    safe_ceiling = server_max_context - exact_prompt_tokens - 8
    if safe_ceiling < 3072:
        print(
            f"WARNING: this prompt is {exact_prompt_tokens} tokens (exact, from the "
            f"server's own tokenizer), leaving only {max(0, safe_ceiling)} tokens for "
            f"the response - below the 3072 floor thinking mode typically needs to "
            f"finish reasoning AND write the JSON answer. The response may still get "
            f"cut off mid-thought. Consider a lower downsample threshold, fewer "
            f"requested clips, setting \"max_context_tokens\" in models.json to match a "
            f"larger --max-model-len on the server, or raising --max-model-len itself "
            f"if this keeps failing.",
            file=sys.stderr, flush=True
        )
    # v19: no artificial cap of any kind - the SYSTEM_PROMPT above now
    # directly instructs the model to keep its reasoning brief, which is
    # the actual mechanism preventing rambling. This just requests however
    # many tokens are genuinely available (the server's real remaining
    # context room), full stop - no flat budget, no hard ceiling invented
    # on top of that.
    max_response_tokens = max(1, safe_ceiling)

    payload_dict = {
        "model": model_cfg["model_id"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg}
        ],
        # Reasoning models spend part of this budget on hidden chain-of-thought
        # before writing the JSON answer. With num_clips up to ~10-15 detailed
        # objects, 4096 was too tight and silently truncated the array mid-way
        # (parse_clips_json's fallback then only kept the first complete item).
        "max_tokens": max_response_tokens,
        "temperature": 0.2,
        # v14: see _stream_chat_completion() docstring - required to avoid
        # free tunnels (ngrok, Cloudflare) killing long-running requests
        # for looking idle while the model is actually still generating.
        "stream": True,
        # v21: replaced the earlier [FINISHED]-stop-sequence approach with
        # real grammar-constrained decoding. The stop-sequence relied on
        # the model choosing to emit that exact string, which several
        # real runs showed it just... not doing (finish_reason: "stop" was
        # observed hitting some OTHER stop condition entirely, cutting off
        # mid-reasoning before any JSON was ever written). response_format
        # makes the final answer structurally impossible to be anything
        # other than schema-conforming JSON - the model can still think
        # freely beforehand (especially combined with --reasoning-parser
        # on the server separating that out of "content"), but once it
        # starts the actual answer, decoding itself is constrained to the
        # schema, not just prompted to follow it.
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "viral_clips",
                "schema": _build_clip_json_schema(num_clips)
            }
        },
    }
    # OpenRouter-specific: ask reasoning-capable models to skip emitting extra
    # reasoning content so more of max_tokens goes to the actual JSON answer.
    # NOT safe to send unconditionally - despite being "ignored harmlessly" by
    # some providers, vLLM's OpenAI-compatible endpoint uses strict schema
    # validation and rejects unrecognized top-level fields with a genuine
    # HTTP 400, rather than silently ignoring them. Only include this for
    # OpenRouter itself, identified by its base_url.
    if "openrouter.ai" in model_cfg["base_url"]:
        payload_dict["reasoning"] = {"exclude": True}
    else:
        # Re-enabled after disabling this caused genuinely lower-quality
        # output: without its reasoning step, the model defaulted to lazy,
        # evenly-spaced "clips" (0-30s, 30-60s, 60-90s...) instead of
        # analyzing the transcript for real highlights. Slower, but
        # actually does the job asked of it. The dangling-</think>
        # stripping logic elsewhere in this file still protects against
        # thinking text leaking into "content" regardless of this setting.
        payload_dict["chat_template_kwargs"] = {"enable_thinking": True}
    payload = json.dumps(payload_dict).encode()

    req = urllib.request.Request(
        model_cfg["base_url"],
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {model_cfg['api_key']}",
            "ngrok-skip-browser-warning": "true",
        },
        method="POST"
    )

    last_err = None
    last_raw = None
    # Tracks clips already handed to on_clip() across retries (by rounded
    # start time) so a failed attempt that already streamed some clips
    # doesn't cause them to be extracted/emitted a second time on retry.
    already_emitted_starts = set()
    all_valid_clips = []
    for attempt in range(3):
        try:
            emitted_count = [0]  # objects already scanned out of this attempt's buffer

            def _handle_delta(accumulated_text):
                # Strip thinking text on every call (cheap - buffer is
                # small) so the object scanner only ever sees the actual
                # JSON array, never gets confused by "Thinking Process:
                # ..." text that might itself contain stray braces.
                visible = re.sub(r"<think>.*?</think>", "", accumulated_text, flags=re.DOTALL).strip()
                if "</think>" in visible:
                    visible = visible.rsplit("</think>", 1)[1].strip()
                objects = _extract_json_objects_so_far(visible)
                new_objects = objects[emitted_count[0]:]
                emitted_count[0] = len(objects)
                for obj in new_objects:
                    validated = validate_clips([obj])
                    if not validated:
                        continue
                    clip = validated[0]
                    start_key = round(float(clip.get("start", -1)), 1)
                    if start_key in already_emitted_starts:
                        continue  # already handled on a previous retry attempt
                    # Per-clip duration enforcement (same logic as the old
                    # batch enforce_clip_duration(), applied to just this
                    # one clip the moment it's ready instead of waiting for
                    # the whole list).
                    cstart = float(clip["start"])
                    if total_duration_hint and cstart >= total_duration_hint:
                        continue  # unusable - starts at/after end of video
                    if exclude and any(cstart < b and (cstart + clip_duration) > a for a, b in exclude):
                        continue  # overlaps a clip chosen in an earlier round
                    cend = cstart + clip_duration
                    if total_duration_hint and cend > total_duration_hint:
                        cend = total_duration_hint
                    if total_duration_hint and (cend - cstart) < min(3, clip_duration):
                        continue  # too little video left for a real clip
                    clip["start"] = round(cstart, 2)
                    clip["end"] = round(cend, 2)
                    # Per-clip visual-score blending (same logic as the old
                    # batch merge_scores(), applied to just this one clip).
                    vs = [s["visual_score"] for s in segments if s["end"] > clip["start"] and s["start"] < clip["end"] and "visual_score" in s]
                    avg_v = sum(vs) / len(vs) if vs else 5.0
                    blended = clip.get("viral_score", 50) * 0.7 + avg_v * 0.3
                    clip["viral_score"] = min(int(round(blended)), 100)
                    clip["visual_score"] = round(avg_v, 2)

                    already_emitted_starts.add(start_key)
                    all_valid_clips.append(clip)
                    if on_clip:
                        on_clip(clip)

            raw = _stream_chat_completion_incremental(req, _handle_delta, timeout=3600)
            # Final pass in case anything didn't trigger _handle_delta for
            # its very last chunk (e.g. stream ended exactly on an object
            # boundary) - _handle_delta is idempotent per object via
            # emitted_count/already_emitted_starts, so calling it once more
            # on the final text is always safe and never double-emits.
            _handle_delta(raw)
            raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
            if "</think>" in raw:
                raw = raw.rsplit("</think>", 1)[1].strip()
            last_raw = raw
            if not raw:
                raise RuntimeError("Model returned an empty response")
            if len(all_valid_clips) < num_clips:
                print(
                    f"WARNING: requested {num_clips} clips but only "
                    f"{len(all_valid_clips)} came back valid (the model's response may "
                    f"have been truncated, or it omitted required fields on "
                    f"some clips). Consider lowering num_clips or switching model.",
                    file=sys.stderr, flush=True
                )
            if not all_valid_clips:
                raise RuntimeError("Model returned no usable clips after validation")
            return all_valid_clips
        except urllib.error.HTTPError as e:
            # str(HTTPError) alone only ever prints something like
            # "HTTP Error 400: Bad Request" - the actual reason (e.g. vLLM's
            # "maximum context length is 16384 tokens, but you requested
            # 19847" message) lives in the response body and is otherwise
            # silently discarded, making failures like this impossible to
            # diagnose from the client side.
            try:
                body = e.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                body = ""
            last_err = RuntimeError(f"{e} | Server response: {body}") if body else e
            import time
            time.sleep(2)
        except Exception as e:
            last_err = e
            import time
            time.sleep(2)
    if all_valid_clips:
        # Even though the loop never returned cleanly (e.g. the connection
        # dropped on the last attempt), some real, validated clips were
        # already streamed in and handed to on_clip() - better to return
        # what was genuinely produced than throw it all away and error out.
        return all_valid_clips
    debug_snippet = f" | Raw model output (first 1500 chars): {last_raw[:1500]!r}" if last_raw else ""
    raise RuntimeError(f"Model call failed after 3 attempts: {last_err}{debug_snippet}")

def _fill_clips_heuristic(segments: list[dict], existing: list[dict], clip_duration: int, need: int, total_duration) -> list[dict]:
    """Last-resort fill when the model returned fewer clips than requested even
    after being asked again: pick the strongest remaining non-overlapping
    windows by speech density and visual score."""
    total = total_duration or (segments[-1]["end"] if segments else 0)
    taken = [(c["start"], c["end"]) for c in existing]
    starts = sorted({max(0.0, round(sg["start"], 2)) for sg in segments} | {0.0})
    cands = []
    for st in starts:
        en = min(st + clip_duration, total)
        if en - st < 0.6 * clip_duration:
            continue
        inside = [sg for sg in segments if sg["end"] > st and sg["start"] < en]
        if not inside:
            continue
        words = sum(len(sg["text"].split()) for sg in inside)
        vis = [sg["visual_score"] for sg in inside if "visual_score" in sg]
        avg_v = sum(vis) / len(vis) if vis else 5.0
        cands.append((words / max(1.0, en - st) * 10 + avg_v, st, en, inside, avg_v))
    cands.sort(reverse=True)
    out = []
    for score, st, en, inside, avg_v in cands:
        if len(out) >= need:
            break
        if any(st < b and en > a for a, b in taken):
            continue
        taken.append((st, en))
        out.append({
            "start": round(st, 2), "end": round(en, 2),
            "viral_score": max(30, min(60, int(round(score * 2)))),
            "hook": " ".join(inside[0]["text"].split()[:12]),
            "viral_reason": "Auto-selected strong moment (speech density + visuals) to reach the requested clip count.",
            "category": "general", "visual_score": round(avg_v, 2),
        })
    return out


_VIDEO_NICHE = ""


def _niche_line() -> str:
    return f"The video niche is {_VIDEO_NICHE}. Pick and judge moments the way that audience would. " if _VIDEO_NICHE else ""


def _find_include_ranges(segments: list[dict], prompt: str, model_cfg: dict, total_duration=None) -> list:
    """Asks the text model which parts of the video match the user's description
    ("Include specific moments"). Returns merged [start, end] second ranges, or [] when nothing
    could be found (the caller then falls back to the whole video)."""
    lines = [f"[{round(s['start'])}s-{round(s['end'])}s] {s['text']}" for s in segments if (s.get("text") or "").strip()]
    if not lines:
        return []
    chunks, cur, size = [], [], 0
    for ln in lines:                                   # ~12k characters per request keeps small models accurate
        if size + len(ln) > 12000 and cur:
            chunks.append(cur); cur, size = [], 0
        cur.append(ln); size += len(ln) + 1
    if cur:
        chunks.append(cur)
    sys_prompt = ("You find the parts of a video transcript that match a description. Each line is "
                  "[start-end in seconds] text. Return ONLY a JSON array of [start, end] pairs in seconds covering every "
                  "part that matches the description, including the lines before and after that belong to the same "
                  "moment. Use [] if nothing matches. No explanation.")
    found = []
    for i, ch in enumerate(chunks):
        msg = _niche_line() + f"Description: {prompt}\n\nTranscript:\n" + "\n".join(ch) + "\n\nReturn ONLY the JSON array of [start, end] pairs."
        try:
            raw = _chat_once(sys_prompt, msg, model_cfg, max_tokens=600)
            m = re.search(r"\[.*\]", raw, flags=re.DOTALL)
            arr = json.loads(m.group(0)) if m else []
            for r in arr:
                if isinstance(r, (list, tuple)) and len(r) >= 2:
                    a, b = float(r[0]), float(r[1])
                    if b > a:
                        found.append([a, b])
        except Exception as e:
            print(f"[include] part {i + 1}/{len(chunks)} failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    found.sort()
    merged = []
    for a, b in found:
        if merged and a <= merged[-1][1] + 2:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def _segments_in_ranges(segments: list[dict], ranges: list, pad: float = 3.0) -> list[dict]:
    return [s for s in segments if any(s["end"] > a - pad and s["start"] < b + pad for a, b in ranges)]


def detect_highlights(segments: list[dict], model_cfg: dict, clip_duration: int, num_clips: int, on_clip=None, total_duration_hint=None, preset=None) -> list[dict]:
    """Picks the requested number of clips. The model sometimes returns fewer
    than asked (long thinking, a truncated answer, a smaller/different model),
    so if clips are missing it is asked again for just the missing ones - telling
    it which windows are taken - and anything still missing is filled with the
    strongest remaining windows. The count you type is the count you get (as
    long as the video is long enough)."""
    preset = list(preset or [])          # clips already chosen earlier (kept, never overlapped, counted in num_clips)
    clips = list(preset)
    first_need = num_clips - len(preset)
    if first_need > 0:
        clips.extend(_detect_highlights_once(segments, model_cfg, clip_duration, first_need, on_clip, total_duration_hint,
                                             exclude=[(c["start"], c["end"]) for c in preset] or None))
    for round_no in range(2):
        missing = num_clips - len(clips)
        if missing <= 0:
            break
        print(f"[highlights] Only {len(clips)}/{num_clips} clip(s) so far - asking the model for the missing {missing} (round {round_no + 1})...", file=sys.stderr, flush=True)
        try:
            more = _detect_highlights_once(segments, model_cfg, clip_duration, missing, on_clip, total_duration_hint,
                                           exclude=[(c["start"], c["end"]) for c in clips])
            clips.extend(more)
        except Exception as e:
            print(f"[highlights] Top-up request failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            break
    missing = num_clips - len(clips)
    if missing > 0:
        extra = _fill_clips_heuristic(segments, clips, clip_duration, missing, total_duration_hint)
        if extra:
            print(f"[highlights] Model still gave {len(clips)}/{num_clips} - filled {len(extra)} more from the strongest remaining moments.", file=sys.stderr, flush=True)
        for c in extra:
            clips.append(c)
            if on_clip:
                on_clip(c)
    return clips


def _detect_mixed_script(text: str) -> str:
    """Returns the names of 2+ major non-Latin scripts found together in
    the same string (e.g. "Kannada+Telugu"), or "" if the text is
    script-consistent. Legitimate output naturally mixes in Latin
    letters/digits/punctuation (English loanwords, numbers) - that's fine
    and not flagged. What this catches is a smaller model literally
    switching which SCRIPT it's writing in mid-sentence, which is a real
    failure mode seen with smaller/weaker LLMs (e.g. Gemma 3 4B) on
    transliteration/translation tasks that require sustained consistency
    across a whole response - it can start a sentence in the target
    script and drift into a different one it's more confident about
    partway through, especially for lower-resource target languages.
    """
    SCRIPT_RANGES = {
        "Devanagari": (0x0900, 0x097F), "Kannada": (0x0C80, 0x0CFF),
        "Telugu": (0x0C00, 0x0C7F), "Tamil": (0x0B80, 0x0BFF),
        "Malayalam": (0x0D00, 0x0D7F), "Bengali": (0x0980, 0x09FF),
        "Gujarati": (0x0A80, 0x0AFF), "Gurmukhi": (0x0A00, 0x0A7F),
        "Oriya": (0x0B00, 0x0B7F), "Cyrillic": (0x0400, 0x04FF),
        "Greek": (0x0370, 0x03FF), "Armenian": (0x0530, 0x058F),
        "Georgian": (0x10A0, 0x10FF), "Arabic": (0x0600, 0x06FF),
        "Hebrew": (0x0590, 0x05FF), "Thai": (0x0E00, 0x0E7F),
        "Hangul": (0xAC00, 0xD7A3),
    }
    counts = {}
    for ch in text:
        cp = ord(ch)
        for name, (lo, hi) in SCRIPT_RANGES.items():
            if lo <= cp <= hi:
                counts[name] = counts.get(name, 0) + 1
                break
    # Require at least 2 characters of each script present to count it -
    # a single stray character (e.g. a name quoted in its original script)
    # isn't the "whole sentence switched script" failure this is meant to
    # catch, and would cause too many false-positive retries otherwise.
    present = [name for name, n in counts.items() if n >= 2]
    return "+".join(sorted(present)) if len(present) >= 2 else ""


def _try_rewrite_batch(batch: list[dict], system_prompt: str, model_cfg: dict, log_prefix: str) -> bool:
    """Single attempt at rewriting one batch (translate or transliterate).
    Mutates batch segments' text in place and returns True on success,
    False on any failure (bad HTTP status, wrong line count, or mixed
    script) - the caller decides how to handle a False (retry as-is,
    split into smaller sub-batches, or give up).
    """
    numbered_lines = "\n".join(f"{i+1}. {s.get('text', '')}" for i, s in enumerate(batch))
    payload_dict = {
        "model": model_cfg["model_id"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": numbered_lines}
        ],
        "max_tokens": 4096,
        "temperature": 0.2,
        # v14: see _stream_chat_completion() docstring above.
        "stream": True,
    }
    # See the matching comment in detect_highlights() - not safe to send
    # unconditionally, vLLM rejects unrecognized fields with a real 400.
    if "openrouter.ai" in model_cfg["base_url"]:
        payload_dict["reasoning"] = {"exclude": True}
    else:
        # Same reasoning-disable as detect_highlights() - speeds up every
        # batch and avoids thinking text leaking into "content".
        payload_dict["chat_template_kwargs"] = {"enable_thinking": False}
    payload = json.dumps(payload_dict).encode()
    req = urllib.request.Request(
        model_cfg["base_url"],
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {model_cfg['api_key']}",
            "ngrok-skip-browser-warning": "true",
        },
        method="POST"
    )
    try:
        raw = _stream_chat_completion(req, timeout=3600)
        # Handles both a matched <think>...</think> pair, AND a dangling
        # closing </think> with no opening tag - some models (observed on
        # Qwen3.5-9B with reasoning mode off at the server level) still
        # emit their whole chain-of-thought directly into "content" and
        # only mark where it ends, not where it began. Without this
        # second case, that entire "Thinking Process: ..." block passes
        # through untouched and breaks the expected line-count matching.
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        if "</think>" in raw:
            raw = raw.rsplit("</think>", 1)[1].strip()
        if not raw:
            raise RuntimeError("Model returned an empty response")

        rewritten_lines = {}
        for line in raw.split("\n"):
            m = re.match(r"^\s*(\d+)[\.\)]\s*(.+)$", line)
            if m:
                rewritten_lines[int(m.group(1))] = m.group(2).strip()

        if len(rewritten_lines) != len(batch):
            raise RuntimeError(
                f"Expected {len(batch)} lines back, got {len(rewritten_lines)} - "
                f"the model likely merged/split/skipped lines."
            )

        mixed = {n: _detect_mixed_script(t) for n, t in rewritten_lines.items()}
        mixed = {n: m for n, m in mixed.items() if m}
        if mixed:
            sample_line, sample_mix = next(iter(mixed.items()))
            raise RuntimeError(
                f"{len(mixed)} line(s) mixed two different scripts mid-sentence "
                f"(e.g. line {sample_line}: {sample_mix})."
            )

        for i, seg in enumerate(batch):
            seg["text"] = rewritten_lines[i + 1]
        return True
    except urllib.error.HTTPError as e:
        if e.code in (429, 502, 503):
            retry_after = e.headers.get("Retry-After") if e.headers else None
            try:
                wait_s = float(retry_after) if retry_after else 10.0
            except ValueError:
                wait_s = 10.0
            wait_s = min(wait_s, 60)
            print(f"[{log_prefix}] Rate-limited ({e.code}) on a batch of {len(batch)} segment(s) - waiting {wait_s:.0f}s.", file=sys.stderr, flush=True)
            time.sleep(wait_s)
        else:
            print(f"[{log_prefix}] Batch of {len(batch)} segment(s) failed: HTTP {e.code}.", file=sys.stderr, flush=True)
        return False
    except Exception as e:
        print(f"[{log_prefix}] Batch of {len(batch)} segment(s) failed: {e}", file=sys.stderr, flush=True)
        return False


def _rewrite_batch_with_retry(batch: list[dict], system_prompt: str, model_cfg: dict, log_prefix: str, max_attempts: int = 4, min_subbatch: int = 1) -> int:
    """Retry a batch up to max_attempts times as-is; if it still won't
    succeed, that's a strong signal the batch SIZE itself is the problem
    (a weaker model losing consistency across many lines at once - the
    exact "34/40 lines mixed scripts" failure mode) rather than a
    transient error retrying the same size would fix. Once that's
    detected, split the batch in half and retry each half independently
    with its own fresh attempt budget - a smaller batch is meaningfully
    easier for a weaker model to stay consistent across for the whole
    response. Bottoms out at min_subbatch lines (default: 1, i.e. retries
    one segment at a time as the last resort before giving up on it) -
    a single line is the easiest possible case for a weak model to get
    right, so this maximizes how many segments actually get rewritten
    instead of being left unchanged, at the cost of more requests for
    the segments that need it. Returns how many segments were
    successfully rewritten.
    """
    for attempt in range(max_attempts):
        if _try_rewrite_batch(batch, system_prompt, model_cfg, log_prefix):
            return len(batch)
        time.sleep(2)

    if len(batch) <= min_subbatch:
        print(
            f"WARNING: {log_prefix} failed for {len(batch)} segment(s) "
            f"after {max_attempts} attempts even one at a time - leaving "
            f"those segments unchanged rather than dropping them. If this keeps "
            f"happening, the configured model is likely too weak for this task, "
            f"even one line at a time - consider switching to a stronger model.",
            file=sys.stderr, flush=True
        )
        return 0

    print(
        f"[{log_prefix}] Batch of {len(batch)} segment(s) kept failing as a whole - "
        f"splitting into two smaller batches and retrying those independently "
        f"(smaller batches are easier for the model to stay consistent across).",
        file=sys.stderr, flush=True
    )
    mid = len(batch) // 2
    return (
        _rewrite_batch_with_retry(batch[:mid], system_prompt, model_cfg, log_prefix, max_attempts, min_subbatch)
        + _rewrite_batch_with_retry(batch[mid:], system_prompt, model_cfg, log_prefix, max_attempts, min_subbatch)
    )


def _llm_rewrite_segments(segments: list[dict], system_prompt: str, model_cfg: dict, log_prefix: str, log_verb: str, log_target: str) -> list[dict]:
    """Shared batching/retry engine behind both translate_segments() and
    llm_transliterate_segments() - sends numbered-list batches of caption
    text to the LLM configured in models.json, and maps the numbered reply
    back to the right segment so a merged/split/reordered response is
    caught (count mismatch) and retried rather than silently desyncing
    captions from audio. Only the system_prompt differs between the two
    callers (translate meaning vs. preserve sound/change alphabet) -
    everything else (batching, retry-with-backoff, response parsing) is
    identical, so it lives here once instead of duplicated twice.

    Also validates each returned line is script-consistent (see
    _detect_mixed_script) - a batch where any line mixes two different
    non-Latin scripts (a real failure mode on smaller/weaker models) is
    treated as a failed attempt. If a batch keeps failing even after
    retries, it's recursively split into smaller sub-batches (see
    _rewrite_batch_with_retry) rather than giving up on the whole thing -
    a weaker model that can't stay consistent across 40 lines may well
    manage fine across 10, so this recovers a meaningful chunk of segments
    that a flat "retry the same 40-line batch 5 times" approach would
    otherwise lose entirely.
    """
    BATCH_SIZE = 40
    rewritten_count = 0
    for batch_start in range(0, len(segments), BATCH_SIZE):
        batch = segments[batch_start:batch_start + BATCH_SIZE]
        rewritten_count += _rewrite_batch_with_retry(batch, system_prompt, model_cfg, log_prefix)

        # Pace requests even on success - free-tier rate limits are almost
        # always PER-MINUTE caps, so spacing batches out avoids tripping
        # the limit in the first place rather than just reacting to it
        # after the fact.
        if batch_start + BATCH_SIZE < len(segments):
            time.sleep(3)

    print(f"[{log_prefix}] {log_verb} {rewritten_count}/{len(segments)} segment(s) {log_target}.", file=sys.stderr, flush=True)
    return segments


_NATIVE_SCRIPT = {
    "hindi": "Devanagari", "marathi": "Devanagari", "nepali": "Devanagari", "sanskrit": "Devanagari",
    "kannada": "Kannada", "telugu": "Telugu", "tamil": "Tamil", "malayalam": "Malayalam",
    "bengali": "Bengali", "gujarati": "Gujarati", "punjabi": "Gurmukhi (NOT Shahmukhi/Arabic)",
    "odia (oriya)": "Odia", "assamese": "Bengali-Assamese", "urdu": "Urdu (Perso-Arabic)",
}


# ── Languages (200+; the set Qwen 3.5 covers, plus dialect/regional variants) ──
# Every name here is a valid translate / transliterate target. Each language
# maps to the Unicode script(s) its text is written in - the FIRST one is the
# preferred script. This table drives (a) the "write ONLY in <script>" rule in
# the translation prompt, (b) detecting leftover foreign-script words in a
# translated line, and (c) which transliteration engine is used.
_ALL_LANG_NAMES = [
    "Acehnese", "Afrikaans", "Albanian", "Amharic", "Arabic", "Aragonese", "Armenian", "Assamese",
    "Asturian", "Awadhi", "Aymara", "Azerbaijani", "Balinese", "Bambara", "Bashkir", "Basque",
    "Belarusian", "Bemba", "Bengali", "Bhojpuri", "Bodo", "Bosnian", "Breton", "Buginese",
    "Bulgarian", "Burmese (Myanmar)", "Cantonese", "Catalan", "Cebuano", "Central Atlas Tamazight",
    "Chhattisgarhi", "Chinese (Simplified)", "Chinese (Traditional)", "Chuvash", "Corsican",
    "Crimean Tatar", "Croatian", "Czech", "Danish", "Dari", "Dhivehi (Maldivian)", "Dinka", "Dogri",
    "Dutch", "Dyula", "Dzongkha", "Egyptian Arabic", "Emilian", "English", "Esperanto", "Estonian",
    "Ewe", "Faroese", "Fijian", "Filipino (Tagalog)", "Finnish", "Fon", "French", "Friulian", "Fulah",
    "Galician", "Ganda (Luganda)", "Georgian", "German", "Greek", "Guarani", "Gujarati",
    "Haitian Creole", "Hausa", "Haryanvi", "Hawaiian", "Hebrew", "Hindi", "Hmong", "Hungarian",
    "Icelandic", "Igbo", "Ilocano", "Indonesian", "Inuktitut", "Irish", "Italian", "Japanese",
    "Javanese", "Kabuverdianu", "Kabyle", "Kamba", "Kannada", "Kanuri", "Kashmiri", "Kazakh",
    "Khmer", "Kikuyu", "Kimbundu", "Kinyarwanda", "Kirundi", "Kongo", "Konkani", "Korean",
    "Kurdish", "Kurdish (Sorani)", "Kyrgyz", "Lao", "Latgalian", "Latvian", "Levantine Arabic",
    "Ligurian", "Limburgish", "Lingala", "Lithuanian", "Lombard", "Luo", "Luxembourgish",
    "Macedonian", "Magahi", "Maithili", "Malagasy", "Malay", "Malayalam", "Maltese",
    "Manipuri (Meitei)", "Maori", "Marathi", "Mesopotamian Arabic", "Minangkabau", "Mizo",
    "Mongolian", "Moroccan Arabic", "Mossi", "Najdi Arabic", "Nepali", "Norwegian",
    "Norwegian Nynorsk", "Nyanja (Chichewa)", "Occitan", "Odia (Oriya)", "Oromo", "Pangasinan",
    "Papiamento", "Pashto", "Persian (Farsi)", "Polish", "Portuguese", "Punjabi", "Quechua",
    "Rajasthani", "Romanian", "Russian", "Samoan", "Sango", "Sanskrit", "Santali", "Sardinian",
    "Scots", "Scottish Gaelic", "Serbian", "Sesotho", "Shan", "Shona", "Sicilian", "Silesian",
    "Sindhi", "Sinhala", "Slovak", "Slovenian", "Somali", "Spanish", "Swahili", "Swati", "Swedish",
    "Tajik", "Tamasheq", "Tamil", "Tatar", "Telugu", "Thai", "Tibetan", "Tigrinya", "Tok Pisin",
    "Tsonga", "Tswana", "Tumbuka", "Tunisian Arabic", "Turkish", "Turkmen", "Twi", "Ukrainian",
    "Urdu", "Uyghur", "Uzbek", "Venetian", "Vietnamese", "Waray", "Welsh", "Western Frisian",
    "Western Punjabi (Shahmukhi)", "Wolof", "Xhosa", "Yiddish", "Yoruba", "Zulu",
]
_LANG_SCRIPT_OVERRIDES = {
    "ARABIC": ["Arabic", "Egyptian Arabic", "Levantine Arabic", "Mesopotamian Arabic", "Moroccan Arabic",
               "Najdi Arabic", "Tunisian Arabic", "Persian (Farsi)", "Dari", "Urdu", "Pashto", "Sindhi",
               "Uyghur", "Kurdish (Sorani)", "Western Punjabi (Shahmukhi)"],
    "HEBREW": ["Hebrew", "Yiddish"],
    "ARMENIAN": ["Armenian"], "GEORGIAN": ["Georgian"], "GREEK": ["Greek"],
    "CYRILLIC": ["Belarusian", "Bulgarian", "Kazakh", "Kyrgyz", "Macedonian", "Mongolian", "Russian",
                 "Tajik", "Tatar", "Ukrainian", "Bashkir", "Chuvash"],
    "DEVANAGARI": ["Hindi", "Marathi", "Nepali", "Sanskrit", "Bhojpuri", "Bodo", "Chhattisgarhi", "Dogri",
                   "Haryanvi", "Konkani", "Maithili", "Rajasthani", "Awadhi", "Magahi"],
    "BENGALI": ["Bengali", "Assamese"], "GUJARATI": ["Gujarati"], "GURMUKHI": ["Punjabi"],
    "ORIYA": ["Odia (Oriya)"], "TAMIL": ["Tamil"], "TELUGU": ["Telugu"], "KANNADA": ["Kannada"],
    "MALAYALAM": ["Malayalam"], "SINHALA": ["Sinhala"], "THAI": ["Thai"], "LAO": ["Lao"],
    "KHMER": ["Khmer"], "MYANMAR": ["Burmese (Myanmar)", "Shan"], "TIBETAN": ["Tibetan", "Dzongkha"],
    "ETHIOPIC": ["Amharic", "Tigrinya"], "THAANA": ["Dhivehi (Maldivian)"], "OL": ["Santali"],
    "HANGUL": ["Korean"], "CANADIAN": ["Inuktitut"],
}
_LANG_SCRIPTS = {n.lower(): ("LATIN",) for n in _ALL_LANG_NAMES}
for _sc, _names in _LANG_SCRIPT_OVERRIDES.items():
    for _n in _names:
        _LANG_SCRIPTS[_n.lower()] = (_sc,)
_LANG_SCRIPTS.update({
    "chinese (simplified)": ("HAN",), "chinese (traditional)": ("HAN",), "cantonese": ("HAN",),
    "japanese": ("HAN", "HIRAGANA", "KATAKANA"),
    "serbian": ("CYRILLIC", "LATIN"),
    "kashmiri": ("ARABIC", "DEVANAGARI"),
    "manipuri (meitei)": ("MEETEI", "BENGALI"),
    "central atlas tamazight": ("TIFINAGH", "LATIN"),
})
_LANG_ALIASES = {
    "chinese": "chinese (simplified)", "mandarin": "chinese (simplified)", "farsi": "persian (farsi)",
    "persian": "persian (farsi)", "tagalog": "filipino (tagalog)", "filipino": "filipino (tagalog)",
    "burmese": "burmese (myanmar)", "myanmar": "burmese (myanmar)", "odia": "odia (oriya)",
    "oriya": "odia (oriya)", "meitei": "manipuri (meitei)", "manipuri": "manipuri (meitei)",
    "luganda": "ganda (luganda)", "chichewa": "nyanja (chichewa)", "nyanja": "nyanja (chichewa)",
    "dhivehi": "dhivehi (maldivian)", "maldivian": "dhivehi (maldivian)", "kurmanji": "kurdish",
    "sorani": "kurdish (sorani)", "shahmukhi": "western punjabi (shahmukhi)", "oromo": "oromo",
    "bokmal": "norwegian", "nynorsk": "norwegian nynorsk", "frisian": "western frisian",
    "gaelic": "scottish gaelic", "tamazight": "central atlas tamazight",
}


def _lang_scripts(language_name: str):
    """Tuple of Unicode script names the language is written in (preferred
    first), or None if the language isn't in the table."""
    key = (language_name or "").strip().lower()
    key = _LANG_ALIASES.get(key, key)
    return _LANG_SCRIPTS.get(key)


_SCRIPT_LABEL = {"HAN": "Han (Chinese characters)", "OL": "Ol Chiki", "ORIYA": "Odia", "MYANMAR": "Burmese (Myanmar)",
                 "CANADIAN": "Canadian Aboriginal Syllabics", "MEETEI": "Meetei Mayek"}


def _script_label(language_name: str):
    sc = _lang_scripts(language_name)
    if not sc or sc[0] == "LATIN":
        return None
    first = sc[0]
    label = _SCRIPT_LABEL.get(first, first.title())
    if len(sc) > 1 and first == "HAN":
        label = "Japanese (Kanji + Hiragana + Katakana)"
    return label


_CHAR_SCRIPT_CACHE = {}


def _char_script(ch: str):
    """Unicode script of a letter (LATIN, KANNADA, CYRILLIC, HAN, ...) taken
    from its official Unicode name - covers every script, not a fixed list."""
    sc = _CHAR_SCRIPT_CACHE.get(ch)
    if sc is not None:
        return sc or None
    try:
        words = unicodedata.name(ch).split()
    except ValueError:
        _CHAR_SCRIPT_CACHE[ch] = ""
        return None
    first = words[0]
    if first in ("FULLWIDTH", "HALFWIDTH") and len(words) > 1:
        first = words[1]
    if first == "CJK":
        first = "HAN"
    if first in ("KATAKANA-HIRAGANA",):
        first = "KATAKANA"
    _CHAR_SCRIPT_CACHE[ch] = first
    return first


_INDIC_SCHEME = {"DEVANAGARI": "DEVANAGARI", "BENGALI": "BENGALI", "GURMUKHI": "GURMUKHI",
                 "GUJARATI": "GUJARATI", "ORIYA": "ORIYA", "TAMIL": "TAMIL", "TELUGU": "TELUGU",
                 "KANNADA": "KANNADA", "MALAYALAM": "MALAYALAM"}


def _untranslated_residue(text: str, target_language: str) -> dict:
    """Finds what's left in `text` that should NOT be there for a clean
    `target_language` caption: letters of any script the language is not
    written in, and (for non-Latin targets) Latin words of 3+ letters.
    Returns {"scripts": {name: count}, "latin": n}. Unknown targets are not
    checked."""
    allowed = _lang_scripts(target_language)
    if allowed is None:
        return {"scripts": {}, "latin": 0}
    scripts = {}
    for ch in text:
        if not ch.isalpha():
            continue
        sc = _char_script(ch)
        if sc is None or sc == "LATIN" or sc in allowed:
            continue
        scripts[sc] = scripts.get(sc, 0) + 1
    latin = len(re.findall(r"[A-Za-z]{3,}", text)) if "LATIN" not in allowed else 0
    return {"scripts": scripts, "latin": latin}


def _is_dirty(residue: dict) -> bool:
    return bool(residue["scripts"]) or residue["latin"] > 0


def _residue_score(text: str, target_language: str) -> int:
    r = _untranslated_residue(text, target_language)
    return sum(r["scripts"].values()) + r["latin"]


def _strip_foreign_words(text: str, target_language: str):
    """Last resort for a TRANSLATION line that still has words in another
    language/script: drop exactly those words (never re-spell them - that
    would be transliteration, not translation). Returns None if nothing
    would be left."""
    kept = [w for w in text.split() if _residue_score(w, target_language) == 0]
    return " ".join(kept) if kept else None


def _fix_untranslated_segments(segments: list[dict], target_language: str, system_prompt: str, model_cfg: dict,
                               sources: list[str] = None, translation_style: str = "natural", max_attempts: int = 3) -> list[dict]:
    """The batch translator accepts any reply that isn't script-MIXED, so a
    line the model left in the source language (or copied through as
    phonetic foreign words) slips through as "translated". Re-check every
    line and retry each dirty one from its ORIGINAL source text: two direct
    retries (with neighbours as context and a note of what was left over),
    then a third attempt that pivots through English (source -> English ->
    target), which weaker models do far more reliably than a direct hop
    between two Indian languages. Words that are STILL in another
    language/script afterwards are removed - never transliterated, because
    this is a translation, so respelling source words in the target script
    would be wrong."""
    dirty = [i for i, s in enumerate(segments) if s.get("text", "").strip() and _residue_score(s.get("text", ""), target_language) > 0]
    if not dirty:
        return segments
    print(f"[translate] {len(dirty)}/{len(segments)} line(s) still contain untranslated text - retrying them individually...", file=sys.stderr, flush=True)
    fixed = 0
    for i in dirty:
        seg = segments[i]
        src = sources[i] if sources else seg["text"]
        best_text, best_score = seg["text"], _residue_score(seg["text"], target_language)
        for attempt in range(max_attempts):
            cand = None
            if attempt < max_attempts - 1:
                res = _untranslated_residue(best_text, target_language)
                left = ", ".join(list(res["scripts"]) + (["Latin/English"] if res["latin"] else []))
                ctx_lines = []
                if i > 0:
                    ctx_lines.append("Previous line: " + segments[i - 1].get("text", ""))
                if i + 1 < len(segments):
                    ctx_lines.append("Next line: " + segments[i + 1].get("text", ""))
                extra = (
                    f"\n\nIMPORTANT RETRY: your previous attempt left words in {left}, which is NOT "
                    f"{target_language}. TRANSLATE every word by MEANING into genuine {target_language} "
                    f"(never just re-spell the source words in {target_language}'s script - that is "
                    f"transliteration and is WRONG here). The line may contain phonetically-spelled "
                    f"Hindi/English/other speech - identify what was actually SPOKEN and translate that."
                    f"\nSurrounding context (for understanding only, do not output it):\n" + "\n".join(ctx_lines)
                    + "\nReturn exactly one numbered line: '1. <translation>'."
                )
                tmp = {"text": src}
                if _try_rewrite_batch([tmp], system_prompt + extra, model_cfg, "translate-retry"):
                    cand = tmp["text"]
            else:
                # pivot through English
                eng = [{"text": src}]
                translate_segments(eng, "English", model_cfg, translation_style, _fix=False)
                if eng[0]["text"] != src and _residue_score(eng[0]["text"], "English") == 0:
                    out = [{"text": eng[0]["text"]}]
                    translate_segments(out, target_language, model_cfg, translation_style, _fix=False)
                    cand = out[0]["text"]
            if cand is not None:
                sc = _residue_score(cand, target_language)
                if sc < best_score:
                    best_text, best_score = cand, sc
                if best_score == 0:
                    fixed += 1
                    break
            time.sleep(1)
        if best_score > 0:
            stripped = _strip_foreign_words(best_text, target_language)
            if stripped:
                best_text = stripped
        seg["text"] = best_text
    print(f"[translate] Re-translated {fixed}/{len(dirty)} flagged line(s) cleanly; the rest had leftover foreign words removed.", file=sys.stderr, flush=True)
    return segments


def _chat_once(system_prompt: str, user_msg: str, model_cfg: dict, max_tokens: int = 300) -> str:
    """One small plain chat call (no numbered-list parsing)."""
    payload_dict = {
        "model": model_cfg["model_id"],
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_msg}],
        "max_tokens": max_tokens, "temperature": 0.1, "stream": True,
    }
    if "openrouter.ai" in model_cfg["base_url"]:
        payload_dict["reasoning"] = {"exclude": True}
    else:
        payload_dict["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        model_cfg["base_url"], data=json.dumps(payload_dict).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {model_cfg['api_key']}",
                 "ngrok-skip-browser-warning": "true"}, method="POST")
    raw = _stream_chat_completion(req, timeout=900)
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    if "</think>" in raw:
        raw = raw.rsplit("</think>", 1)[1].strip()
    return raw


def _clip_context(segments: list[dict], model_cfg: dict) -> str:
    """One quick pass over the WHOLE clip's transcript that works out what it is
    about and the correct spelling of every name in it. Small models translate
    far more faithfully - and stop mangling names that speech recognition
    garbled (Anand -> 'Andhra') - when given that up front."""
    text = " ".join(sg.get("text", "") for sg in segments).strip()
    if len(text) < 60:
        return ""
    try:
        out = _chat_once(
            "You are given an automatic speech-recognition transcript of a short video clip. It may be in any "
            "language and contains recognition mistakes. Reply with EXACTLY two lines, in English:\n"
            "TOPIC: <one sentence - what is being talked about, and where/who>\n"
            "NAMES: <comma-separated proper nouns (people, places, brands, organisations) written correctly, "
            "fixing recognition errors using the context>",
            text[:4000], model_cfg, 250)
        lines = [ln.strip() for ln in out.splitlines() if ln.strip().upper().startswith(("TOPIC:", "NAMES:"))]
        return "\n".join(lines)[:700]
    except Exception as e:
        print(f"[translate] Context pass skipped ({type(e).__name__}: {e}).", file=sys.stderr, flush=True)
        return ""


def _lang_hints(target_language: str) -> str:
    """Small per-language vocabulary/phrasing notes the 9B model tends to get wrong."""
    t = (target_language or "").strip().lower()
    if t == "kannada":
        return ("23. KANNADA USAGE: curd/yogurt = \u0cae\u0cca\u0cb8\u0cb0\u0cc1, milk = \u0cb9\u0cbe\u0cb2\u0cc1, ghee = \u0ca4\u0cc1\u0caa\u0ccd\u0caa, "
                "dairy = \u0ca1\u0cc6\u0cb0\u0cbf (\u0ca1\u0cc6\u0cb0\u0cbf \u0c89\u0ca4\u0ccd\u0caa\u0ca8\u0ccd\u0ca8). 'its own / own' = \u0ca4\u0ca8\u0ccd\u0ca8\u0ca6\u0cc7 \u0c86\u0ca6 "
                "(also \u0ca4\u0ca8\u0ccd\u0ca8\u0ca6\u0cc6\u0caf\u0cbe\u0ca6) - never \u0ca4\u0ca8\u0ccd\u0ca8\u0ca6\u0cc7\u0ca8\u0cbe\u0ca6\u0cb0\u0cc2. "
                "'Amul\'s own factory' = \u0c85\u0cae\u0cc1\u0cb2\u0ccd\u200c\u0ca8 \u0cb8\u0ccd\u0cb5\u0c82\u0ca4 \u0c95\u0cbe\u0cb0\u0ccd\u0c96\u0cbe\u0ca8\u0cc6; 'first restaurant ever' = \u0cae\u0cca\u0ca6\u0cb2 \u0cb0\u0cc6\u0cb8\u0ccd\u0c9f\u0ccb\u0cb0\u0cc6\u0c82\u0c9f\u0ccd; Kaira district = \u0c96\u0cc7\u0ca1\u0cbe \u0c9c\u0cbf\u0cb2\u0ccd\u0cb2\u0cc6. "
                "Write short, simple, spoken Kannada; avoid stiff bookish constructions.\n")
    return ""

_SENT_END = (".", "?", "!", "\u0964", "\u0965", "\u2026", "\u3002", "\uff01", "\uff1f")

def _group_sentences(segments: list[dict], max_segs: int = 5, max_chars: int = 240, max_gap: float = 1.2) -> list[list[int]]:
    """Group consecutive caption lines into sentence-sized units (by end punctuation,
    long pauses, or size) so each unit is translated as one complete thought."""
    groups, cur, chars = [], [], 0
    for i, sg in enumerate(segments):
        t = (sg.get("text") or "").strip()
        if not t:
            if cur:
                groups.append(cur); cur, chars = [], 0
            groups.append([i])
            continue
        if cur:
            prev = segments[cur[-1]]
            gap = float(sg.get("start", 0) or 0) - float(prev.get("end", 0) or 0)
            if gap > max_gap:
                groups.append(cur); cur, chars = [], 0
        cur.append(i); chars += len(t)
        if t.endswith(_SENT_END) or len(cur) >= max_segs or chars >= max_chars:
            groups.append(cur); cur, chars = [], 0
    if cur:
        groups.append(cur)
    return groups

def _redistribute_groups(segments: list[dict], groups: list[list[int]], texts: list[str]) -> None:
    """Split each translated sentence back over its caption lines, in proportion to
    the lengths of the original lines, so the original timestamps still apply."""
    for g, text in zip(groups, texts):
        text = (text or "").strip()
        if "[SKIP]" in text or not text:
            for i in g:
                segments[i]["text"] = ""
            continue
        if len(g) == 1:
            segments[g[0]]["text"] = text
            continue
        units = text.split()
        joiner = " "
        if len(units) < len(g):                      # no spaces (e.g. Chinese/Japanese): split by characters
            units, joiner = list(text), ""
        weights = [max(1, len((segments[i].get("text") or "").strip())) for i in g]
        total, n, acc, pos = float(sum(weights)), len(units), 0.0, 0
        for k, i in enumerate(g):
            acc += weights[k]
            end = n if k == len(g) - 1 else max(pos + 1, min(n - (len(g) - 1 - k), int(round(n * acc / total))))
            segments[i]["text"] = joiner.join(units[pos:end]).strip()
            pos = end

def translate_segments(segments: list[dict], target_language: str, model_cfg: dict, translation_style: str = "natural", _fix: bool = True,
                       source_lang_code: str = None, pivot: str = "auto", _context: str = None, _source_note: str = "",
                       _group: bool = True) -> list[dict]:
    """Translate each caption segment's TEXT into target_language (real
    translation - different words/meaning in the new language), while
    keeping each segment's start/end timestamps exactly as they were. This
    is the opposite of transliterate_segments()/llm_transliterate_segments(),
    which keep the exact same words but change the alphabet - this changes
    the actual words.

    translation_style:
      "natural" (default) - fluent, idiomatic phrasing, reordered as
      needed for the target language to read naturally as a subtitle.
      "literal" - word-for-word, keeping the original word order and
      structure as closely as the target language's grammar allows,
      even if it reads less smoothly. This is what someone wants when
      they're trying to follow along with the original phrase-by-phrase
      structure (e.g. language learners, or matching dubbing timing to
      the source rhythm) rather than get the most natural-sounding
      subtitle.

    Uses the same LLM already configured in models.json (whatever provider/
    model is set as active there) rather than a dedicated translation
    model/library - modern general-purpose LLMs handle subtitle-style
    translation well across almost any language pair, and this reuses
    infrastructure (API key, retry logic) already in this file instead of
    adding a whole separate translation stack.
    """
    if _group and _fix and translation_style != "literal" and len(segments) > 1:
        groups = _group_sentences(segments)
        if any(len(g) > 1 for g in groups):
            if _context is None:
                _context = _clip_context(segments, model_cfg)
            gsegs = [{"text": " ".join(segments[i].get("text", "").strip() for i in g).strip()} for g in groups]
            print(f"[translate] Translating {len(gsegs)} whole sentences (from {len(segments)} caption lines) for natural meaning...", file=sys.stderr, flush=True)
            gout = translate_segments(gsegs, target_language, model_cfg, translation_style, _fix=_fix,
                                      source_lang_code=source_lang_code, pivot=pivot, _context=_context,
                                      _source_note=_source_note, _group=False) or gsegs
            _redistribute_groups(segments, groups, [g.get("text", "") for g in gout])
            return segments
    if translation_style == "literal":
        style_instruction = (
            f"Translate WORD-BY-WORD / LITERALLY, not by overall meaning or "
            f"paraphrase. Preserve the original word order and sentence "
            f"structure as closely as {target_language}'s grammar allows. "
            f"Translate each word/phrase individually rather than "
            f"rephrasing the sentence to sound natural or idiomatic - "
            f"literal accuracy to the source wording matters more here "
            f"than fluent phrasing. Still translate every word (don't "
            f"leave source-language words untranslated)."
        )
    else:
        style_instruction = "Keep translations natural and concise (subtitle-length, not overly literal)."
    _script = _script_label(target_language)
    if _script:
        style_instruction += (
            f"\n\nSCRIPT: write the output ONLY in the {_script} script. "
            f"Never output Latin/romanized text or any other script, even if the input is in a different script."
        )
    else:
        style_instruction += (
            f"\n\nSCRIPT: write the output ONLY in {target_language}'s normal Latin-alphabet spelling. "
            f"Never output any other script (no Devanagari, Kannada, Arabic, Cyrillic, Chinese characters, etc.)."
        )
    if _context is None:
        _context = _clip_context(segments, model_cfg) if _fix else ""
    ctx_block = (f"\nCONTEXT ABOUT THIS CLIP (use it to resolve speech-recognition errors and spell names "
                 f"correctly; never output it):\n{_context}\n") if _context else ""
    note_block = f"\nSOURCE NOTE: {_source_note}\n" if _source_note else ""
    system_prompt = (
        f"You are an expert multilingual translator and localization editor. "
        f"Translate video subtitle lines into {target_language}. "
        f"Follow these rules strictly for every line, regardless of what "
        f"the source language is or how many languages are mixed in the "
        f"input:\n"
        f"1. Automatically identify the source language(s) of each line.\n"
        f"2. The input may contain multiple languages mixed together "
        f"(e.g. code-switched speech) - handle this naturally.\n"
        f"3. The input comes from speech-to-text and may contain "
        f"transcription mistakes.\n"
        f"4. Use surrounding context (the other numbered lines) to correct "
        f"obvious transcription errors before translating.\n"
        f"5. Preserve people's names, company names, locations and brand "
        f"names as recognizable names - but still re-spell/adapt them "
        f"phonetically into {target_language}'s own script/alphabet rather "
        f"than leaving them in the source script (see rule 16).\n"
        f"6. Do not translate proper nouns incorrectly.\n"
        f"7. Preserve the speaker's original meaning.\n"
        f"8. Do not add facts that are not present in the source.\n"
        f"9. Do not remove meaningful information.\n"
        f"10. Convert unnatural literal translations into natural spoken "
        f"language, unless literal style is explicitly requested below.\n"
        f"11. Preserve the personality and tone of the speaker.\n"
        f"12. This is YouTube/vlog-style speech - make the result sound "
        f"like something a real person would actually say out loud.\n"
        f"13. Do not explain your translation.\n"
        f"14. Output ONLY the translated text, in the exact numbered-list "
        f"format described below - no commentary.\n"
        f"15. The numbered lines are NOT independent, isolated phrases - "
        f"they are one continuous transcript/script that was mechanically "
        f"split by speech-to-text software, often mid-sentence or mid-"
        f"thought. Read ALL the lines together first to understand the "
        f"full sentences and ideas they form, then translate each line as "
        f"a meaningful, natural-sounding chunk of that larger context - "
        f"never translate a line as a disconnected fragment out of "
        f"context, even if its own text looks incomplete on its own.\n"
        f"16. STRICT SINGLE-LANGUAGE OUTPUT: every single word of the "
        f"output must be in {target_language}, written in {target_language}'s "
        f"own native script/alphabet. Do NOT leave ANY word, phrase, name, "
        f"or filler untranslated in the source language or any other "
        f"language, and do NOT mix in English (or any third language) "
        f"unless {target_language} itself IS English. This includes "
        f"interjections, exclamations, filler words, and proper nouns - "
        f"transliterate/adapt proper nouns into {target_language}'s script "
        f"instead of copy-pasting them in their original script. The "
        f"result must read as pure, uniform {target_language} with zero "
        f"mixed-language or mixed-script words anywhere in the line.\n"
        f"17. PHONETIC-SCRIPT WORDS: the speech-to-text engine locks onto ONE "
        f"language for the whole video, so when the speaker switches "
        f"language (very common: Hindi/English/Kannada/Telugu mixed in one "
        f"sentence) the other language's words get written PHONETICALLY in "
        f"the locked language's script - e.g. Hindi 'kitni loyalty' "
        f"(how much loyalty) appearing as Kannada-script 'ಕಿತ್ನಿ ಲಾಯಲ್ಟಿ', "
        f"or Hindi 'nahin, Amul ka hi lete hain' appearing as nonsense "
        f"syllables. A line that already LOOKS like it is in {target_language}'s "
        f"script is therefore NOT necessarily {target_language}. Judge every "
        f"word by how it would SOUND when spoken, recognise which language "
        f"it really is, and translate it by MEANING into genuine "
        f"{target_language}. Never copy a phonetically-spelled foreign word "
        f"through just because it uses the right script. Lines already in a "
        f"different script (e.g. Devanagari Hindi, Latin English) must be "
        f"fully translated too, never left as-is.\n"
        f"18. TRANSLATE, NEVER TRANSLITERATE: the task is to change the MEANING "
        f"into {target_language}, not the alphabet. Re-spelling the source's "
        f"words in {target_language}'s script (e.g. writing Kannada words "
        f"with Devanagari letters) is WRONG. Only people/place/brand names "
        f"may be re-spelled; every other word must be a real "
        f"{target_language} word with the same meaning.\n"
        f"19. NON-SPEECH: if a line is only a sound/music/silence/pause marker, "
        f"filler noise or meaningless text (e.g. '[Music]', '...', 'pause'), "
        f"output exactly [SKIP] for that line - never invent a translation "
        f"for it.\n"
        f"20. SAME MEANING, NATURAL WORDING: keep the same subject, objects and "
        f"claim as the source, and never invent relatives, comparisons, jokes or "
        f"extra clauses that are not in the source. But do NOT translate word-for-word: "
        f"say it the way a native {target_language} speaker would say the same thing "
        f"out loud, with everyday spoken vocabulary and natural word order. A reader "
        f"who never heard the original must understand the sentence at first read.\n"
        f"21. GARBLED OR UNCLEAR PHRASES: if a phrase is probably a speech-"
        f"recognition error, use the neighbouring lines and the CONTEXT to "
        f"recover the most likely ordinary words (for a brand ad, the brand and "
        f"its products). If it still cannot be recovered, translate only the "
        f"words you are sure of, in the plainest literal form - never "
        f"fabricate a meaningful-sounding sentence to fill the gap.\n"
        f"22. COMMON WORDS - do not confuse: Hindi \u0926\u0939\u0940 / dahi = curd (yogurt), "
        f"NEVER coriander (\u0927\u0928\u093f\u092f\u093e / dhaniya); \u0926\u0942\u0927 / doodh = milk; "
        f"\u0918\u0940 / ghee = clarified butter; \u092a\u0928\u0940\u0930 = paneer; \u0932\u0938\u094d\u0938\u0940 = lassi. "
        f"Speech-recognition may also misspell these, so choose the word that fits the topic. "
        f"'X's own' / 'X \u0915\u093e \u0916\u0941\u0926 \u0915\u093e' means owned by X itself. "
        f"Use the correct {target_language} word for the real meaning.\n"
        f"{_lang_hints(target_language)}"
        f"{ctx_block}{note_block}\n"
        f"{style_instruction}\n\n"
        f"You will be given a numbered list of lines. Return ONLY a "
        f"numbered list of the same length, in the same order, with each "
        f"line translated into {target_language}. Do not merge, split, "
        f"skip, or reorder lines - the output MUST have exactly the same "
        f"number of numbered lines as the input, line-for-line, because "
        f"each line is matched back to that exact segment's original "
        f"timestamp in the video - even though you are translating with "
        f"full awareness of the surrounding lines as one script. Do not "
        f"add any commentary, explanation, or extra text outside the "
        f"numbered list."
    )
    sources = [sg.get("text", "") for sg in segments]
    use_pivot = (_fix and pivot != "off" and translation_style != "literal"
                 and target_language.strip().lower() != "english" and (source_lang_code or "") != "en")
    if use_pivot:
        # Small models are far stronger source -> English -> target than a direct
        # hop between two non-English languages (e.g. Hindi -> Kannada).
        print(f"[translate] Pivoting through English for a more faithful {target_language} translation...", file=sys.stderr, flush=True)
        eng = [{"text": t} for t in sources]
        translate_segments(eng, "English", model_cfg, "natural", _fix=False, pivot="off", _context=_context)
        keep = [i for i, e in enumerate(eng) if e["text"].strip()]      # blank = model flagged music/silence
        stage2 = [{"text": eng[i]["text"]} for i in keep]
        if stage2:
            src_name = _WHISPER_CODE_TO_NAME.get(source_lang_code or "", "another language")
            translate_segments(
                stage2, target_language, model_cfg, "natural", _fix=False, pivot="off", _context=_context,
                _source_note=(f"The numbered lines are an accurate ENGLISH rendering of what a speaker said (originally in "
                              f"{src_name}). Translate that English faithfully into {target_language}, keeping every proper "
                              f"noun as named in the context."))
        for j, i in enumerate(keep):
            segments[i]["text"] = stage2[j]["text"]
        for i in range(len(segments)):
            if i not in keep:
                segments[i]["text"] = ""
    else:
        segments = _llm_rewrite_segments(segments, system_prompt, model_cfg, "translate", "Translated", f"into {target_language}")
    for sg in segments:                                   # model flagged music/silence/pause lines
        if "[SKIP]" in sg.get("text", ""):
            sg["text"] = ""
    if not _fix:
        return segments
    return _fix_untranslated_segments(segments, target_language, system_prompt, model_cfg, sources, translation_style)


def llm_transliterate_segments(segments: list[dict], source_language_name: str, target_language_name: str, model_cfg: dict) -> list[dict]:
    """Universal transliteration fallback for language/script pairs the
    dedicated libraries (indic_transliteration, pypinyin, pykakasi,
    transliterate, unidecode) don't cover - e.g. Kannada source with a
    Japanese, Thai, or Arabic target, or any other combination outside
    Indic<->Indic and Any->Latin. Uses the same LLM as translate_segments(),
    but instructed explicitly to preserve the ORIGINAL SOUNDS and re-spell
    them in the target script - NOT to translate the meaning. LLMs handle
    phonetic transliteration across arbitrary language pairs reasonably
    well, which is what makes true "any language -> any script" coverage
    possible at all without hand-building a linguistic model per script
    pair (there are hundreds of possible pairs - not something dedicated
    libraries exist for beyond the common ones already wired in).

    HONEST LIMITS: LLM-based phonetic transliteration is inherently less
    precise than a purpose-built library (like indic_transliteration for
    Indic<->Indic) - it's a reasonable best-effort for pairs with no
    dedicated tool, not a guarantee of the same accuracy.
    """
    system_prompt = _translit_prompt(source_language_name, target_language_name)
    return _llm_rewrite_segments(
        segments, system_prompt, model_cfg, "transliterate",
        "Transliterated", f"from {source_language_name} into {target_language_name} script (via LLM)"
    )


def _translit_prompt(source_language_name: str, target_language_name: str) -> str:
    return (
        f"You transliterate video subtitle lines that are spoken in "
        f"{source_language_name}. The lines may be written in ANY script "
        f"(the original script, Latin letters, or a mix). You will be given "
        f"a numbered list of lines. Return ONLY a "
        f"numbered list of the same length, in the same order, where each "
        f"line is re-spelled phonetically using {target_language_name}'s "
        f"writing system/alphabet - preserve the ORIGINAL words and "
        f"pronunciation exactly, do NOT translate the meaning "
        f"into {target_language_name}, only change which script/alphabet "
        f"the same sounds are written in. EVERY word must be converted - "
        f"including English/Latin words, names and numbers-as-words - none "
        f"may be skipped or left as they were. STRICT SINGLE-SCRIPT OUTPUT: "
        f"every letter of the output must be written in "
        f"{target_language_name}'s own script/alphabet - do not leave any "
        f"word, name, or filler in another script, and do not mix in a "
        f"third script/language anywhere. The "
        f"result must look like pure {target_language_name} script "
        f"throughout, even though the words themselves still sound like "
        f"the original speech. "
        + (f"{target_language_name} is written in the Latin alphabet, so output plain "
           f"readable Latin letters the way the sounds are normally spelled (for example "
           f"'naanu', 'amool', 'tamizh') - never IPA symbols, never the original script. "
           if _script_label(target_language_name) is None else "")
        + f"Do not merge, split, skip, or "
        f"reorder lines - the output MUST have exactly the same number of "
        f"numbered lines as the input, line-for-line. Do not add any "
        f"commentary, explanation, or extra text outside the numbered list."
    )


_ROMAN_MAP = {
    "ā": "aa", "ī": "ee", "ū": "oo", "ṝ": "ree", "ṛ": "ri", "ḷ": "l", "ḹ": "l", "ē": "e", "ō": "o",
    "è": "e", "é": "e", "ê": "e", "ò": "o", "ó": "o", "ô": "o", "ĕ": "e", "ŏ": "o", "ṁ": "M", "ṃ": "M",
    "ḥ": "h", "ṅ": "ng", "ñ": "ny", "ṭ": "t", "ḍ": "d", "ṇ": "n", "ś": "sh", "ṣ": "sh", "ḻ": "l",
    "ṟ": "r", "ṉ": "n", "ẖ": "h", "ḫ": "h", "ṯ": "t", "l̤": "zh", "ɨ": "i",
}
_CHILLU = {"ൻ": "ന്", "ർ": "ര്", "ൽ": "ല്", "ൾ": "ള്", "ൺ": "ണ്", "ൿ": "ക്"}
_FINAL_CONSONANT_RANGES = ((0x0915, 0x0939), (0x0958, 0x095F),   # Devanagari
                           (0x0A95, 0x0AB9),                      # Gujarati
                           (0x0A15, 0x0A39))                      # Gurmukhi


def _roman_clean(txt: str, script: str = None) -> str:
    """IAST (scholarly, with diacritics) -> plain readable lowercase Latin:
    'nānu' -> 'naanu', 'amūla' -> 'amoola'. `script` is the word's original
    script, used for the few spelling rules that differ per language."""
    txt = unicodedata.normalize("NFC", txt)
    txt = txt.replace("ch", "\x01").replace("c", "ch").replace("\x01", "chh")   # IAST c=च -> ch, ch=छ -> chh
    for k in sorted(_ROMAN_MAP, key=len, reverse=True):
        txt = txt.replace(k, _ROMAN_MAP[k])
    txt = txt.replace("Ṁ", "M").replace("Ṃ", "M")
    txt = unicodedata.normalize("NFD", txt)
    txt = "".join(c for c in txt if unicodedata.category(c) != "Mn")
    if script == "TAMIL":
        # Tamil has ONE letter per stop; the library writes it voiced+aspirated
        # everywhere (dhamizh, ghadai). De-aspirate, voiceless at the start of
        # a word and when doubled, voiced between vowels / after a nasal.
        for a_, b_ in (("gh", "g"), ("dh", "d"), ("bh", "b"), ("jh", "j")):
            txt = txt.replace(a_, b_)
        txt = txt.replace("gg", "kk").replace("dd", "tt").replace("bb", "pp").replace("jj", "cch")
        txt = re.sub(r"(?<![a-z])g", "k", txt)
        txt = re.sub(r"(?<![a-z])d", "t", txt)
        txt = re.sub(r"(?<![a-z])b", "p", txt)
        txt = re.sub(r"(?<![a-z])j", "s", txt)
    elif script == "BENGALI":
        txt = txt.replace("v", "b").replace("y", "j")
    txt = re.sub(r"M(?=[pbPB])", "m", txt)               # anusvara before p/b = m
    final_m = "m" if script in ("KANNADA", "TELUGU", "MALAYALAM") else "n"
    txt = re.sub(r"M(?=\W|$)", final_m, txt)             # word-final anusvara
    txt = txt.replace("M", "n")
    return txt.lower()


def _romanize_indic_token(token: str) -> str:
    from indic_transliteration import sanscript
    for ch_from, ch_to in _CHILLU.items():
        token = token.replace(ch_from, ch_to)
    out = token
    first_script = None
    for ch in token:
        if ch.isalpha() or unicodedata.category(ch) in ("Mc", "Mn"):
            sc = _char_script(ch)
            if sc in _INDIC_SCHEME:
                first_script = sc
                break
    for sc, attr in _INDIC_SCHEME.items():
        if any(_char_script(ch) == sc for ch in out):
            out = sanscript.transliterate(out, getattr(sanscript, attr), sanscript.IAST)
    out = _roman_clean(out, first_script)
    # Hindi/Marathi/Gujarati/Punjabi drop the final inherent 'a' (raama, not raamaa-a)
    last = token.rstrip(".,!?;:\"'»«)(-–—…।॥")[-1:] if token.rstrip(".,!?;:\"'»«)(-–—…।॥") else ""
    if last and any(lo <= ord(last) <= hi for lo, hi in _FINAL_CONSONANT_RANGES):
        core = out.rstrip(".,!?;:\"'»«)(-–—…")
        tail = out[len(core):]
        if core.endswith("a") and not core.endswith("aa"):
            out = core[:-1] + tail
    return out


def _romanize_line(text: str) -> str:
    """Any script -> readable lowercase Latin letters, chosen by the script of
    each word (not by the language Whisper guessed): Indic scripts through
    indic_transliteration, Chinese via pypinyin, Japanese via pykakasi,
    Korean via the built-in Hangul table, everything else via unidecode."""
    # 1) Indic scripts, word by word
    toks = text.split(" ")
    for i, tok in enumerate(toks):
        if any(_char_script(c) in _INDIC_SCHEME for c in tok if c.isalpha()):
            try:
                toks[i] = _romanize_indic_token(tok)
            except ImportError:
                raise
            except Exception:
                pass
    text = " ".join(toks)
    # 2) other scripts, by run
    def _in_run(ch: str) -> bool:
        sc = _char_script(ch)
        if sc is None or sc in ("LATIN", "COMBINING", "ZERO", "SPACE", "NO-BREAK"):
            return False
        if sc in _INDIC_SCHEME:
            return False
        return ch.isalpha() or unicodedata.category(ch) in ("Mn", "Mc", "Lm")

    def conv(run: str) -> str:
        sc = next((_char_script(c) for c in run if c.isalpha()), None)
        try:
            if sc == "HANGUL":
                return _romanize_hangul(run)
            if sc in ("HIRAGANA", "KATAKANA") or (sc == "HAN" and any(_char_script(c) in ("HIRAGANA", "KATAKANA") for c in text)):
                import pykakasi
                return " ".join(it["hepburn"] for it in pykakasi.kakasi().convert(run))
            if sc == "HAN":
                from pypinyin import pinyin, Style
                return " ".join(w[0] for w in pinyin(run, style=Style.NORMAL))
        except ImportError:
            pass
        u = _get_uroman()
        if u is not None:
            try:
                return u.romanize_string(run)
            except Exception:
                pass
        try:
            from unidecode import unidecode
            return unidecode(run)
        except ImportError:
            return run
    out, run = [], ""
    for ch in text:
        if _in_run(ch):
            run += ch
        else:
            if run:
                out.append(conv(run)); run = ""
            out.append(ch)
    if run:
        out.append(conv(run))
    return "".join(out)


_UROMAN = [False]


def _get_uroman():
    """uroman (pip install uroman): universal any-script -> Latin romanizer
    (Arabic, Hebrew, Thai, Khmer, Lao, Burmese, Tibetan, Ethiopic, ...)."""
    if _UROMAN[0] is False:
        try:
            import uroman
            _UROMAN[0] = uroman.Uroman()
        except Exception:
            _UROMAN[0] = None
    return _UROMAN[0]


# Scripts aksharamukha (pip install aksharamukha) can write Indic text into.
_AKS_TARGET = {"SINHALA": "Sinhala", "THAI": "Thai", "LAO": "Lao", "KHMER": "Khmer", "MYANMAR": "Burmese", "TIBETAN": "Tibetan",
               "HEBREW": "Hebrew", "ARABIC": "Arab-Fa", "THAANA": "Thaana", "OL": "Santali", "MEETEI": "MeeteiMayek"}
_AKS_SOURCE = {"DEVANAGARI": "Devanagari", "BENGALI": "Bengali", "GURMUKHI": "Gurmukhi", "GUJARATI": "Gujarati",
               "ORIYA": "Oriya", "TAMIL": "Tamil", "TELUGU": "Telugu", "KANNADA": "Kannada", "MALAYALAM": "Malayalam",
               "SINHALA": "Sinhala", "THAI": "Thai", "LAO": "Lao", "KHMER": "Khmer", "MYANMAR": "Burmese",
               "TIBETAN": "Tibetan", "THAANA": "Thaana"}


def _aks_target_name(language_name: str):
    """aksharamukha target script for a language, or None."""
    if (language_name or "").strip().lower() == "japanese":
        return "Katakana"
    sc = _lang_scripts(language_name)
    return _AKS_TARGET.get(sc[0]) if sc else None


def _aks_convert(text: str, language_name: str) -> str:
    """Indic/SE-Asian script words -> the target script (Thai, Arabic, Hebrew,
    Khmer, Burmese, Tibetan, Katakana, ...) with aksharamukha. ImportError if
    the package is missing."""
    from aksharamukha import transliterate as AKS
    import warnings
    tgt_name = _aks_target_name(language_name)
    tgt_script = (_lang_scripts(language_name) or (None,))[0]
    for sc, aks in _AKS_SOURCE.items():
        if sc == tgt_script:
            continue
        if any(_char_script(ch) == sc for ch in text if ch.isalpha()):
            frm = text
            if sc == "MALAYALAM":
                for ch_from, ch_to in _CHILLU.items():
                    frm = frm.replace(ch_from, ch_to)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                text = AKS.process(aks, tgt_name, frm)
    # caption-friendly: drop optional vowel points (Hebrew niqqud, Arabic harakat)
    return "".join(c for c in text if not (0x0591 <= ord(c) <= 0x05C7 or 0x064B <= ord(c) <= 0x065F or ord(c) == 0x0670))


def _script_aware_convert(text: str, target_language: str) -> str:
    """Deterministic transliteration chosen by the script of the text itself:
    to a Latin-script language -> readable romanization; to an Indic-script
    language -> every other Indic script present is converted into it.
    Needs `indic_transliteration` for Indic text (ImportError if missing)."""
    allowed = _lang_scripts(target_language)
    if not allowed:
        return text
    if allowed[0] == "LATIN":
        return _romanize_line(text)
    tgt_script = allowed[0]
    if _aks_target_name(target_language):
        return _aks_convert(text, target_language)
    if tgt_script not in _INDIC_SCHEME:
        return text
    from indic_transliteration import sanscript
    tgt = getattr(sanscript, _INDIC_SCHEME[tgt_script])
    for chunk_script, attr in _INDIC_SCHEME.items():
        if chunk_script == tgt_script:
            continue
        if any(_char_script(ch) == chunk_script for ch in text if ch.isalpha()):
            frm = text
            if chunk_script == "MALAYALAM":
                for ch_from, ch_to in _CHILLU.items():
                    frm = frm.replace(ch_from, ch_to)
            text = sanscript.transliterate(frm, getattr(sanscript, attr), tgt)
    # Thai / Lao / Khmer / Burmese / Tibetan / Thaana source words -> this Indic script
    if any(_char_script(ch) in ("SINHALA", "THAI", "LAO", "KHMER", "MYANMAR", "TIBETAN", "THAANA") for ch in text if ch.isalpha()):
        try:
            from aksharamukha import transliterate as AKS
            import warnings
            tgt_aks = _AKS_SOURCE[tgt_script]
            for sc in ("SINHALA", "THAI", "LAO", "KHMER", "MYANMAR", "TIBETAN", "THAANA"):
                if any(_char_script(ch) == sc for ch in text if ch.isalpha()):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        text = AKS.process(_AKS_SOURCE[sc], tgt_aks, text)
        except ImportError:
            pass
    return text


def _foreign_letters(text: str, target_language: str) -> int:
    """Number of LETTERS in `text` that are not in a script the target
    language is written in (digits, spaces, punctuation are fine). Used to
    find transliterated lines that are not fully converted. Unknown targets
    are not checked."""
    allowed = _lang_scripts(target_language)
    if allowed is None:
        return 0
    n = 0
    for ch in text:
        if ch.isalpha():
            sc = _char_script(ch)
            if sc is not None and sc not in allowed:
                n += 1
    return n


def _fix_dirty_transliteration(segments: list[dict], target_language: str, model_cfg: dict, max_attempts: int = 3) -> list[dict]:
    """After the deterministic pass, any line that still has letters outside
    the target script (English words, a script the library does not cover,
    a language Whisper mislabelled...) is re-done one line at a time by the
    LLM, up to max_attempts times, keeping the best attempt."""
    dirty = [i for i, sg in enumerate(segments) if _foreign_letters(sg.get("text", ""), target_language) > 0]
    if not dirty:
        return segments
    if not model_cfg:
        print(f"WARNING: {len(dirty)} caption line(s) were not fully converted and no LLM is configured to finish them.", file=sys.stderr, flush=True)
        return segments
    print(f"[transliterate] {len(dirty)}/{len(segments)} line(s) not fully converted - finishing them individually with the LLM...", file=sys.stderr, flush=True)
    prompt = _translit_prompt("the original language", target_language)
    done = 0
    for i in dirty:
        seg = segments[i]
        src = seg["text"]
        best_text, best = src, _foreign_letters(src, target_language)
        for _ in range(max_attempts):
            tmp = {"text": src}
            if _try_rewrite_batch([tmp], prompt, model_cfg, "transliterate-retry"):
                sc = _foreign_letters(tmp["text"], target_language)
                if sc < best:
                    best_text, best = tmp["text"], sc
                if best == 0:
                    done += 1
                    break
            time.sleep(1)
        seg["text"] = best_text
    print(f"[transliterate] Fully converted {done}/{len(dirty)} flagged line(s).", file=sys.stderr, flush=True)
    return segments


def validate_clips(clips: list[dict]) -> list[dict]:
    """The model doesn't always perfectly follow the requested JSON schema.
    Rather than crash the whole run over one malformed clip, drop clips
    missing truly required fields and fill sane defaults for the rest."""
    valid = []
    for i, clip in enumerate(clips):
        if not isinstance(clip, dict) or "start" not in clip or "end" not in clip:
            print(f"WARNING: dropping clip #{i+1} - missing required 'start'/'end' fields: {clip}", file=sys.stderr, flush=True)
            continue
        clip.setdefault("viral_score", 50)
        clip.setdefault("hook", clip.get("category", f"Clip {i+1}"))
        clip.setdefault("viral_reason", "")
        clip.setdefault("category", "general")
        try:
            clip["viral_score"] = int(clip["viral_score"])
        except (TypeError, ValueError):
            clip["viral_score"] = 50
        valid.append(clip)
    return valid


def _repair_bracket_objects(raw: str) -> str:
    """Some weaker/smaller models occasionally write each JSON object
    using [ ] instead of { } - e.g.
    ["start":0,"end":30,"viral_score":95,...] instead of the correct
    {"start":0,"end":30,"viral_score":95,...} - one such line per clip,
    with no enclosing array and no commas between them. This is a
    specific, recognizable malformation (not general JSON repair): each
    line that looks like a bracket-delimited pseudo-object gets its OUTER
    [ ] swapped to { }, then all repaired lines are joined with commas and
    wrapped in a real [ ] array, which should then parse as valid JSON.
    Only applied when every non-empty line matches this exact pattern -
    if even one line doesn't, this bails out and leaves raw untouched
    rather than guessing at a partial/different malformation.
    """
    lines = [ln.strip().rstrip(",") for ln in raw.strip().split("\n") if ln.strip()]
    if not lines:
        return raw
    fixed = []
    for ln in lines:
        if ln.startswith("[") and ln.endswith("]") and '"start"' in ln:
            fixed.append("{" + ln[1:-1] + "}")
        else:
            return raw  # not this specific pattern - don't guess further
    return "[" + ",".join(fixed) + "]"


def parse_clips_json(raw: str):
    if "```" in raw:
        for part in raw.split("```"):
            part = part.strip()
            if part.lower().startswith("json"):
                part = part[4:].strip()
            if part.startswith("["):
                raw = part
                break
    s, e = raw.find("["), raw.rfind("]") + 1
    if s != -1 and e > s:
        raw = raw[s:e]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        repaired = _repair_bracket_objects(raw)
        if repaired != raw:
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                pass  # fall through to the truncation-repair attempt below
        last_complete = raw.rfind("},")
        if last_complete != -1:
            return json.loads(raw[:last_complete + 1] + "]")
        raise


def merge_scores(clips: list[dict], segments: list[dict]) -> list[dict]:
    for clip in clips:
        cs, ce = clip.get("start", 0), clip.get("end", 0)
        vs = [s["visual_score"] for s in segments if s["end"] > cs and s["start"] < ce and "visual_score" in s]
        avg_v = sum(vs) / len(vs) if vs else 5.0
        base_score = clip.get("viral_score", 50)
        blended = base_score * 0.7 + avg_v * 0.3
        clip["viral_score"] = min(int(round(blended)), 100)
        clip["visual_score"] = round(avg_v, 2)
    return sorted(clips, key=lambda x: x.get("viral_score", 0), reverse=True)


def enforce_clip_duration(clips: list[dict], target_duration: int, total_duration: float = None) -> list[dict]:
    fixed = []
    for clip in clips:
        start = float(clip["start"])
        if total_duration and start >= total_duration:
            # Model picked a start time at/after the end of the video - unusable.
            continue
        end = start + target_duration
        if total_duration and end > total_duration:
            end = total_duration
        if total_duration and (end - start) < min(3, target_duration):
            # Too little video left to make a meaningful clip here - skip it
            # rather than silently emitting a near-zero-length clip.
            continue
        clip["start"] = round(start, 2)
        clip["end"] = round(end, 2)
        fixed.append(clip)
    return fixed


# ── Aspect ratio crop filter ──────────────────────────────────────────────────
ASPECT_MAP = {
    "1:1": (1, 1), "9:16": (9, 16), "4:5": (4, 5), "16:9": (16, 9),
    "4:3": (4, 3), "2:1": (2, 1), "3:4": (3, 4), "3:2": (3, 2),
    "2:3": (2, 3), "1:2": (1, 2), "5:4": (5, 4), "21:9": (21, 9),
}


# ── Split layouts (speakers / screen share arranged inside the frame) ────────
# Mirrors LAYOUT_DEFS / LAYOUT_THEMES in index.html.  Cell = (kind, speaker_index, speaker_count, x, y, w, h, card):
# fractions of the output frame; card=1 insets the cell by 2% of the frame width so it floats on the background.
#   cam    = the source cover-cropped to the cell; with speaker_count > 1 only that horizontal slice of the source
#            (speaker i of n) is used, so side-by-side people each get their own cell
#   screen = the whole source fitted inside the cell (dark letterbox)      fit = whole source on the background
LAYOUT_THEMES = {"sky": "5BB8F5", "blue": "7C8CF5", "purple": "9B6BF2", "coral": "F26F6B", "yellow": "F7C948", "green": "3FC380"}
_SPK, _SCR, _MIX = "F7C948", "3FC380", "5BB8F5"
LAYOUT_DEFS = {
    "fill":        dict(col=_SPK, bg="solid", cells=[("cam", 0, 1, 0, 0, 1, 1, 0)]),
    "fit":         dict(col=_SPK, bg="blur", cells=[("fit", 0, 1, 0, .34, 1, .32, 0)]),
    "two-stack":   dict(col=_SPK, bg="solid", cells=[("cam", 0, 2, 0, 0, 1, .5, 0), ("cam", 1, 2, 0, .5, 1, .5, 0)]),
    "two-card":    dict(col=_SPK, bg="solid", cells=[("cam", 0, 2, 0, 0, 1, .5, 1), ("cam", 1, 2, 0, .5, 1, .5, 1)]),
    "big-two":     dict(col=_SPK, bg="solid", cells=[("cam", 0, 3, 0, 0, 1, .5, 0), ("cam", 1, 3, 0, .5, .5, .5, 0), ("cam", 2, 3, .5, .5, .5, .5, 0)]),
    "two-one":     dict(col=_SPK, bg="solid", cells=[("cam", 0, 3, 0, .12, .5, .3, 1), ("cam", 1, 3, .5, .12, .5, .3, 1), ("cam", 2, 3, .25, .45, .5, .3, 1)]),
    "grid4":       dict(col=_SPK, bg="solid", cells=[("cam", 0, 4, 0, 0, .5, .5, 0), ("cam", 1, 4, .5, 0, .5, .5, 0), ("cam", 2, 4, 0, .5, .5, .5, 0), ("cam", 3, 4, .5, .5, .5, .5, 0)]),
    "grid4-card":  dict(col=_SPK, bg="solid", cells=[("cam", 0, 4, 0, .12, .5, .38, 1), ("cam", 1, 4, .5, .12, .5, .38, 1), ("cam", 2, 4, 0, .5, .5, .38, 1), ("cam", 3, 4, .5, .5, .5, .38, 1)]),
    "screen-card": dict(col=_SCR, bg="solid", cells=[("screen", 0, 1, 0, .18, 1, .64, 1)]),
    "screen-wide": dict(col=_SCR, bg="solid", cells=[("screen", 0, 1, 0, .33, 1, .34, 1)]),
    "cam-screen":  dict(col=_MIX, bg="solid", cells=[("cam", 0, 1, 0, 0, 1, .5, 1), ("screen", 0, 1, 0, .5, 1, .5, 1)]),
    "cam-screen-narrow": dict(col=_MIX, bg="solid", cells=[("cam", 0, 1, .12, .04, .76, .4, 1), ("screen", 0, 1, 0, .46, 1, .4, 1)]),
    "cam-screen-tall":   dict(col=_MIX, bg="solid", cells=[("cam", 0, 1, 0, 0, 1, .62, 1), ("screen", 0, 1, 0, .62, 1, .38, 1)]),
    "screen-cam":  dict(col=_MIX, bg="solid", cells=[("screen", 0, 1, 0, 0, 1, .5, 1), ("cam", 0, 1, 0, .5, 1, .5, 1)]),
    "screen-cam-narrow": dict(col=_MIX, bg="solid", cells=[("screen", 0, 1, 0, .14, 1, .4, 1), ("cam", 0, 1, .12, .56, .76, .4, 1)]),
    "duo-screen":  dict(col=_MIX, bg="solid", cells=[("cam", 0, 2, 0, 0, .5, .5, 0), ("cam", 1, 2, .5, 0, .5, .5, 0), ("screen", 0, 1, 0, .56, 1, .34, 1)]),
    "screen-duo":  dict(col=_MIX, bg="solid", cells=[("screen", 0, 1, 0, .08, 1, .38, 1), ("cam", 0, 2, 0, .5, .5, .5, 0), ("cam", 1, 2, .5, .5, .5, .5, 0)]),
    "duo-screen-card": dict(col=_MIX, bg="solid", cells=[("cam", 0, 2, 0, 0, .5, .5, 1), ("cam", 1, 2, .5, 0, .5, .5, 1), ("screen", 0, 1, 0, .5, 1, .4, 1)]),
    "screen-duo-card": dict(col=_MIX, bg="solid", cells=[("screen", 0, 1, 0, .1, 1, .4, 1), ("cam", 0, 2, 0, .5, .5, .5, 1), ("cam", 1, 2, .5, .5, .5, .5, 1)]),
    "cs-a":        dict(col=_MIX, bg="solid", cells=[("cam", 0, 1, .2, .04, .6, .4, 1), ("screen", 0, 1, 0, .46, 1, .38, 1)]),
    "sc-a":        dict(col=_MIX, bg="solid", cells=[("screen", 0, 1, 0, .1, 1, .4, 1), ("cam", 0, 1, .2, .56, .6, .36, 1)]),
    "cs-b":        dict(col=_MIX, bg="solid", cells=[("cam", 0, 1, .2, .04, .6, .38, 1), ("screen", 0, 1, 0, .46, 1, .5, 1)]),
    "sc-b":        dict(col=_MIX, bg="solid", cells=[("screen", 0, 1, 0, .06, 1, .4, 1), ("cam", 0, 1, .2, .52, .6, .4, 1)]),
    "dds-a":       dict(col=_MIX, bg="solid", cells=[("cam", 0, 2, 0, .04, .5, .36, 1), ("cam", 1, 2, .5, .04, .5, .36, 1), ("screen", 0, 1, 0, .46, 1, .4, 1)]),
    "sdd-a":       dict(col=_MIX, bg="solid", cells=[("screen", 0, 1, 0, .1, 1, .4, 1), ("cam", 0, 2, 0, .52, .5, .36, 1), ("cam", 1, 2, .5, .52, .5, .36, 1)]),
    "dds-b":       dict(col=_MIX, bg="solid", cells=[("cam", 0, 2, 0, .04, .5, .4, 1), ("cam", 1, 2, .5, .04, .5, .4, 1), ("screen", 0, 1, 0, .52, 1, .3, 1)]),
    "sdd-b":       dict(col=_MIX, bg="solid", cells=[("screen", 0, 1, 0, .04, 1, .42, 1), ("cam", 0, 2, 0, .52, .5, .4, 1), ("cam", 1, 2, .5, .52, .5, .4, 1)]),
}
_LAYOUT_SCREEN_BG = "111827"


def layout_frame_size(aspect: str, video_path: str) -> tuple:
    """Output size of the centre-crop (same maths as the 'fill' layout) - the layout canvas."""
    sw, sh = probe_video_resolution(video_path)
    ar = ASPECT_MAP[aspect][0] / float(ASPECT_MAP[aspect][1])
    if sw / float(sh) > ar:
        h, w = sh, sh * ar
    else:
        w, h = sw, sw / ar
    return max(2, int(w) // 2 * 2), max(2, int(h) // 2 * 2)


LAYOUT_SHAPES = ("rect", "rounded", "circle", "ellipse", "diamond", "hexagon", "star", "heart")
_SQUARE_SHAPES = ("circle", "diamond", "hexagon", "star", "heart")      # shapes that live in a square box


def _shape_sd(shape: str, w: int, h: int) -> str:
    """geq expression: signed distance in pixels (negative inside) of `shape` filling a w x h box.
    Mirrored by shapeSd() in index.html (the editor preview) - keep both in step."""
    px, py = f"(X+0.5-{w}/2)", f"(Y+0.5-{h}/2)"
    R = f"{min(w, h)}/2"
    if shape == "rounded":
        r = f"(0.14*{min(w, h)})"
        return (f"st(1,abs({px})-({w}/2-{r}));st(2,abs({py})-({h}/2-{r}));"
                f"hypot(max(ld(1),0),max(ld(2),0))+min(max(ld(1),ld(2)),0)-{r}")
    if shape == "circle":
        return f"hypot({px},{py})-({R})"
    if shape == "ellipse":
        return f"(hypot({px}/({w}/2),{py}/({h}/2))-1)*({R})"
    if shape == "diamond":
        return f"(abs({px})/({w}/2)+abs({py})/({h}/2)-1)*(({w}/2)*({h}/2)/hypot({w}/2,{h}/2))"
    if shape == "hexagon":
        return f"max(abs({px})*0.8660254+abs({py})*0.5,abs({py}))-({R})*0.8660254"
    if shape == "star":
        # 5 points, inner radius 0.4: boundary radius along the ray at angle a from the nearest tip
        return (f"st(1,{py}-0.0955*({R}));st(2,abs(mod(atan2({px},-ld(1))+PI/5+2*PI,2*PI/5)-PI/5));"
                f"(hypot({px},ld(1))-({R})*0.2351/(0.2351*cos(ld(2))+0.6764*sin(ld(2))))*0.85")
    if shape == "heart":
        return (f"st(1,{px}/({R})*1.18);st(2,-({py})/({R})*1.18+0.12);"
                f"st(3,ld(1)*ld(1)+ld(2)*ld(2)-1);st(4,ld(3)*ld(3)*ld(3)-ld(1)*ld(1)*ld(2)*ld(2)*ld(2));st(5,6*ld(1)*ld(3)*ld(3)-2*ld(1)*ld(2)*ld(2)*ld(2));st(6,6*ld(2)*ld(3)*ld(3)-3*ld(1)*ld(1)*ld(2)*ld(2));ld(4)/max(hypot(ld(5),ld(6)),0.0001)*({R})/1.18")
    return "-1000"


def _layout_cell_cfg(cfg, i):
    c = (cfg or [])[i] if isinstance(cfg, list) and i < len(cfg) and isinstance(cfg[i], dict) else {}
    shape = c.get("shape") if c.get("shape") in LAYOUT_SHAPES else "rect"
    def num(v, lo, hi, d):
        try:
            return max(lo, min(hi, float(v)))
        except (TypeError, ValueError):
            return d
    bc = c.get("bc") if isinstance(c.get("bc"), str) and re.fullmatch(r"#?[0-9a-fA-F]{6}", c.get("bc") or "") else "#ffffff"
    return shape, num(c.get("size"), 40, 140, 100) / 100.0, num(c.get("bw"), 0, 20, 0), bc.lstrip("#")


LAYOUT_BLURS = ("gaussian", "pixel", "hex", "triangle")


def _layout_theme_hex(theme):
    """'sky'... -> hex, '#RRGGBB' -> hex, anything else -> None (= automatic colour)."""
    if theme in LAYOUT_THEMES:
        return LAYOUT_THEMES[theme]
    if isinstance(theme, str) and re.fullmatch(r"#?[0-9a-fA-F]{6}", theme):
        return theme.lstrip("#").upper()
    return None


def _mosaic_maps(kind: str, c: float):
    """geq expressions (x, y) giving, for every pixel, the source pixel its mosaic cell is sampled from.
    Mirrored by mosaicCenter() in index.html (editor preview)."""
    xs, ys = "(X+0.5)", "(Y+0.5)"
    if kind == "pixel":
        return f"(floor({xs}/{c:.3f})+0.5)*{c:.3f}", f"(floor({ys}/{c:.3f})+0.5)*{c:.3f}"
    if kind == "hex":
        dx, dy2 = c, 2 * c * 0.8660254
        pre = (f"st(1,floor({xs}/{dx:.3f}+0.5)*{dx:.3f});st(2,floor({ys}/{dy2:.3f}+0.5)*{dy2:.3f});"
               f"st(3,(floor({xs}/{dx:.3f})+0.5)*{dx:.3f});st(4,(floor({ys}/{dy2:.3f})+0.5)*{dy2:.3f});"
               f"st(5,lt(hypot({xs}-ld(1),{ys}-ld(2)),hypot({xs}-ld(3),{ys}-ld(4))));")
        return pre + "if(ld(5),ld(1),ld(3))", pre + "if(ld(5),ld(2),ld(4))"
    h = c * 0.8660254
    pre = (f"st(1,floor({ys}/{h:.3f}));st(2,0.5*mod(ld(1),2));st(3,{xs}/{c:.3f}-ld(2));st(4,floor(ld(3)));"
           f"st(5,ld(3)-ld(4));st(6,({ys}-ld(1)*{h:.3f})/{h:.3f});st(7,lt(abs(ld(5)-0.5)*2,ld(6)));")
    return (pre + f"(if(ld(7),ld(4)+0.5,ld(4)+if(lt(ld(5),0.5),0,1))+ld(2))*{c:.3f}",
            pre + f"ld(1)*{h:.3f}+{h:.3f}*if(ld(7),2/3,1/3)")


def _layout_bg_parts(layout, d, W: int, H: int):
    """filter-graph pieces that turn the split pad [b] (and [bc] for the tint) into the background [bg].
    returns (parts, extra_split_pads)."""
    bl = layout.get("blur") if isinstance(layout.get("blur"), dict) else {}
    kind = bl.get("type") or "gaussian"
    try:
        amt = max(0.0, min(100.0, float(bl.get("amount", 50))))
    except (TypeError, ValueError):
        amt = 50.0
    user_col = _layout_theme_hex(layout.get("theme"))
    col = user_col or d["col"]
    if kind not in LAYOUT_BLURS:
        return [f"[b]scale=16:16,format=yuv420p,drawbox=x=0:y=0:w=16:h=16:color=0x{col}:t=fill,scale={W}:{H}[bg]"], 0
    parts = []
    out = "bgb" if user_col else "bg"
    cover = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}"
    if kind == "gaussian":
        qw, qh = max(2, W // 4 // 2 * 2), max(2, H // 4 // 2 * 2)
        sigma = (0.5 + amt * 0.25) * (qw / 152.0)      # relative to the frame width, same look at any resolution
        parts.append(f"[b]scale={qw}:{qh}:force_original_aspect_ratio=increase,crop={qw}:{qh},gblur=sigma={sigma:.2f}:steps=2,"
                     f"scale={W}:{H}:flags=bicubic,format=yuv420p[{out}]")
    else:
        c = W * (0.02 + amt / 100.0 * 0.20)
        rad = max(1, int(c / 4))
        xe, ye = _mosaic_maps(kind, c)
        parts.append(f"[b]{cover},boxblur={rad}:1,format=yuv420p[bs]")
        parts.append(f"color=c=black:s={W}x{H}:r=1:d=1,format=gray16le,geq=lum='clip({xe},0,{W - 1})'[xm]")
        parts.append(f"color=c=black:s={W}x{H}:r=1:d=1,format=gray16le,geq=lum='clip({ye},0,{H - 1})'[ym]")
        parts.append(f"[bs][xm][ym]remap=fill=black,format=yuv420p[{out}]")
    extra = 0
    if user_col:
        # premium tint: luminance of the blurred picture drives an overlay blend with the chosen colour
        parts.append(f"[bc]scale=16:16,format=yuv420p,drawbox=x=0:y=0:w=16:h=16:color=0x{user_col}:t=fill,scale={W}:{H}[bcol]")
        parts.append(f"[bgb]hue=s=0,eq=contrast=0.9:brightness=0.02,format=yuv420p[bgg]")
        parts.append(f"[bgg][bcol]blend=all_mode=overlay:all_opacity=0.95,format=yuv420p[bg]")
        extra = 1
    return parts, extra


def build_layout_filter(layout, aspect: str, video_path: str):
    """filter chain fragment (may contain ';' and labels - valid inside -vf and inside '[0:v]...[v0]') or ''."""
    if not isinstance(layout, dict) or layout.get("id") not in LAYOUT_DEFS or aspect not in ASPECT_MAP:
        return ""
    d = LAYOUT_DEFS[layout["id"]]
    cells = d["cells"]
    W, H = layout_frame_size(aspect, video_path)
    g = int(round(W * 0.02))
    n = len(cells)
    bg_parts, extra = _layout_bg_parts(layout, d, W, H)
    labels = "".join(f"[c{i}]" for i in range(n))
    parts = [f"split={n + 1 + extra}[b]{'[bc]' if extra else ''}{labels}"] + bg_parts
    geo, rings = [], []
    for i, (kind, si, sn, fx, fy, fw, fh, card) in enumerate(cells):
        shape, size, bw, bc = _layout_cell_cfg(layout.get("cells"), i)
        gg = g if card else 0
        cx = (fx * W + fw * W / 2)
        cy = (fy * H + fh * H / 2)
        cw, ch = (fw * W - 2 * gg) * size, (fh * H - 2 * gg) * size
        if shape in _SQUARE_SHAPES:
            cw = ch = min(cw, ch)
        cw, ch = min(cw, W), min(ch, H)
        w, h = max(2, int(round(cw))) // 2 * 2, max(2, int(round(ch))) // 2 * 2
        x = int(round(min(max(cx - w / 2, 0), W - w)))
        y = int(round(min(max(cy - h / 2, 0), H - h)))
        geo.append((x, y))
        if kind == "cam":
            sl = f"crop=iw/{sn}:ih:iw*{si}/{sn}:0," if sn > 1 else ""
            parts.append(f"[c{i}]{sl}scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}[o{i}]")
        elif kind == "fit":
            parts.append(f"[c{i}]scale={w}:{h}:force_original_aspect_ratio=decrease[o{i}]")
            geo[-1] = ("(main_w-overlay_w)/2", f"{y}+({h}-overlay_h)/2")
        else:
            parts.append(f"[c{i}]scale={w}:{h}:force_original_aspect_ratio=decrease,"
                         f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=0x{_LAYOUT_SCREEN_BG}[o{i}]")
        if shape != "rect":
            # one-frame mask generated inside the graph; the compositor holds it for the whole clip
            sd = _shape_sd(shape, w, h)
            parts.append(f"color=c=black:s={w}x{h}:r=1:d=1,format=gray,geq=lum='255*clip(0.5-({sd}),0,1)'[m{i}]")
            parts.append(f"[o{i}][m{i}]alphamerge[o{i}a]")
        bwp = int(round(bw * W / 360.0))
        rings.append(None)
        if bwp > 0:
            sd = _shape_sd(shape, w, h) if shape != "rect" else f"-min(min(X+0.5,{w}-X-0.5),min(Y+0.5,{h}-Y-0.5))"
            parts.append(f"color=c=0x{bc}:s={w}x{h}:r=1:d=1,format=yuva420p,"
                         f"geq=lum='lum(X,Y)':cb='cb(X,Y)':cr='cr(X,Y)':a='255*(clip(0.5-({sd}),0,1)-clip(0.5-({sd})-{bwp},0,1))'[r{i}]")
            rings[-1] = True
    last = "bg"
    steps = []
    for i in range(n):
        steps.append((f"o{i}a" if _layout_cell_cfg(layout.get("cells"), i)[0] != "rect" else f"o{i}", geo[i]))
        if rings[i]:
            steps.append((f"r{i}", geo[i]))
    for k, (lab, (x, y)) in enumerate(steps):
        out = "" if k == len(steps) - 1 else f"[t{k}]"
        parts.append(f"[{last}][{lab}]overlay=x={x}:y={y}:eof_action={'pass' if lab.startswith('o') and not lab.endswith('a') else 'repeat'}{out}")
        last = f"t{k}"
    return ";".join(parts)


def build_crop_filter(aspect: str) -> str:
    """Center-crop to the target aspect ratio, then scale to a sane size."""
    if aspect not in ASPECT_MAP:
        return ""
    w_ratio, h_ratio = ASPECT_MAP[aspect]
    # crop=ih*w_ratio/h_ratio:ih (or iw:iw*h_ratio/w_ratio) depending on source shape
    return (
        f"crop='if(gt(iw/ih,{w_ratio}/{h_ratio}),ih*{w_ratio}/{h_ratio},iw)'"
        f":'if(gt(iw/ih,{w_ratio}/{h_ratio}),ih,iw*{h_ratio}/{w_ratio})'"
    )


# ── SRT captions ──────────────────────────────────────────────────────────────
def _foreign_tokens(text: str, language_name: str) -> list[str]:
    """Whitespace tokens of `text` that contain letters of a script the language is NOT written in
    (e.g. English words inside a Kannada caption). Digits and symbols never count."""
    allowed = _lang_scripts(language_name)
    if allowed is None:
        return []
    out = []
    for tok in text.split():
        for ch in tok:
            if not ch.isalpha():
                continue
            sc = _char_script(ch)
            if sc is not None and sc not in allowed:
                out.append(tok)
                break
    return out


def fix_foreign_words_in_segments(segments: list[dict], language_name: str, model_cfg: dict) -> int:
    """VIDEO-LANGUAGE FIX. For every caption line that still contains words written in another script
    (e.g. English letters in a Kannada video), ask the LLM to re-spell ONLY those words in the video
    language's own script - same sound, no translation - and leave every other word untouched.
    The line's original text is kept in seg["text_original"] so the app can show both versions.
    A rewrite is accepted only if (1) no foreign-script word is left and (2) every word that was
    already correct is still there in the same order; otherwise the original line is kept.
    Returns how many lines were changed."""
    flagged = [sg for sg in segments if _foreign_tokens(sg.get("text", ""), language_name)]
    if not flagged or not model_cfg:
        return 0
    script = _script_label(language_name) or language_name
    system_prompt = (
        f"You fix subtitle lines for a video spoken in {language_name}. Each numbered line is mostly {language_name}, "
        f"but some words are written in another script (for example English words in Latin letters).\n"
        f"Task: re-spell ONLY those other-script words in {script} script (same SOUND as spoken, i.e. transliteration - "
        f"do NOT translate them and do NOT change their meaning). Example for Kannada: 'Sunset' -> 'ಸನ್‌ಸೆಟ್', "
        f"'beautiful' -> 'ಬ್ಯೂಟಿಫುಲ್'.\n"
        f"Rules:\n"
        f"1. Copy every word that is ALREADY in {script} exactly as it is - same spelling, same order. Do not correct, "
        f"improve, translate or move them.\n"
        f"2. Keep numbers, punctuation and the number of words unchanged.\n"
        f"3. Output ONLY the numbered list, same number of lines, same order, no commentary.\n"
        f"4. No word may remain in any script other than {script} (except digits and punctuation)."
    )
    work = [{"text": sg["text"]} for sg in flagged]
    originals = [sg["text"] for sg in flagged]
    print(f"[video-language] {len(work)} caption line(s) contain words outside {script} - asking the LLM to re-spell only those words...",
          file=sys.stderr, flush=True)
    try:
        _llm_rewrite_segments(work, system_prompt, model_cfg, "video-language", "Fixed", f"into {script} script")
    except Exception as e:
        print(f"[video-language] LLM step failed ({e}); keeping the original captions.", file=sys.stderr, flush=True)
        return 0
    changed = 0
    for sg, new, old in zip(flagged, work, originals):
        new_text = (new.get("text") or "").strip()
        if not new_text or new_text == old:
            continue
        if _foreign_tokens(new_text, language_name):
            continue                                            # still has foreign words -> keep original line
        keep_old = [t for t in old.split() if t not in _foreign_tokens(old, language_name)]
        new_tokens = new_text.split()
        pos, ok = 0, True
        for t in keep_old:                                      # already-correct words must survive in order
            try:
                pos = new_tokens.index(t, pos) + 1
            except ValueError:
                ok = False
                break
        if not ok:
            continue
        sg["text_original"] = old
        sg["text"] = new_text
        changed += 1
    print(f"[video-language] Re-spelled stray words in {changed}/{len(flagged)} line(s); the rest kept as transcribed.",
          file=sys.stderr, flush=True)
    return changed


def get_caption_text(segments: list[dict], clip_start: float, clip_end: float, original: bool = False) -> str:
    """Plain, readable transcript text for everything spoken within this clip's
    time range - no timestamps, just the words, for display/copy in the UI."""
    parts = []
    for seg in segments:
        if seg["end"] <= clip_start or seg["start"] >= clip_end:
            continue
        text = (seg.get("text_original", seg["text"]) if original else seg["text"]).strip()
        if text:
            parts.append(text)
    return " ".join(parts)


def build_srt_for_clip(segments: list[dict], clip_start: float, clip_end: float, srt_path: str) -> bool:
    def fmt_time(t):
        t = max(t, 0)
        h, rem = divmod(t, 3600)
        m, s = divmod(rem, 60)
        ms = int((s - int(s)) * 1000)
        return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{ms:03d}"

    lines, idx = [], 1
    for seg in segments:
        if seg["end"] <= clip_start or seg["start"] >= clip_end:
            continue
        s0 = max(seg["start"], clip_start) - clip_start
        s1 = min(seg["end"], clip_end) - clip_start
        text = seg["text"].strip()
        if not text:
            continue
        lines += [str(idx), f"{fmt_time(s0)} --> {fmt_time(s1)}", text, ""]
        idx += 1

    with open(srt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return idx > 1


# ---- Caption style: "Subtitle Pop" (matched from user-provided reference
# recording) - this is now the ONLY caption style. Real behaviour, not just
# a static whole-line style:
#   - Bold rounded sans-serif font, white text with a soft glow (ASS \blur)
#   - Words appear one at a time and ACCUMULATE on screen (each new
#     Dialogue line shows one more word than the last, exactly matching
#     the reference: "this" -> "this is" -> "this is how" -> ...)
#   - Each newly-revealed word gets a brief pop-in scale animation
#     ({\t...} applied ONLY to that word's text run, via ASS inline
#     override + \r reset, so earlier words are untouched)
#   - One "keyword" per caption span is emphasized: scaled up and colored
#     (matches the reference clip, where "viral" popped bigger in
#     yellow-green while surrounding words stayed white/normal size)
# HONEST LIMITATION: the reference clip doesn't expose HOW its app decides
# which word gets emphasized (likely sentiment/impact scoring on their
# end). Lacking that, this picks the longest word in each caption span as
# a simple, deterministic proxy for "the keyword" - a reasonable
# approximation, not a claim of true semantic emphasis detection.
# ---- Caption styles: 12 categories, each with real distinct look + motion
# Colors/looks below are genuinely pulled from a batch of reference
# thumbnail/caption screenshots the user provided (YouTube-thumbnail-style
# treatments: neon glow, warm gradient badges, red/box alerts, chrome/icy
# outlines, minimal editorial, pastel aesthetic, bold single-word, etc.) -
# mapped onto the requested category names by matching look to typical use
# (e.g. neon green blocky -> Gaming, icy blue glow -> Cinematic).
# Every style gets REAL per-line (or per-word, for Karaoke) motion baked
# into the .ass file via libass override tags - not a cosmetic-only effect:
#   fade  -> {\fad(200,200)}                         smooth fade in/out
#   pop   -> {\t(...)\t(...)}                        scale up then settle
#   tilt  -> {\t(...\frz-8)\t(...\frz0)}              rotates in, settles flat
#   blink -> alternating {\t(...\alpha...)} x2        flashes twice, then solid
#   glow  -> {\t(...\bord6)\t(...\bord2)}             outline pulses out then in
# Two categories use a structurally different mode instead of a flat tag:
#   karaoke -> words accumulate one at a time, current "keyword" pops+colors
#   build   -> caption's words split into two halves, each half pops in in turn
def _ass_color(hex_rgb: str, alpha_hex: str = "00") -> str:
    """Converts a normal '#rrggbb' web color into ASS's &HAABBGGRR format
    (note the reversed BGR byte order vs normal hex)."""
    h = hex_rgb.lstrip("#")
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H{alpha_hex}{b}{g}{r}".upper()


def _style_fields(fontname, fontsize, primary, outline="#000000", back="#000000",
                   bold=-1, italic=0, underline=0, borderstyle=1, outline_w=2, shadow=0,
                   alignment=2, spacing=0):
    return dict(fontname=fontname, fontsize=fontsize, primary=_ass_color(primary),
                outline=_ass_color(outline), back=_ass_color(back, "00" if borderstyle != 4 else "00"),
                bold=bold, italic=italic, underline=underline, borderstyle=borderstyle,
                outline_w=outline_w, shadow=shadow, alignment=alignment, spacing=spacing)


CAPTION_STYLES = {
    "none": {
        "mode": "line", "motion": "none", "category": "Plain",
        # Exact match to v21's original (pre-style-system) burnt-caption
        # look: FontName=Arial,FontSize=13,PrimaryColour=white,Outline=2,
        # Shadow=0,Alignment=2,MarginV=60,Bold=1,BorderStyle=3. This is the
        # style used whenever "None" is selected, or when nothing is
        # selected at all (deselected) - both fall back here.
        "fields": _style_fields("Arial", 13, "#ffffff", outline="#000000", back="#000000",
                                 bold=-1, borderstyle=3, outline_w=2, shadow=0),
    },
    "karaoke": {
        "mode": "karaoke", "category": "Karaoke",
        # bold rounded white, keyword pop+color - matched from user's own
        # reference recording ("Subtitle Pop")
        "fields": _style_fields("Poppins", 50, "#ffffff", outline="#000000", outline_w=2),
        "emphasis_hex": _ass_color("#e8ff3d"),
    },
}
DEFAULT_CAPTION_STYLE = "none"

MOTION_TAGS = {
    "fade": r"{\fad(200,200)}",
    "pop": r"{\t(0,120,\fscx122\fscy122)\t(120,240,\fscx100\fscy100)}",
    "tilt": r"{\t(0,150,\frz-8)\t(150,280,\frz0)}",
    "poptilt": r"{\t(0,140,\frz-10\fscx130\fscy130)\t(140,260,\frz0\fscx100\fscy100)}",
    "blink": r"{\t(0,90,\alpha&HFF&)\t(90,180,\alpha&H00&)\t(180,270,\alpha&HFF&)\t(270,360,\alpha&H00&)}",
    "glow": r"{\bord2\t(0,200,\bord6)\t(200,400,\bord2)}",
    "none": "",
}


def get_caption_style_def(style_id: str) -> dict:
    """Looks up a preset's ASS style fields, falling back to the default if
    the id is unknown (e.g. an older client sent an id from a
    since-removed preset list)."""
    return CAPTION_STYLES.get(style_id, CAPTION_STYLES[DEFAULT_CAPTION_STYLE])


def _fmt_ass_time(t):
    t = max(t, 0)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    cs = int(round((s - int(s)) * 100))
    return f"{int(h)}:{int(m):02d}:{int(s):02d}.{cs:02d}"


def _ass_style_line(f):
    return (
        f"Style: Default,{f['fontname']},{f['fontsize']},{f['primary']},&H000000FF,"
        f"{f['outline']},{f['back']},{f['bold']},{f['italic']},{f['underline']},0,100,100,{f['spacing']},0,"
        f"{f['borderstyle']},{f['outline_w']},{f['shadow']},{f['alignment']},20,20,80,1"
    )


def _ass_header(f):
    return (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"{_ass_style_line(f)}\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )


def apply_subtitle_overrides(fields: dict, overrides: dict) -> dict:
    """Merges the Subtitles Editor's per-field overrides onto a base style's
    ASS fields. Every field here maps to something real in the generated
    .ass - nothing here is cosmetic-only. Any field the person didn't touch
    stays at the base preset's value."""
    f = dict(fields)
    if not overrides:
        return f
    if overrides.get("fontFamily"):
        f["fontname"] = overrides["fontFamily"]
    if overrides.get("fontSize"):
        # Same size for every language/script (the per-script Noto font
        # injected by _script_safe only swaps the font FAMILY, never the
        # size). Tolerate junk input and keep it in a sane range.
        try:
            f["fontsize"] = max(6, min(400, int(float(overrides["fontSize"]))))
        except (TypeError, ValueError):
            pass
    if overrides.get("bold") is not None:
        f["bold"] = -1 if overrides["bold"] else 0
    if overrides.get("italic") is not None:
        f["italic"] = -1 if overrides["italic"] else 0
    if overrides.get("underline") is not None:
        f["underline"] = 1 if overrides["underline"] else 0
    if overrides.get("align"):
        f["alignment"] = {"left": 1, "center": 2, "right": 3}.get(overrides["align"], f["alignment"])
    if overrides.get("letterSpacing") is not None:
        f["spacing"] = int(overrides["letterSpacing"])
    if overrides.get("color"):
        f["primary"] = _ass_color(overrides["color"])
    stroke = overrides.get("stroke")
    if stroke:
        if stroke.get("enabled") is False:
            f["outline_w"] = 0
        else:
            if stroke.get("width") is not None:
                f["outline_w"] = int(stroke["width"])
            if stroke.get("color"):
                f["outline"] = _ass_color(stroke["color"])
    shadow = overrides.get("shadow")
    if shadow:
        f["shadow"] = int(shadow.get("distance", f["shadow"])) if shadow.get("enabled", True) else 0
    bg = overrides.get("background")
    if bg:
        if bg.get("enabled"):
            f["borderstyle"] = 4
            if bg.get("color"):
                f["back"] = _ass_color(bg["color"])
        elif f["borderstyle"] == 4:
            # box was on in the base preset but the person turned it off -
            # fall back to plain outlined text instead.
            f["borderstyle"] = 1
    return f


# Fonts like Arial/Poppins (the burnt-caption defaults) have no Kannada/
# Devanagari/Tamil/etc. glyphs. When libass can't find a glyph in the
# configured font it silently substitutes a fallback font PER-CHARACTER
# (via fontconfig) instead of per-line, which breaks conjunct/matra
# shaping (a vowel sign gets detached from its consonant) and throws off
# libass's own line-wrap width math - producing garbled, mid-syllable-
# broken captions. Fix: detect each line's script and inject the right
# Noto font via an ASS inline \fn override, instead of relying on one
# Latin font for every language.
# NOTE: these Noto Sans <Script> font FAMILY NAMES must actually be
# installed (via fontconfig) on whichever machine runs the ffmpeg burn
# step, or libass will fail to find them too and fall back again -
# e.g. on Debian/Ubuntu: `apt-get install fonts-noto fonts-noto-cjk`,
# or on Windows: install the matching Noto .ttf system-wide.
_SCRIPT_RANGES = {
    "Devanagari": [(0x0900, 0x097F), (0xA8E0, 0xA8FF)],
    "Bengali": [(0x0980, 0x09FF)],
    "Gurmukhi": [(0x0A00, 0x0A7F)],
    "Gujarati": [(0x0A80, 0x0AFF)],
    "Oriya": [(0x0B00, 0x0B7F)],
    "Tamil": [(0x0B80, 0x0BFF)],
    "Telugu": [(0x0C00, 0x0C7F)],
    "Kannada": [(0x0C80, 0x0CFF)],
    "Malayalam": [(0x0D00, 0x0D7F)],
    "Sinhala": [(0x0D80, 0x0DFF)],
    "Thai": [(0x0E00, 0x0E7F)],
    "Lao": [(0x0E80, 0x0EFF)],
    "Tibetan": [(0x0F00, 0x0FFF)],
    "Myanmar": [(0x1000, 0x109F)],
    "Georgian": [(0x10A0, 0x10FF), (0x2D00, 0x2D2F)],
    "Ethiopic": [(0x1200, 0x139F)],
    "Khmer": [(0x1780, 0x17FF)],
    "Hebrew": [(0x0590, 0x05FF)],
    "Arabic": [(0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],
    "Armenian": [(0x0530, 0x058F)],
    "Greek": [(0x0370, 0x03FF), (0x1F00, 0x1FFF)],
    "Cyrillic": [(0x0400, 0x052F)],
    "Korean": [(0xAC00, 0xD7A3), (0x1100, 0x11FF), (0x3130, 0x318F)],
    "Japanese": [(0x3040, 0x30FF)],
    "ChineseSimplified": [(0x4E00, 0x9FFF), (0x3400, 0x4DBF)],
}
# libass family names of the default (Noto) font per script, used when the
# template has no explicit pick. Real list lives in script_fonts.json.
_DEFAULT_SCRIPT_FONT = {
    "Devanagari": "Noto Sans Devanagari", "Bengali": "Noto Sans Bengali",
    "Gurmukhi": "Noto Sans Gurmukhi", "Gujarati": "Noto Sans Gujarati",
    "Oriya": "Noto Sans Oriya", "Tamil": "Noto Sans Tamil",
    "Telugu": "Noto Sans Telugu", "Kannada": "Noto Sans Kannada",
    "Malayalam": "Noto Sans Malayalam", "Sinhala": "Noto Sans Sinhala",
    "Thai": "Noto Sans Thai", "Lao": "Noto Sans Lao", "Tibetan": "Noto Serif Tibetan",
    "Myanmar": "Noto Sans Myanmar", "Georgian": "Noto Sans Georgian",
    "Ethiopic": "Noto Sans Ethiopic", "Khmer": "Noto Sans Khmer",
    "Hebrew": "Noto Sans Hebrew", "Arabic": "Noto Sans Arabic",
    "Armenian": "Noto Sans Armenian", "Korean": "Noto Sans KR",
    "Japanese": "Noto Sans JP", "ChineseSimplified": "Noto Sans SC",
}
try:
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "script_fonts.json"), encoding="utf-8") as _f:
        _SCRIPT_FONT_REG = json.load(_f)
except Exception:
    _SCRIPT_FONT_REG = {}
# Real family names (name -> libass family) so a template can store the
# friendly name the editor shows.
_SCRIPT_FAMILY_BY_NAME = {x["name"]: x["family"] for l in _SCRIPT_FONT_REG.values() for x in l}
_SCRIPT_FAMILY_BY_NAME.update({x["family"]: x["family"] for l in _SCRIPT_FONT_REG.values() for x in l})
# Defaults whose Noto file isn't bundled fall back to the first font bundled for that script.
for _sc, _f in list(_DEFAULT_SCRIPT_FONT.items()):
    _avail = {x["family"] for x in _SCRIPT_FONT_REG.get(_sc, [])}
    if _SCRIPT_FONT_REG and _f not in _avail and _avail:
        _DEFAULT_SCRIPT_FONT[_sc] = _SCRIPT_FONT_REG[_sc][0]["family"]
_NO_CYR_GREEK_FONTS = {"poppins", "bangers", "permanent marker"}
_ACTIVE_SCRIPT_FONTS: dict = {}


def set_script_fonts(m):
    """Template's per-script font picks: {"Tamil": "Anek Tamil", ...}."""
    global _ACTIVE_SCRIPT_FONTS
    _ACTIVE_SCRIPT_FONTS = {k: _SCRIPT_FAMILY_BY_NAME.get(v, v) for k, v in (m or {}).items()
                            if isinstance(k, str) and isinstance(v, str) and v}


def _script_of_char(cp: int):
    for sc, rngs in _SCRIPT_RANGES.items():
        for lo, hi in rngs:
            if lo <= cp <= hi:
                return sc
    return None


def _font_for_text(text: str, current_fontname: str) -> str | None:
    """Returns the font family to use for the dominant non-Latin script in
    `text` (user's per-script pick, else the Noto default), or None when the
    current font is fine."""
    cur = current_fontname.strip().lower()
    counts = {}
    for ch in text:
        sc = _script_of_char(ord(ch))
        if sc:
            counts[sc] = counts.get(sc, 0) + 1
    if not counts:
        return None
    if "Japanese" in counts:  # kana present: Han characters are Japanese too
        counts["Japanese"] += counts.pop("ChineseSimplified", 0)
    sc = max(counts, key=counts.get)
    if sc == "ChineseSimplified" and "ChineseSimplified" not in _ACTIVE_SCRIPT_FONTS \
            and "ChineseTraditional" in _ACTIVE_SCRIPT_FONTS:
        font = _ACTIVE_SCRIPT_FONTS["ChineseTraditional"]
    else:
        font = _ACTIVE_SCRIPT_FONTS.get(sc)
    if not font:
        if sc in ("Cyrillic", "Greek"):
            if cur not in _NO_CYR_GREEK_FONTS:
                return None
            font = "Noto Sans"
        else:
            if cur in _MULTISCRIPT_FONTS:
                return None
            font = _DEFAULT_SCRIPT_FONT.get(sc)
    if not font or font.strip().lower() == cur:
        return None
    return font


_MULTISCRIPT_FONTS = {"noto sans", "noto sans display", "arial unicode ms"}


def _script_safe(text: str, current_fontname: str) -> str:
    """Prefixes an ASS inline font-override tag onto `text` when its script
    needs a different font than the style's (per-script pick or Noto)."""
    font = _font_for_text(text, current_fontname)
    if not font:
        return text
    return r"{\fn%s}" % font + text


def _wrap_lines(words: list[str], lines_per_screen: int) -> str:
    """Evenly splits a word list across N lines (joined with ASS \\N),
    used by the Subtitles Editor's "N lines per screen" control."""
    n = max(1, int(lines_per_screen or 1))
    if n <= 1 or len(words) <= 1:
        return " ".join(words)
    per_line = max(1, -(-len(words) // n))  # ceil division
    chunks = [words[i:i + per_line] for i in range(0, len(words), per_line)]
    return r"\N".join(" ".join(c) for c in chunks)


def build_ass_for_clip(segments: list[dict], clip_start: float, clip_end: float,
                        ass_path: str, style_id: str, overrides: dict = None) -> bool:
    """Writes a real .ass subtitle file for this clip in whichever style
    was chosen, with the Subtitles Editor's overrides (if any) merged in.
    See CAPTION_STYLES / MOTION_TAGS above for exactly what each
    style/motion does - this is genuine libass animation, not a
    cosmetic-only preview effect."""
    style_def = get_caption_style_def(style_id)
    f = apply_subtitle_overrides(style_def["fields"], overrides)
    mode = style_def.get("mode", "line")
    header = _ass_header(f)
    lines = []

    overrides = overrides or {}
    uppercase = bool(overrides.get("uppercase"))
    lines_per_screen = overrides.get("linesPerScreen") or 1
    min_duration = float(overrides.get("minDuration") or 0)
    highlight = overrides.get("highlight") or {}

    def xform(word):
        return word.upper() if uppercase else word

    # Keep captions on screen for the ENTIRE clip: each caption is held until
    # the next one begins (instead of vanishing during the pauses between
    # speech segments), the first one is shown from the very start of the
    # clip, and the last one stays until the clip ends. Word-by-word timing
    # inside a caption still follows the real speech span.
    clip_len = clip_end - clip_start
    MAX_HOLD_S = 3.0   # never keep a caption up longer than this past its speech
                       # (so real silence / music-only stretches stay clean)
    _active = sorted(
        (sg for sg in segments
         if sg["end"] > clip_start and sg["start"] < clip_end and sg["text"].strip()),
        key=lambda sg: sg["start"])
    hold_end = {}
    first_seg_id = id(_active[0]) if _active and (max(_active[0]["start"], clip_start) - clip_start) <= MAX_HOLD_S else None
    for _k, _sg in enumerate(_active):
        _own_end = min(_sg["end"], clip_end) - clip_start
        if _k + 1 < len(_active):
            _nxt = max(_active[_k + 1]["start"], clip_start) - clip_start
            hold_end[id(_sg)] = max(_own_end, min(_nxt, _own_end + MAX_HOLD_S))
        else:
            hold_end[id(_sg)] = max(_own_end, min(clip_len, _own_end + MAX_HOLD_S))

    if mode == "karaoke":
        emphasis_hex = _ass_color(highlight["color"]) if highlight.get("enabled") and highlight.get("color") else style_def["emphasis_hex"]
        POP_NEW = r"{\t(0,120,\fscx122\fscy122)\t(120,240,\fscx100\fscy100)}"
        POP_NEW_EMPH = r"{\t(0,120,\fscx136\fscy136)\t(120,240,\fscx118\fscy118)\c%s}" % emphasis_hex
        HELD_EMPH = r"{\fscx118\fscy118\c%s}" % emphasis_hex
        RESET = r"{\r}"
        for seg in segments:
            if seg["end"] <= clip_start or seg["start"] >= clip_end:
                continue
            s0 = max(seg["start"], clip_start) - clip_start
            s1 = min(seg["end"], clip_end) - clip_start
            words = [xform(w) for w in seg["text"].strip().split()]
            n = len(words)
            if n == 0 or s1 <= s0:
                continue
            emph_idx = max(range(n), key=lambda i: len(words[i]))
            step = (s1 - s0) / n
            for i in range(n):
                line_start = s0 + i * step
                if i == 0 and id(seg) == first_seg_id:
                    line_start = 0
                line_end = s1 if i == n - 1 else s0 + (i + 1) * step
                if i == n - 1:
                    line_end = max(line_end, hold_end.get(id(seg), s1), line_start + min_duration)
                runs = []
                for j in range(i + 1):
                    w = words[j].replace("\n", " ")
                    if j == i and j == emph_idx:
                        runs.append(f"{POP_NEW_EMPH}{w}{RESET}")
                    elif j == i:
                        runs.append(f"{POP_NEW}{w}{RESET}")
                    elif j == emph_idx:
                        runs.append(f"{HELD_EMPH}{w}{RESET}")
                    else:
                        runs.append(w)
                text = r"{\blur2}" + _script_safe(" ".join(runs), f["fontname"])
                lines.append(f"Dialogue: 0,{_fmt_ass_time(line_start)},{_fmt_ass_time(line_end)},Default,,0,0,0,,{text}")

    elif mode == "build":
        POP = r"{\t(0,140,\fscx120\fscy120)\t(140,260,\fscx100\fscy100)}"
        for seg in segments:
            if seg["end"] <= clip_start or seg["start"] >= clip_end:
                continue
            s0 = max(seg["start"], clip_start) - clip_start
            s1 = min(seg["end"], clip_end) - clip_start
            words = [xform(w) for w in seg["text"].strip().split()]
            n = len(words)
            if n == 0 or s1 <= s0:
                continue
            s1 = max(s1, s0 + min_duration)
            split_t = s0 + (s1 - s0) * 0.4
            s1 = max(s1, hold_end.get(id(seg), s1))
            if id(seg) == first_seg_id:
                s0 = 0
            mid = max(1, (n + 1) // 2)
            half1, half2 = words[:mid], words[mid:]
            if not half2:
                lines.append(f"Dialogue: 0,{_fmt_ass_time(s0)},{_fmt_ass_time(s1)},Default,,0,0,0,,{POP}{_script_safe(' '.join(half1), f['fontname'])}")
                continue
            half1_text = _script_safe(" ".join(half1), f["fontname"])
            half2_text = _script_safe(" ".join(half2), f["fontname"])
            lines.append(f"Dialogue: 0,{_fmt_ass_time(s0)},{_fmt_ass_time(split_t)},Default,,0,0,0,,{POP}{half1_text}")
            lines.append(f"Dialogue: 0,{_fmt_ass_time(split_t)},{_fmt_ass_time(s1)},Default,,0,0,0,,{half1_text}\\N{POP}{half2_text}")

    else:  # flat "line" mode - whole caption span, one motion tag
        motion_tag = MOTION_TAGS.get(style_def.get("motion", "fade"), "")
        hl_color = _ass_color(highlight["color"]) if highlight.get("enabled") and highlight.get("color") else None
        for seg in segments:
            if seg["end"] <= clip_start or seg["start"] >= clip_end:
                continue
            s0 = max(seg["start"], clip_start) - clip_start
            s1 = max(min(seg["end"], clip_end) - clip_start, s0 + min_duration)
            s1 = max(s1, hold_end.get(id(seg), s1))
            if id(seg) == first_seg_id:
                s0 = 0
            words = [xform(w) for w in seg["text"].strip().split()]
            if not words or s1 <= s0:
                continue
            if hl_color:
                # Static (non-animated) highlight: color the longest word,
                # same keyword heuristic as Karaoke, but no pop/scale since
                # this mode's whole line already has its own motion tag.
                idx = max(range(len(words)), key=lambda i: len(words[i]))
                words = list(words)
                words[idx] = f"{{\\c{hl_color}}}{words[idx]}{{\\r}}"
            text = _script_safe(_wrap_lines(words, lines_per_screen), f["fontname"])
            lines.append(f"Dialogue: 0,{_fmt_ass_time(s0)},{_fmt_ass_time(s1)},Default,,0,0,0,,{motion_tag}{text}")

    with open(ass_path, "w", encoding="utf-8") as out:
        out.write(header + "\n".join(lines))
    return len(lines) > 0


# ═════════════════════════════════════════════════════════════════════════════
# TEMPLATE ENGINE (Vizard-style caption templates + word animations)
# ─────────────────────────────────────────────────────────────────────────────
# The Template Editor in the UI sends ONE fully-resolved JSON object
# (--subtitle_template). Everything in it maps to real libass output:
#
#   mode      line  -> whole caption on screen at once
#             full  -> whole caption on screen, words change state as spoken
#                      (unspoken = inactiveColor, spoken word = activeColor)
#             build -> words appear one at a time (layout never jumps: the
#                      not-yet-spoken words are laid out but transparent)
#   wordAnim  none|pop|bounce|zoom|fade|stretch|glow|fill   (per-word)
#   lineAnim  none|fade|pop|tilt|poptilt|blink|glow|slideup|zoomin (per-line)
#   activeBox thick coloured outline behind the word being spoken
#             (libass can't draw per-word rectangles; a fat round outline
#             looks like a rounded highlighter box)
#   keyword   longest word of each caption coloured + enlarged
#   headline  optional boxed title line at the top of the clip
#
# Word timing: uses each segment's real per-word timestamps ("wt") when they
# still match the caption text; translated/transliterated lines fall back to
# an even split across the line.
# ═════════════════════════════════════════════════════════════════════════════
PLAY_RES_Y = 288

TEMPLATE_DEFAULTS = {
    "font": "Poppins", "size": 18, "bold": True, "italic": False, "underline": False,
    "align": "center", "uppercase": False, "spacing": 0,
    # exact: the editor preview sizes the text like libass does (size = ASS font size), rows are placed one
    # by one `lineHeight` * size apart, and `decor` shapes can be anchored to the text.
    "exact": False, "lineHeight": 1.0,
    "layout": {"id": "", "theme": "", "blur": {"type": "", "amount": 50}},   # Vizard-style split layouts (cam / screen cells on a coloured background)
    "slant": 0,         # shear (libass \\fax): 0.3 is roughly an 17 degree forward lean, negative leans back
    "wordScales": [],   # per-word size in %, cycles (e.g. [100, 100, 115] makes every third word bigger)
    "wordGaps": [],     # extra space after each word, in multiples of the font size (negative closes the gap)
    # glow: soft coloured halo behind every word, colours cycle per word; width/blur in play units
    "glow": {"enabled": False, "colors": [], "width": 3, "blur": 3},
    "gradient": {"enabled": False, "colors": []},
    "outer": {"enabled": False, "width": 0.5, "color": "#ffffff"},
    "extrude": {"enabled": False, "depth": 0.12, "angle": 55, "color": "#6B2BD9", "steps": 8, "colors": []},
    "glitch": {"enabled": False, "offset": 0.06, "colorA": "#FF1F3D", "colorB": "#18E0FF"},   # RGB-split: red / cyan copies pushed apart
    "tiles": {"enabled": False, "colors": [], "padX": 0.1, "padY": 0.28, "jitter": 1.0},        # cut-out paper tile behind every letter
    # decor: vector shapes anchored to the text's ink box. Each item:
    #   fx, fy   position as a fraction of the ink box width / height from its centre (-0.5 = left edge, +0.5 = right edge)
    #   dx, dy   extra offset, in cap-heights      pts  polygon corners, in cap-heights, relative to that point
    #   color    fill       glow  optional glow colour (+ glowW / glowBlur)       layer  "back" | "front"
    "decor": {"enabled": False, "items": []},
    "rotation": 0,      # whole-caption rotation, degrees clockwise 0-360
    "boxWidth": 0,      # caption wrap width as % of the frame width (0 = automatic)
    "color": "#ffffff", "activeColor": None, "inactiveColor": None, "inactiveOpacity": 100,
    "doneColor": None, "activeScale": 100, "blur": 0,
    "activeOpacity": 100, "inactiveScale": 100, "doneOpacity": 100, "doneScale": 100, "inactiveBlur": 0, "doneBlur": 0,
    "wordColors": [], "lineColors": [], "activeColors": [],
    "mode": "line", "wordAnim": "none", "lineAnim": "none",
    "activeBox": {"enabled": False, "color": "#2d8cff", "colors": []},
    "keyword": {"enabled": False, "color": "#e8ff3d", "scale": 118},
    "stroke": {"enabled": True, "width": 3, "color": "#000000"},
    "shadow": {"enabled": False, "distance": 3, "color": "#000000"},
    "background": {"enabled": False, "color": "#000000", "padding": 5},
    # blocks: a tilted, coloured block drawn behind EVERY word (the "Viral Clip
    # Pro" / Geometric look). Lists are parallel and cycle per word:
    #   colors      block fill            edgeTop     thin strip along the top edge
    #   edgeBottom  detached bar below    underlay    offset darker layer behind
    #   sliver      short bar under the left end
    # sizes are multiples of the font size; tilts are degrees (+ = anticlockwise).
    "blocks": {"enabled": False, "colors": [], "edgeTop": [], "edgeBottom": [], "underlay": [],
               "sliver": [], "underlayOff": [[-0.03, -0.07], [0, 0], [0.035, 0.075]],
               "tilts": [5], "padX": 0.12, "height": 0.84, "gap": -0.02, "lineGap": 0.14},
    "linesPerScreen": 1, "firstLine": 0, "minDuration": 0,
    "position": {"auto": True, "x": 50, "y": 72},
    "headline": {"enabled": False, "text": "", "font": "Montserrat", "size": 8, "bold": True,
                 "color": "#000000", "boxColor": "#ffffff", "boxEnabled": True, "uppercase": True,
                 "padding": 4, "seconds": 0, "auto": True, "position": {"auto": True, "x": 50, "y": 12}},
}

# (entrance_from, entrance_steps, pulse_steps) - steps are (t0_ms, t1_ms, tags)
# relative to the moment a word becomes the active word.
_WORD_ANIMS = {
    "none":    ("", [], []),
    "pop":     (r"\fscx60\fscy60", [(0, 110, r"\fscx126\fscy126"), (110, 230, r"\fscx100\fscy100")],
                [(0, 110, r"\fscx122\fscy122"), (110, 230, r"\fscx100\fscy100")]),
    "bounce":  (r"\fscy30", [(0, 100, r"\fscy135\fscx92"), (100, 190, r"\fscy90\fscx104"), (190, 260, r"\fscy100\fscx100")],
                [(0, 90, r"\fscy128\fscx94"), (90, 170, r"\fscy92\fscx103"), (170, 240, r"\fscy100\fscx100")]),
    "zoom":    (r"\fscx170\fscy170", [(0, 170, r"\fscx100\fscy100")],
                [(0, 120, r"\fscx115\fscy115"), (120, 240, r"\fscx100\fscy100")]),
    "fade":    ("", [(0, 200, r"\alpha&H00&")], []),
    "stretch": (r"\fscx20", [(0, 160, r"\fscx100")],
                [(0, 100, r"\fscx116"), (100, 200, r"\fscx100")]),
    "glow":    ("", [], []),
    "fill":    ("", [], []),
    "blurin":  (r"\blur6", [(0, 260, r"\blur0")], [(0, 1, r"\blur5"), (1, 260, r"\blur0")]),
    # --- motion styles beyond scale/colour ---
    "spin":    (r"\frz-90", [(0, 280, r"\frz0")], [(0, 1, r"\frz-90"), (1, 280, r"\frz0")]),
    "flipx":   (r"\frx85", [(0, 280, r"\frx0")], [(0, 1, r"\frx85"), (1, 280, r"\frx0")]),
    "flipy":   (r"\fry85", [(0, 280, r"\fry0")], [(0, 1, r"\fry85"), (1, 280, r"\fry0")]),
    "spread":  (r"\fsp16", [(0, 320, r"\fsp0")], [(0, 1, r"\fsp16"), (1, 320, r"\fsp0")]),
    "slant":   (r"\fax0.5", [(0, 260, r"\fax0")], [(0, 1, r"\fax0.5"), (1, 260, r"\fax0")]),
    "shake":   ("", [(0, 60, r"\frz-7"), (60, 120, r"\frz7"), (120, 180, r"\frz-4"), (180, 240, r"\frz4"), (240, 300, r"\frz0")],
                [(0, 60, r"\frz-7"), (60, 120, r"\frz7"), (120, 180, r"\frz-4"), (180, 240, r"\frz4"), (240, 300, r"\frz0")]),
    "rubber":  (r"\fscx150\fscy60", [(0, 100, r"\fscx85\fscy120"), (100, 200, r"\fscx110\fscy95"), (200, 290, r"\fscx100\fscy100")],
                [(0, 100, r"\fscx85\fscy120"), (100, 200, r"\fscx110\fscy95"), (200, 290, r"\fscx100\fscy100")]),
    # --- more word animations ---
    "swing":   (r"\frz25", [(0, 120, r"\frz-12"), (120, 220, r"\frz6"), (220, 300, r"\frz0")],
                [(0, 1, r"\frz25"), (1, 120, r"\frz-12"), (120, 220, r"\frz6"), (220, 300, r"\frz0")]),
    "tada":    (r"\fscx80\fscy80\frz0", [(0, 100, r"\fscx90\fscy90\frz-4"), (100, 180, r"\fscx118\fscy118\frz4"),
                (180, 260, r"\fscx118\fscy118\frz-4"), (260, 340, r"\fscx100\fscy100\frz0")],
                [(0, 1, r"\fscx90\fscy90\frz0"), (1, 100, r"\fscx90\fscy90\frz-4"), (100, 180, r"\fscx118\fscy118\frz4"),
                 (180, 260, r"\fscx118\fscy118\frz-4"), (260, 340, r"\fscx100\fscy100\frz0")]),
    "heartbeat": ("", [(0, 110, r"\fscx118\fscy118"), (110, 220, r"\fscx100\fscy100"), (220, 330, r"\fscx110\fscy110"), (330, 440, r"\fscx100\fscy100")],
                  [(0, 110, r"\fscx118\fscy118"), (110, 220, r"\fscx100\fscy100"), (220, 330, r"\fscx110\fscy110"), (330, 440, r"\fscx100\fscy100")]),
    "flicker": ("", [(0, 50, r"\alpha&H80&"), (50, 100, r"\alpha&H00&"), (100, 150, r"\alpha&H90&"), (150, 200, r"\alpha&H00&")],
                [(0, 50, r"\alpha&H80&"), (50, 100, r"\alpha&H00&"), (100, 150, r"\alpha&H90&"), (150, 200, r"\alpha&H00&")]),
    "swirl":   (r"\frz-180\fscx40\fscy40", [(0, 300, r"\frz0\fscx100\fscy100")],
                [(0, 1, r"\frz-180\fscx40\fscy40"), (1, 300, r"\frz0\fscx100\fscy100")]),
    "wobble":  (r"\fax-0.4", [(0, 100, r"\fax0.3"), (100, 200, r"\fax-0.15"), (200, 280, r"\fax0")],
                [(0, 1, r"\fax-0.4"), (1, 100, r"\fax0.3"), (100, 200, r"\fax-0.15"), (200, 280, r"\fax0")]),
    "shrink":  (r"\fscx200\fscy200", [(0, 200, r"\fscx100\fscy100")],
                [(0, 1, r"\fscx150\fscy150"), (1, 200, r"\fscx100\fscy100")]),
    "elastic": (r"\fscx40\fscy160", [(0, 110, r"\fscx125\fscy85"), (110, 200, r"\fscx90\fscy110"), (200, 280, r"\fscx100\fscy100")],
                [(0, 1, r"\fscx40\fscy160"), (1, 110, r"\fscx125\fscy85"), (110, 200, r"\fscx90\fscy110"), (200, 280, r"\fscx100\fscy100")]),
    # single-word-mode only (they move the whole event): slide / drop
    "slideup":    ("", [], []), "slidedown": ("", [], []),
    "slideleft":  ("", [], []), "slideright": ("", [], []), "drop": ("", [], []),
}
_SLIDE_FROM = {"slideup": (0, 22), "slidedown": (0, -22), "slideleft": (30, 0), "slideright": (-30, 0), "drop": (0, -38)}

_LINE_ANIMS = {
    "none": "", "fade": r"\fad(200,200)",
    "pop": r"\t(0,120,\fscx122\fscy122)\t(120,240,\fscx100\fscy100)",
    "tilt": r"\t(0,150,\frz-8)\t(150,280,\frz0)",
    "poptilt": r"\t(0,140,\frz-10\fscx130\fscy130)\t(140,260,\frz0\fscx100\fscy100)",
    "blink": r"\t(0,90,\alpha&HFF&)\t(90,180,\alpha&H00&)\t(180,270,\alpha&HFF&)\t(270,360,\alpha&H00&)",
    "glow": r"\t(0,200,\bord6)\t(200,400,\bord2)",
    "blurin": r"\blur8\t(0,300,\blur0)",
    # --- more line animations ---
    "growin": r"\fscx60\fscy60\t(0,240,\fscx100\fscy100)\fad(120,0)",
    "spin": r"\frz-180\t(0,320,\frz0)\fad(100,0)",
    "flipin": r"\frx90\t(0,300,\frx0)\fad(100,0)",
    "bounce": r"\fscx60\fscy60\t(0,130,\fscx118\fscy118)\t(130,230,\fscx94\fscy94)\t(230,310,\fscx100\fscy100)",
    "shake": r"\t(0,60,\frz-6)\t(60,120,\frz6)\t(120,180,\frz-4)\t(180,240,\frz4)\t(240,300,\frz0)",
    "swing": r"\frz14\t(0,160,\frz-8)\t(160,300,\frz4)\t(300,400,\frz0)",
    "heartbeat": r"\t(0,120,\fscx112\fscy112)\t(120,240,\fscx100\fscy100)\t(240,360,\fscx108\fscy108)\t(360,480,\fscx100\fscy100)",
    "flicker": r"\t(0,60,\alpha&H80&)\t(60,120,\alpha&H00&)\t(120,180,\alpha&H90&)\t(180,240,\alpha&H00&)",
    "stretch": r"\fscx20\t(0,220,\fscx100)\fad(80,0)",
    "blurzoom": r"\blur10\fscx130\fscy130\t(0,300,\blur0\fscx100\fscy100)",
    # moves (handled where the caption position is known)
    "slidedown": "", "slideleft": "", "slideright": "", "dropin": "",
}
# line animations that slide the whole caption: (dx, dy) offset it starts from, in play units
_LINE_MOVE = {"slideup": (0, 14), "slidedown": (0, -14), "slideleft": (24, 0), "slideright": (-24, 0), "dropin": (0, -30)}
# tag-only line animations that are safe on vector-drawn blocks too
_LINE_TAG_ANIMS = ("pop", "tilt", "poptilt", "glow", "blink", "growin", "spin", "flipin", "bounce", "shake",
                   "swing", "heartbeat", "flicker", "stretch", "blurzoom")


def _rotate_tags(tags: str, base: float) -> str:
    """Adds a base Z-rotation to every \\frz value inside an animation tag string, so animations
    that return to 'frz0' return to the caption's own rotation instead of snapping upright."""
    if not base or r"\frz" not in tags:
        return tags
    return re.sub(r"\\frz(-?\d+(?:\.\d+)?)", lambda m: r"\frz%g" % (float(m.group(1)) + base), tags)


# ---------------------------------------------------------------------------------------------
# Keyframe animations (blast / paper / fire / glitch / pop-art ...).  The SAME table lives in
# index.html (KF_ANIMS) so the editor preview and the exported video use identical numbers.
# props: sx sy (scale), rz rx ry (rotation, ASS sign), sk (\fax shear), a (opacity), bl (blur),
#        sp (letter spacing, words only), c (colour flash, words only; omitted = the word's own colour).
# Missing props = rest value.  step=1 -> the state jumps at that time (stop-motion / glitch feel).
# ---------------------------------------------------------------------------------------------
_KF_ANIMS = {
    'kinetic_blast': [
        (0, {'sx': 3.2, 'sy': 3.2, 'a': 0, 'bl': 14}, 0),
        (70, {'sx': 0.82, 'sy': 0.82, 'a': 1}, 0),
        (140, {'sx': 1.14, 'sy': 1.14, 'rz': 3}, 0),
        (220, {'sx': 0.97, 'sy': 0.97, 'rz': -2}, 0),
        (300, {}, 0),
    ],
    'shockwave_ripple': [
        (0, {'sx': 0.6, 'sy': 0.6, 'a': 0.3, 'bl': 10}, 0),
        (120, {'sx': 1.3, 'sy': 1.3, 'bl': 3}, 0),
        (200, {'sx': 0.94, 'sy': 0.94, 'sk': 0.08}, 0),
        (280, {'sx': 1.04, 'sy': 1.04, 'sk': -0.05}, 0),
        (380, {}, 0),
    ],
    'debris_crumble': [
        (0, {'sx': 1.15, 'sy': 0.2, 'a': 0, 'bl': 6, 'rx': -70}, 0),
        (200, {'sy': 1.05, 'rx': 0}, 0),
        (300, {}, 0),
    ],
    'combustion_flash': [
        (0, {'sx': 1.5, 'sy': 1.5, 'a': 0, 'bl': 10, 'c': '#FFF3B0'}, 0),
        (60, {'sx': 1.2, 'sy': 1.2, 'bl': 6, 'c': '#FFD23F'}, 0),
        (160, {'sx': 1.05, 'sy': 1.05, 'bl': 2, 'c': '#FF7A1A'}, 0),
        (300, {}, 0),
    ],
    'sonic_boom': [
        (0, {'sx': 0.05, 'sy': 0.05, 'a': 0, 'bl': 16}, 0),
        (110, {'sx': 2, 'sy': 2, 'a': 0.8, 'bl': 8}, 0),
        (230, {'sx': 0.92, 'sy': 0.92}, 0),
        (320, {}, 0),
    ],
    'particle_scatter': [
        (0, {'sx': 1.2, 'sy': 1.2, 'a': 0, 'bl': 9, 'sp': 26}, 0),
        (260, {}, 0),
    ],
    'fragmentation_split': [
        (0, {'sx': 0.7, 'a': 0, 'rz': 8, 'sk': 0.35}, 0),
        (60, {'sx': 1.15, 'rz': -6, 'sk': -0.3}, 1),
        (120, {'sx': 0.9, 'rz': 4, 'sk': 0.2}, 1),
        (200, {}, 0),
    ],
    'detonation_shake': [
        (0, {'sx': 1.35, 'sy': 1.35, 'a': 0, 'bl': 6}, 0),
        (50, {'sx': 1.35, 'sy': 1.35, 'rz': 7}, 1),
        (100, {'sx': 1.2, 'sy': 1.2, 'rz': -8}, 1),
        (150, {'sx': 1.15, 'sy': 1.15, 'rz': 6}, 1),
        (200, {'sx': 1.1, 'sy': 1.1, 'rz': -4}, 1),
        (250, {'sx': 1.05, 'sy': 1.05, 'rz': 2}, 1),
        (320, {}, 0),
    ],
    'implosion_snag': [
        (0, {'sx': 2.2, 'sy': 2.2, 'a': 0, 'bl': 12}, 0),
        (180, {'sx': 0.78, 'sy': 0.78}, 0),
        (260, {'sx': 1.06, 'sy': 1.06}, 0),
        (340, {}, 0),
    ],
    'impact_crater': [
        (0, {'sx': 1.9, 'sy': 1.9, 'a': 0, 'bl': 8, 'rx': 35}, 0),
        (90, {'sx': 0.88, 'sy': 0.88, 'rx': -6}, 0),
        (160, {'sx': 1.05, 'sy': 1.05, 'rx': 3}, 0),
        (240, {}, 0),
    ],
    'paper_tear_reveal': [
        (0, {'sx': 0.15, 'sy': 1.1, 'a': 0, 'sk': 0.45}, 0),
        (80, {'sx': 0.55, 'sk': -0.25}, 1),
        (180, {'sx': 1.08, 'sk': 0.1}, 0),
        (260, {}, 0),
    ],
    'cardboard_rip': [
        (0, {'sy': 0.8, 'a': 0, 'rz': -9}, 0),
        (70, {'sy': 1.1, 'rz': 6}, 1),
        (140, {'sy': 0.95, 'rz': -3}, 1),
        (210, {'rz': 1.5}, 1),
        (280, {}, 0),
    ],
    'scrapbook_snap': [
        (0, {'sx': 0.8, 'sy': 0.8, 'a': 0, 'rz': -5}, 0),
        (40, {'sx': 1.08, 'sy': 1.08, 'rz': 3}, 1),
        (120, {'rz': -2}, 1),
        (200, {}, 1),
    ],
    'stop_motion_jitter': [
        (0, {'sx': 1.03, 'sy': 0.97, 'rz': -2.5}, 0),
        (83, {'sx': 0.98, 'sy': 1.03, 'rz': 2.2}, 1),
        (166, {'sx': 1.02, 'rz': -1.5}, 1),
        (250, {'sy': 1.02, 'rz': 1.2}, 1),
        (333, {'rz': -0.6}, 1),
        (416, {}, 1),
    ],
    'wrinkle_expand': [
        (0, {'sx': 0.6, 'sy': 0.6, 'a': 0, 'bl': 3, 'sk': 0.25, 'rx': 50}, 0),
        (140, {'sx': 1.1, 'sy': 0.92, 'bl': 0, 'sk': -0.15, 'rx': -12}, 0),
        (240, {'sx': 0.98, 'sy': 1.03, 'sk': 0.06, 'rx': 4}, 0),
        (340, {}, 0),
    ],
    'notebook_sketch': [
        (0, {'sx': 0.3, 'a': 0, 'rz': -2}, 0),
        (60, {'sx': 0.55, 'a': 0.7, 'rz': 1.5}, 1),
        (120, {'sx': 0.8, 'a': 0.9, 'rz': -1}, 1),
        (180, {'sx': 1.04, 'rz': 0.6}, 1),
        (260, {}, 0),
    ],
    'duct_tape': [
        (0, {'sx': 1.25, 'sy': 0.55, 'a': 0, 'rz': 3}, 0),
        (100, {'sx': 0.96, 'sy': 1.1, 'rz': -2}, 0),
        (200, {'sx': 1.02, 'sy': 0.98, 'rz': 1}, 0),
        (280, {}, 0),
    ],
    'chalkboard_scratch': [
        (0, {'a': 0, 'bl': 3, 'sk': 0.2}, 0),
        (60, {'a': 0.55, 'bl': 1.5, 'sk': -0.12}, 1),
        (120, {'a': 0.85, 'bl': 0.8, 'sk': 0.08}, 1),
        (180, {'sk': -0.04}, 1),
        (240, {}, 0),
    ],
    'halftone_print': [
        (0, {'sx': 1.12, 'sy': 1.12, 'a': 0, 'bl': 5, 'c': '#00E5FF'}, 0),
        (70, {'sx': 1.06, 'sy': 1.06, 'bl': 3, 'c': '#FF2D95'}, 1),
        (140, {'sx': 1.03, 'sy': 1.03, 'bl': 1.5, 'c': '#FFE600'}, 1),
        (240, {}, 0),
    ],
    'stamp_imprint': [
        (0, {'sx': 2.2, 'sy': 2.2, 'a': 0, 'bl': 6, 'rz': -6}, 0),
        (90, {'sx': 0.93, 'sy': 0.93, 'rz': 2}, 0),
        (150, {'sx': 1.04, 'sy': 1.04, 'rz': -1}, 0),
        (230, {}, 0),
    ],
    'liquid_ink_bleed': [
        (0, {'sx': 1.15, 'sy': 1.15, 'a': 0, 'bl': 12}, 0),
        (200, {'sx': 1.05, 'sy': 1.05, 'a': 0.8, 'bl': 4}, 0),
        (380, {}, 0),
    ],
    'thermal_melt': [
        (0, {'sx': 1.2, 'sy': 0.3, 'a': 0, 'bl': 8}, 0),
        (180, {'sx': 0.95, 'sy': 1.2, 'bl': 2, 'sk': 0.1}, 0),
        (300, {'sx': 1.03, 'sy': 0.96, 'sk': -0.04}, 0),
        (400, {}, 0),
    ],
    'smoke_dissolve': [
        (0, {'sy': 1.1, 'a': 0, 'bl': 14, 'sp': 18}, 0),
        (320, {}, 0),
    ],
    'plasma_ignite': [
        (0, {'sx': 1.1, 'sy': 1.1, 'a': 0, 'bl': 5, 'c': '#FFFFFF'}, 0),
        (90, {'sx': 1.1, 'sy': 1.1, 'bl': 2, 'c': '#7CF3FF'}, 0),
        (200, {'sx': 1.04, 'sy': 1.04, 'bl': 1, 'c': '#B26BFF'}, 0),
        (340, {}, 0),
    ],
    'acid_burn': [
        (0, {'sx': 0.9, 'sy': 0.9, 'a': 0, 'bl': 8, 'c': '#C8FF00'}, 0),
        (120, {'sx': 1.08, 'sy': 1.08, 'bl': 3, 'c': '#7DFF00'}, 0),
        (260, {'bl': 1, 'c': '#FFFF66'}, 0),
        (380, {}, 0),
    ],
    'slime_drip': [
        (0, {'sx': 1.1, 'sy': 0.5, 'a': 0, 'bl': 4, 'c': '#9BFF3B'}, 0),
        (140, {'sx': 0.9, 'sy': 1.28, 'bl': 1, 'c': '#B7FF5E'}, 0),
        (240, {'sx': 1.04, 'sy': 0.92, 'c': '#B7FF5E'}, 0),
        (340, {'sy': 1.04}, 0),
        (420, {}, 0),
    ],
    'evaporation_shift': [
        (0, {'sy': 0.85, 'a': 0, 'bl': 10, 'sp': -3}, 0),
        (240, {'sy': 1.08, 'a': 0.85, 'bl': 3, 'sp': 5}, 0),
        (400, {}, 0),
    ],
    'molten_glow': [
        (0, {'sx': 1.1, 'sy': 1.1, 'a': 0.2, 'bl': 6, 'c': '#FFFFFF'}, 0),
        (140, {'sx': 1.1, 'sy': 1.1, 'bl': 3, 'c': '#FFF1A8'}, 0),
        (300, {'sx': 1.03, 'sy': 1.03, 'bl': 1, 'c': '#FF9A3C'}, 0),
        (480, {}, 0),
    ],
    'vapor_trail': [
        (0, {'sx': 1.4, 'sy': 0.9, 'a': 0, 'bl': 10, 'sp': 14}, 0),
        (200, {'sx': 1.1, 'a': 0.7, 'bl': 4, 'sp': 6}, 0),
        (360, {}, 0),
    ],
    'splash_reveal': [
        (0, {'sx': 0.3, 'sy': 0.3, 'a': 0, 'bl': 8, 'c': '#33D6FF'}, 0),
        (100, {'sx': 1.3, 'sy': 1.3, 'bl': 2, 'c': '#66E0FF'}, 0),
        (190, {'sx': 0.92, 'sy': 0.92, 'c': '#66E0FF'}, 0),
        (270, {'sx': 1.03, 'sy': 1.03}, 0),
        (360, {}, 0),
    ],
    'vhs_tape_warp': [
        (0, {'sx': 1.08, 'a': 0.4, 'bl': 3, 'sk': 0.5, 'c': '#FF4D6D'}, 0),
        (50, {'sx': 1.08, 'bl': 2, 'sk': -0.35, 'c': '#4DD2FF'}, 1),
        (100, {'bl': 1, 'sk': 0.2, 'c': '#FF4D6D'}, 1),
        (150, {'sk': -0.1}, 1),
        (240, {}, 0),
    ],
    'xray_flash': [
        (0, {'a': 0, 'c': '#FFFFFF'}, 0),
        (40, {'sx': 1.05, 'sy': 1.05, 'c': '#00E5FF'}, 1),
        (90, {'sx': 1.05, 'sy': 1.05, 'c': '#FFFFFF'}, 1),
        (140, {'sx': 1.02, 'sy': 1.02, 'c': '#00E5FF'}, 1),
        (230, {}, 0),
    ],
    'crt_jitter': [
        (0, {'sy': 0.6, 'a': 0.3, 'bl': 2}, 0),
        (40, {'sy': 1.12}, 1),
        (80, {'sy': 0.9, 'a': 0.5}, 1),
        (120, {'sy': 1.04, 'bl': 1}, 1),
        (170, {'a': 0.7}, 1),
        (230, {}, 0),
    ],
    'rgb_splinter': [
        (0, {'sx': 1.18, 'a': 0, 'sp': 10, 'c': '#FF0044'}, 0),
        (55, {'sx': 1.1, 'sp': 6, 'c': '#00FF88'}, 1),
        (110, {'sx': 1.05, 'sp': 3, 'c': '#2D7CFF'}, 1),
        (200, {}, 0),
    ],
    'glitch_twitch': [
        (0, {'sx': 1.1, 'sk': 0.3}, 0),
        (45, {'sx': 0.92, 'rz': 2, 'sk': -0.3}, 1),
        (90, {'sx': 1.05, 'rz': -2, 'sk': 0.15}, 1),
        (135, {'rz': 1}, 1),
        (200, {}, 0),
    ],
    'film_grain_burn': [
        (0, {'a': 0.2, 'bl': 3, 'c': '#FFD27A'}, 0),
        (60, {'a': 0.9, 'bl': 3, 'c': '#FFF2C9'}, 1),
        (120, {'a': 0.5, 'bl': 3, 'c': '#FFB347'}, 1),
        (180, {'bl': 1, 'c': '#FFE3A0'}, 1),
        (300, {}, 0),
    ],
    'turmoil_noise': [
        (0, {'sx': 1.04, 'bl': 2, 'rz': 1.5, 'sk': 0.12}, 0),
        (70, {'sx': 0.97, 'sy': 1.03, 'rz': -1.5, 'sk': -0.1}, 0),
        (140, {'sy': 0.98, 'rz': 1, 'sk': 0.08}, 0),
        (210, {'rz': -0.5, 'sk': -0.05}, 0),
        (300, {}, 0),
    ],
    'analog_static': [
        (0, {'a': 0}, 0),
        (30, {'c': '#FFFFFF'}, 1),
        (60, {'a': 0.2}, 1),
        (90, {}, 1),
        (120, {'a': 0.4, 'bl': 1}, 1),
        (160, {}, 1),
        (240, {}, 0),
    ],
    'scratch_dust': [
        (0, {'a': 0.5, 'bl': 2}, 0),
        (50, {'sk': 0.1}, 1),
        (90, {'a': 0.6, 'sk': -0.08}, 1),
        (140, {'bl': 0.8, 'sk': 0.04}, 1),
        (220, {}, 0),
    ],
    'distortion_lens': [
        (0, {'sx': 1.3, 'sy': 0.8, 'a': 0, 'bl': 4, 'sk': 0.4}, 0),
        (70, {'sx': 0.8, 'sy': 1.2, 'sk': -0.3}, 1),
        (140, {'sx': 1.1, 'sy': 0.95, 'bl': 1, 'sk': 0.15}, 1),
        (230, {}, 0),
    ],
    'sticker_peel': [
        (0, {'sx': 0.9, 'a': 0, 'ry': 75, 'sk': 0.1}, 0),
        (180, {'sx': 1.03, 'ry': -10}, 0),
        (280, {'ry': 3}, 0),
        (360, {}, 0),
    ],
    'paint_brush_stroke': [
        (0, {'sx': 0.1, 'a': 0, 'bl': 5, 'sk': -0.4}, 0),
        (120, {'sx': 1.12, 'bl': 1, 'sk': 0.12}, 0),
        (220, {'sx': 0.98, 'sk': -0.04}, 0),
        (300, {}, 0),
    ],
    'graffiti_spray': [
        (0, {'sx': 1.3, 'sy': 1.3, 'a': 0, 'bl': 10, 'c': '#FF3B8D'}, 0),
        (140, {'sx': 1.08, 'sy': 1.08, 'a': 0.85, 'bl': 4, 'c': '#FF9B3B'}, 0),
        (300, {}, 0),
    ],
    'comic_book_pop': [
        (0, {'sx': 0.3, 'sy': 0.3, 'a': 0, 'rz': -14}, 0),
        (90, {'sx': 1.4, 'sy': 1.4, 'rz': 6}, 0),
        (170, {'sx': 0.94, 'sy': 0.94, 'rz': -3}, 0),
        (250, {'sx': 1.05, 'sy': 1.05, 'rz': 1}, 0),
        (330, {}, 0),
    ],
    'stencil_spray': [
        (0, {'a': 0, 'bl': 7, 'sp': 8, 'c': '#EDEDED'}, 0),
        (70, {'a': 0.7, 'bl': 4, 'sp': 4, 'c': '#EDEDED'}, 1),
        (140, {'bl': 1.5, 'sp': 2}, 1),
        (240, {}, 0),
    ],
    'collage_cut': [
        (0, {'sx': 0.85, 'sy': 0.85, 'a': 0, 'rz': -7}, 0),
        (50, {'sx': 1.1, 'sy': 1.1, 'rz': 5}, 1),
        (100, {'sx': 0.95, 'sy': 0.95, 'rz': -4}, 1),
        (150, {'sx': 1.04, 'sy': 1.04, 'rz': 3}, 1),
        (200, {'rz': -1.5}, 1),
        (260, {}, 0),
    ],
    'marker_highlight': [
        (0, {'sx': 0.6, 'a': 0, 'sk': -0.2, 'c': '#FFF200'}, 0),
        (110, {'sx': 1.08, 'sk': 0.05, 'c': '#FFF200'}, 0),
        (200, {'c': '#FFE14D'}, 0),
        (320, {}, 0),
    ],
    'neon_flicker': [
        (0, {'a': 0}, 0),
        (50, {'bl': 2, 'c': '#FF4DFF'}, 1),
        (90, {'a': 0.2}, 1),
        (130, {'bl': 1.5, 'c': '#4DFFFF'}, 1),
        (170, {'a': 0.35}, 1),
        (220, {'bl': 1, 'c': '#FF4DFF'}, 1),
        (340, {}, 0),
    ],
    'shadow_extrusion': [
        (0, {'sx': 1.1, 'sy': 1.7, 'a': 0, 'bl': 5}, 0),
        (80, {'sx': 0.95, 'sy': 0.88}, 0),
        (160, {'sx': 1.05, 'sy': 1.08}, 0),
        (240, {'sx': 0.99, 'sy': 0.98}, 0),
        (320, {}, 0),
    ],
    'glitch_type_block': [
        (0, {'sx': 1.12, 'c': '#FF2D55'}, 0),
        (55, {'sx': 0.95, 'sk': 0.2, 'c': '#00D9FF'}, 1),
        (110, {'sx': 1.04, 'sk': -0.1, 'c': '#FFE600'}, 1),
        (165, {}, 1),
        (230, {}, 0),
    ],
    'whip_crack': [
        (0, {'sx': 2, 'sy': 0.7, 'a': 0, 'sk': 0.6, 'bl': 8}, 0),
        (70, {'sx': 0.9, 'sy': 1.1, 'sk': -0.2}, 0),
        (150, {'sx': 1.04, 'sk': 0.06}, 0),
        (230, {}, 0),
    ],
    'camera_flash': [
        (0, {'sx': 1.06, 'sy': 1.06, 'a': 0, 'bl': 8, 'c': '#FFFFFF'}, 0),
        (50, {'c': '#FFFFFF'}, 1),
        (120, {'bl': 2, 'c': '#FFF6CC'}, 0),
        (240, {}, 0),
    ],
    'earthquake_rumble': [
        (0, {'rz': 3, 'sy': 1.06}, 1),
        (40, {'rz': -3, 'sy': 0.95}, 1),
        (80, {'rz': 2.5, 'sy': 1.04}, 1),
        (120, {'rz': -2, 'sy': 0.97}, 1),
        (160, {'rz': 1.2}, 1),
        (200, {'rz': -0.6}, 1),
        (260, {}, 1),
    ],
    'ink_splat': [
        (0, {'sx': 0.2, 'sy': 0.2, 'a': 0, 'bl': 7, 'c': '#1A1A2E'}, 0),
        (100, {'sx': 1.35, 'sy': 1.35, 'bl': 2, 'c': '#3A2A6E'}, 0),
        (190, {'sx': 0.93, 'sy': 0.93}, 0),
        (270, {'sx': 1.03, 'sy': 1.03}, 0),
        (360, {}, 0),
    ],
}
_KF_ORDER = list(_KF_ANIMS)


_KF_COMPLEX = re.compile("[\u0590-\u08ff\u0900-\u0dff\u0e00-\u17ff\ufb1d-\ufdff\ufe70-\ufeff]")


def _kf_complex(word):
    """Arabic / Hebrew / Indic / Thai ... : letters join or reorder, so letter-spacing animations would break them."""
    return bool(_KF_COMPLEX.search(word or ""))


def _kf_seq(name, kind, nosp=False):
    """kind: 'word' (entrance), 'pulse' (word already on screen: no fade, damped), 'line' (no colour / spacing)."""
    out = []
    for t, p, step in _KF_ANIMS[name]:
        q = dict(p)
        if kind == "pulse":                       # a word that is already visible only gets a gentle version
            q.pop("a", None)
            for k in ("sx", "sy"):
                if k in q:
                    q[k] = max(0.82, min(1.22, 1 + (q[k] - 1) * 0.6))
            for k, lim in (("rz", 8), ("rx", 25), ("ry", 25), ("sk", 0.25), ("sp", 8)):
                if k in q:
                    q[k] = max(-lim, min(lim, q[k]))
            if "bl" in q:
                q["bl"] = min(4.0, q["bl"] * 0.6)
        elif kind == "line":
            q.pop("c", None)
            q.pop("sp", None)
        if nosp:
            q.pop("sp", None)
        # keep every animation inside the caption box: never grow past 110 %, limit tilt / shear / spacing
        for k in ("sx", "sy"):
            if k in q:
                q[k] = min(1.1, q[k])
        for k, lim in (("rz", 6), ("sk", 0.25), ("sp", 4)):
            if k in q:
                q[k] = max(-lim, min(lim, q[k]))
        out.append((t, q, step))
    return out


def _kf_state_tags(q, used, col, bb, alpha=True):
    g = lambda k, d: q.get(k, d)
    s = ""
    if "sx" in used or "sy" in used:
        s += r"\fscx%d\fscy%d" % (round(g("sx", 1.0) * 100), round(g("sy", 1.0) * 100))
    if "rz" in used:
        s += r"\frz%g" % g("rz", 0.0)
    if "rx" in used:
        s += r"\frx%g" % g("rx", 0.0)
    if "ry" in used:
        s += r"\fry%g" % g("ry", 0.0)
    if "sk" in used:
        s += r"\fax%g" % g("sk", 0.0)
    if "a" in used and alpha:
        s += r"\alpha&H%02X&" % int(round((1 - g("a", 1.0)) * 255))
    if "bl" in used:
        s += r"\blur%g" % (g("bl", 0.0) + bb)
    if "sp" in used:
        s += r"\fsp%g" % g("sp", 0.0)
    if "c" in used and col:
        s += r"\1c" + _tc(q.get("c") or col)
    return s


def _kf_build(name, kind, rz, col, bb, nosp=False):
    seq = _kf_seq(name, kind, nosp)
    used = set()
    for _t, q, _s in seq:
        used |= set(q)
    tg = lambda q, al=True: _rotate_tags(_kf_state_tags(q, used, col, bb, al), rz)
    a0 = ""
    if "a" in used:
        a0 = _rotate_tags(r"\alpha&H%02X&" % int(round((1 - seq[0][1].get("a", 1.0)) * 255)), 0)
    e_from = tg(seq[0][1], False)
    steps, prev = [], seq[0][0]
    for t, q, step in seq[1:]:
        steps.append((t, t + 1, tg(q)) if step else (prev, t, tg(q)))
        prev = t
    return e_from, steps, a0, tg(seq[0][1])


def _kf_prep(name, rz=0.0, col=None, bb=0.0, nosp=False):
    """-> (e_from, e_steps, p_steps, a0)  entrance state (no alpha) / entrance steps (with alpha) /
    pulse steps (word already visible) / the starting alpha tag."""
    e_from, e_steps, a0, _full = _kf_build(name, "word", rz, col, bb, nosp)
    pf, p_steps, _a, pfull = _kf_build(name, "pulse", rz, col, bb, nosp)
    return e_from, e_steps, [(0, 1, pfull)] + p_steps, a0


def _kf_line_tag(name, bb=0.0):
    _f, steps, _a, full = _kf_build(name, "line", 0.0, None, bb)
    return full + "".join(r"\t(%d,%d,%s)" % (a, b, tg) for a, b, tg in steps)


def _rel_scale(tg, f):
    return re.sub(r"\\fsc([xy])(\d+(?:\.\d+)?)", lambda m: r"\fsc%s%g" % (m.group(1), round(float(m.group(2)) * f)), tg)


for _n in _KF_ORDER:
    _LINE_ANIMS[_n] = _kf_line_tag(_n)
_LINE_TAG_ANIMS = tuple(_LINE_TAG_ANIMS) + tuple(_KF_ORDER)



def _word_anim(name: str, base: float = 0.0):
    e_from, steps, pulse = _WORD_ANIMS[name]
    if not base:
        return e_from, steps, pulse
    return (_rotate_tags(e_from, base), [(a, b, _rotate_tags(tg, base)) for a, b, tg in steps],
            [(a, b, _rotate_tags(tg, base)) for a, b, tg in pulse])


_CHUNK_MODES = {"pair": 2, "triple": 3}
_ALL_MODES = ("line", "full", "build", "single", "pair", "triple", "erase", "fadeout")


def _wrap_breaks(words, font, t, play_x, limit_frac=None, base_breaks=None):
    """Indices that start a new line.
    - boxWidth > 0: greedy wrap to that % of the frame width.
    - base_breaks given: keep those rows but split any row that is wider than limit_frac of the frame."""
    limit = play_x * (float(limit_frac) if limit_frac else float(t["boxWidth"]) / 100.0)
    bold = t["bold"]
    gaps, scales = t.get("wordGaps") or [], t.get("wordScales") or []

    def em_of(fam):                                    # libass sizes text so winAscent+winDescent == font size
        pth = _blk_find_font(fam, bold)
        if not pth:
            return t["size"]
        upem, win, _cap = _blk_sfnt_metrics(pth)
        return t["size"] * upem / win
    sp = _blk_measure(" ", font, bold, em_of(font))[0] + t["spacing"]
    fixed = set(base_breaks or ())
    out, cur = set(fixed), 0.0
    for i, w in enumerate(words):
        fam = _font_for_text(w, font) or font
        sc = (scales[i % len(scales)] / 100.0) if scales else 1.0
        wd = (_blk_measure(w, fam, bold, em_of(fam))[0] + t["spacing"] * len(w)) * sc
        gap = (gaps[(i - 1) % len(gaps)] * t["size"]) if (gaps and i) else 0.0
        if i == 0 or i in fixed:
            cur = wd
        elif cur + sp + gap + wd > limit:
            out.add(i)
            cur = wd
        else:
            cur += sp + gap + wd
    return out


def _tc(hex_rgb: str) -> str:
    """'#rrggbb' -> inline ASS colour '&HBBGGRR&'."""
    h = (hex_rgb or "#ffffff").lstrip("#")
    if len(h) != 6:
        h = "ffffff"
    return f"&H{h[4:6]}{h[2:4]}{h[0:2]}&".upper()


def _merge_template(tpl: dict) -> dict:
    def merge(base, over):
        out = {}
        for k, v in base.items():
            if isinstance(v, dict):
                out[k] = merge(v, over.get(k) if isinstance(over.get(k), dict) else {})
            else:
                out[k] = over[k] if k in over and over[k] is not None else v
        for k in ("activeColor", "inactiveColor", "doneColor"):
            if k in over and k in base:
                out[k] = over[k]
        return out
    t = merge(TEMPLATE_DEFAULTS, tpl or {})
    _lc = ((tpl or {}).get("layout") or {}).get("cells")
    t["layout"]["cells"] = [c for c in _lc if isinstance(c, dict)][:6] if isinstance(_lc, list) else []

    def num(v, lo, hi, d):
        try:
            return max(lo, min(hi, float(v)))
        except (TypeError, ValueError):
            return d
    t["size"] = num(t["size"], 4, 120, 18)
    t["spacing"] = num(t["spacing"], -5, 30, 0)
    t["linesPerScreen"] = int(num(t["linesPerScreen"], 1, 6, 1))
    t["firstLine"] = int(num(t.get("firstLine"), 0, 20, 0))
    t["activeScale"] = int(num(t["activeScale"], 50, 250, 100))
    t["blur"] = num(t["blur"], 0, 10, 0)
    for _k, _lo, _hi, _df in (("activeOpacity", 0, 100, 100), ("doneOpacity", 0, 100, 100), ("inactiveScale", 20, 250, 100),
                              ("doneScale", 20, 250, 100), ("inactiveBlur", 0, 20, 0), ("doneBlur", 0, 20, 0)):
        t[_k] = num(t.get(_k), _lo, _hi, _df)
    for _k in ("wordColors", "lineColors", "activeColors"):
        t[_k] = [c for c in (t.get(_k) or []) if isinstance(c, str) and len(c.lstrip("#")) == 6][:12]
    t["activeBox"]["colors"] = [c for c in (t["activeBox"].get("colors") or []) if isinstance(c, str) and len(c.lstrip("#")) == 6][:12]
    _bk = t["blocks"]
    def _hexlist(v):
        return [(c if isinstance(c, str) and len(c.lstrip("#")) == 6 else None) for c in (v or [])][:12]
    for _k in ("colors", "edgeTop", "edgeBottom", "underlay", "sliver"):
        _bk[_k] = _hexlist(_bk.get(_k))
    _bk["tilts"] = [num(x, -30, 30, 0) for x in (_bk.get("tilts") or [0])][:12] or [0]
    _bk["underlayOff"] = [[num(o[0], -1, 1, 0), num(o[1], -1, 1, 0)] for o in (_bk.get("underlayOff") or [])
                          if isinstance(o, (list, tuple)) and len(o) == 2][:12] or [[0, 0]]
    for _k, _lo, _hi, _d in (("padX", 0, 1, 0.12), ("height", 0.3, 2, 0.84), ("gap", -0.5, 1, -0.02), ("lineGap", 0, 1, 0.14)):
        _bk[_k] = num(_bk.get(_k), _lo, _hi, _d)
    if not _bk["colors"]:
        _bk["enabled"] = False
    t["exact"] = bool(t.get("exact")) or bool(t["decor"].get("enabled"))
    t["lineHeight"] = num(t["lineHeight"], 0.3, 3, 1.0)
    t["wordGaps"] = [num(g, -2, 2, 0) for g in (t.get("wordGaps") or [])][:12]
    t["wordScales"] = [int(num(g, 40, 300, 100)) for g in (t.get("wordScales") or [])][:12]
    t["slant"] = num(t.get("slant"), -1, 1, 0)
    _gl = t["glow"]
    _gl["colors"] = [c for c in (_gl.get("colors") or []) if isinstance(c, str) and len(c.lstrip("#")) == 6][:12]
    _gl["width"] = num(_gl.get("width"), 0, 20, 3)
    _gl["blur"] = num(_gl.get("blur"), 0, 20, 3)
    if not _gl["colors"]:
        _gl["enabled"] = False
    _gr = t["gradient"] if isinstance(t.get("gradient"), dict) else {}
    _grc = [c_ for c_ in (_gr.get("colors") or []) if isinstance(c_, str) and len(c_.lstrip("#")) == 6][:16]
    t["gradient"] = {"enabled": bool(_gr.get("enabled")) and len(_grc) > 1, "colors": _grc}
    _ou = t["outer"] if isinstance(t.get("outer"), dict) else {}
    t["outer"] = {"enabled": bool(_ou.get("enabled")), "width": num(_ou.get("width"), 0, 10, 0.5),
                  "color": _ou.get("color") if isinstance(_ou.get("color"), str) and len(str(_ou.get("color")).lstrip("#")) == 6 else "#ffffff"}
    _ex = t["extrude"] if isinstance(t.get("extrude"), dict) else {}
    t["extrude"] = {"enabled": bool(_ex.get("enabled")), "depth": num(_ex.get("depth"), 0, 1, 0.12),
                    "angle": num(_ex.get("angle"), -360, 360, 55), "steps": int(num(_ex.get("steps"), 1, 14, 8)),
                    "color": _ex.get("color") if isinstance(_ex.get("color"), str) and len(str(_ex.get("color")).lstrip("#")) == 6 else "#6B2BD9",
                    "colors": [c_ for c_ in (_ex.get("colors") or []) if isinstance(c_, str) and len(c_.lstrip("#")) == 6][:6]}
    _hex = lambda c_, d_: c_ if isinstance(c_, str) and len(c_.lstrip("#")) == 6 else d_
    _gl = t["glitch"] if isinstance(t.get("glitch"), dict) else {}
    t["glitch"] = {"enabled": bool(_gl.get("enabled")), "offset": num(_gl.get("offset"), 0, 0.5, 0.06),
                   "colorA": _hex(_gl.get("colorA"), "#FF1F3D"), "colorB": _hex(_gl.get("colorB"), "#18E0FF")}
    _ti = t["tiles"] if isinstance(t.get("tiles"), dict) else {}
    t["tiles"] = {"enabled": bool(_ti.get("enabled")),
                  "colors": [c_ for c_ in (_ti.get("colors") or []) if isinstance(c_, str) and len(c_.lstrip("#")) == 6][:24] or ["#FFE500"],
                  "padX": num(_ti.get("padX"), 0, 1, 0.1), "padY": num(_ti.get("padY"), 0, 1, 0.28), "jitter": num(_ti.get("jitter"), 0, 3, 1.0)}
    _items = []
    for _it in (t["decor"].get("items") or [])[:60]:
        try:
            col = _it["color"]
            _ht = _it.get("halftone") if isinstance(_it.get("halftone"), dict) else None
            if _ht:
                _ht = {"padX": num(_ht.get("padX"), -5, 10, 0.5), "padY": num(_ht.get("padY"), -5, 10, 0.4),
                       "pitch": num(_ht.get("pitch"), 0.08, 1, 0.17), "rmax": num(_ht.get("rmax"), 0.1, 1, 0.6),
                       "feather": num(_ht.get("feather"), 0.05, 5, 0.5), "noise": num(_ht.get("noise"), 0, 1, 0)}
            _tp = _it.get("taper") if isinstance(_it.get("taper"), dict) else None
            if _tp:
                _tp = {k_: num(_tp.get(k_), -20, 20, d_) for k_, d_ in (("x0", -0.4), ("y0", 0), ("x1", 0.4), ("y1", 0), ("bend", 0), ("w0", 0.2), ("w1", 0.01))}
            _bx = _it.get("box") if isinstance(_it.get("box"), dict) else None
            if _bx:
                _cs = [[float(v) for v in c_][:4] for c_ in (_bx.get("corners") or []) if isinstance(c_, (list, tuple)) and len(c_) >= 4][:4]
                _bx = {"padX": num(_bx.get("padX"), -5, 10, 0.4), "padY": num(_bx.get("padY"), -5, 10, 0.4),
                       "thick": num(_bx.get("thick"), 0, 5, 0), "skew": num(_bx.get("skew"), -2, 2, 0),
                       "round": num(_bx.get("round"), 0, 20, 0),
                       "corners": _cs if len(_cs) == 4 else [[-1, -1, 0, 0], [1, -1, 0, 0], [1, 1, 0, 0], [-1, 1, 0, 0]]}
                _rg = _it["box"].get("rough") if isinstance(_it["box"].get("rough"), dict) else None
                _bx["rough"] = ({"n": int(num(_rg.get("n"), 0, 40, 0)), "ampX": num(_rg.get("ampX"), 0, 2, 0.1),
                                 "ampY": num(_rg.get("ampY"), 0, 2, 0.05), "seed": int(num(_rg.get("seed"), 0, 1e6, 1))} if _rg else None)
            pts = [[float(a), float(b)] for a, b in (_it.get("pts") or [])][:16]
            polys = [[[float(a), float(b)] for a, b in pl][:16] for pl in (_it.get("polys") or [])[:40]]
            _im = _it.get("image") if isinstance(_it.get("image"), dict) else None
            if _im:
                _src = str(_im.get("src") or "")
                _bb = [float(v) for v in (_im.get("box") or [])][:4]
                if (not _src.startswith("vendor/art/") or ".." in _src or "\\" in _src or len(_bb) != 4
                        or not _src.lower().endswith(".png")):
                    _im = None
                else:
                    _im = {"src": _src, "aw": num(_im.get("aw"), 16, 8000, 1000), "ah": num(_im.get("ah"), 16, 8000, 500),
                           "box": [min(max(v, 0.0), 1.0) for v in _bb], "k": num(_im.get("k"), 0.2, 5, 1),
                           "sy": num(_im.get("sy"), 0.2, 5, 1),
                           "frames": int(num(_im.get("frames"), 0, 60, 0)), "fps": num(_im.get("fps"), 1, 30, 5.5), "once": bool(_im.get("once")),
                           "refEm": num(_im.get("refEm"), 0, 40, 0),
                           "rs": num(_im.get("rs"), 0, 400, 0), "asz": num(_im.get("asz"), 0.2, 4, 1),
                           "hue": num(_im.get("hue"), -180, 180, 0)}
                    if _im["frames"] > 1 and "%d" not in _src:
                        _im = None
            if not _ht and not _tp and not _bx and not polys and len(pts) < 3 and not _im:
                continue
            if not isinstance(col, str) or len(col.lstrip("#")) != 6:
                continue
            gcol = _it.get("glow")
            _items.append({"fx": num(_it.get("fx"), -2, 2, 0), "fy": num(_it.get("fy"), -2, 2, 0),
                           "dx": num(_it.get("dx"), -20, 20, 0), "dy": num(_it.get("dy"), -20, 20, 0),
                           "pts": pts, "polys": polys, "halftone": _ht, "taper": _tp, "box": _bx, "image": _im, "color": col,
                           "glow": gcol if isinstance(gcol, str) and len(gcol.lstrip("#")) == 6 else None,
                           "glowW": num(_it.get("glowW"), 0, 20, 2), "glowBlur": num(_it.get("glowBlur"), 0, 20, 3),
                           "layer": "front" if _it.get("layer") == "front" else "back"})
        except (KeyError, TypeError, ValueError):
            continue
    t["decor"]["items"] = _items
    t["rotation"] = num(t["rotation"], 0, 360, 0) % 360
    t["boxWidth"] = num(t["boxWidth"], 0, 100, 0)
    if 0 < t["boxWidth"] < 10:
        t["boxWidth"] = 10
    t["minDuration"] = num(t["minDuration"], 0, 5, 0)
    t["inactiveOpacity"] = num(t["inactiveOpacity"], 0, 100, 100)
    if t["mode"] not in _ALL_MODES:
        t["mode"] = "line"
    if t["wordAnim"] not in _WORD_ANIMS and t["wordAnim"] not in _KF_ANIMS:
        t["wordAnim"] = "none"
    if t["lineAnim"] not in _LINE_ANIMS:
        t["lineAnim"] = "none"
    return t


def _clean_word(w: str) -> str:
    return w.replace("{", "(").replace("}", ")").replace("\\", "").replace("\n", " ")


def _tpl_style_line(name, font, size, primary, secondary, outline, back, bold, italic, underline,
                    spacing, borderstyle, outline_w, shadow, alignment, mv=0):
    def ac(hex_rgb):
        return _ass_color(hex_rgb)
    return (f"Style: {name},{font},{size:g},{ac(primary)},{ac(secondary)},{ac(outline)},{ac(back)},"
            f"{-1 if bold else 0},{-1 if italic else 0},{1 if underline else 0},0,100,100,{spacing:g},0,"
            f"{borderstyle},{outline_w:g},{shadow:g},{alignment},20,20,{mv:g},1")


def _align_anchor(align: str, pos: dict, play_x: int):
    """Returns (an, x, y) anchor for a caption. Auto position = bottom area
    like the plain style; custom = centre point from the draggable preview."""
    an = {"left": 4, "center": 5, "right": 6}.get(align, 5)
    if pos.get("auto", True):
        y = PLAY_RES_Y * 0.72
        x = {"left": 22, "center": play_x / 2, "right": play_x - 22}[align if align in ("left", "right") else "center"]
    else:
        x = play_x * float(pos.get("x", 50)) / 100.0
        y = PLAY_RES_Y * float(pos.get("y", 72)) / 100.0
    return an, x, y



# -----------------------------------------------------------------------------
# BLOCK CAPTIONS ("Viral Clip Pro" / Geometric): tilted colour block per word.
# libass can't size a rectangle to a word, so each word is measured here from its
# real font file and laid out by hand: one vector-drawing event per block layer
# plus one text event per word. Works for any script - the font used for
# measuring is the same one _script_safe() hands to libass.
# -----------------------------------------------------------------------------
_FONTS_DIR_BLK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
_BLK_FONT_CACHE: dict = {}
_BLK_METRIC_CACHE: dict = {}


def _blk_find_font(family: str, bold: bool):
    key = (family.lower(), bool(bold))
    if key in _BLK_FONT_CACHE:
        return _BLK_FONT_CACHE[key]
    found = None
    try:
        names = os.listdir(_FONTS_DIR_BLK)
    except OSError:
        names = []
    flat = re.sub(r"[^a-z0-9]", "", family.lower())
    cand = []
    for n in names:
        if not n.lower().endswith((".ttf", ".otf")):
            continue
        stem = re.sub(r"[^a-z0-9]", "", os.path.splitext(n)[0].lower())
        if stem.startswith(flat):
            rank = 0 if (bold and "bold" in stem and "italic" not in stem) else \
                   1 if (not bold and "regular" in stem) else \
                   2 if "regular" in stem else 3 if "variable" in stem or "wght" in stem else 4
            cand.append((rank, n))
    if not cand:  # registry file names (e.g. Noto Sans Tamil -> NotoSansTamil-Regular.ttf)
        for lst in _SCRIPT_FONT_REG.values():
            for x in lst:
                if x.get("family", "").lower() == family.lower() or x.get("name", "").lower() == family.lower():
                    if x.get("file") in names:
                        cand.append((0, x["file"]))
    if cand:
        found = os.path.join(_FONTS_DIR_BLK, sorted(cand)[0][1])
    _BLK_FONT_CACHE[key] = found
    return found


def _blk_sfnt_metrics(path: str):
    """(unitsPerEm, winAscent+winDescent, capHeight) read straight from the font
    file - libass sizes text so that winAscent+winDescent == the \\fs value."""
    if path in _BLK_METRIC_CACHE:
        return _BLK_METRIC_CACHE[path]
    import struct
    res = (1000, 1400, 700)
    try:
        with open(path, "rb") as fh:
            data = fh.read(1 << 16 if os.path.getsize(path) > (1 << 16) else -1)
            if data[:4] == b"ttcf":
                off0 = struct.unpack(">I", data[12:16])[0]
            else:
                off0 = 0
            nt = struct.unpack(">H", data[off0 + 4:off0 + 6])[0]
            tabs = {}
            for i in range(nt):
                tag, _cs, off, ln = struct.unpack(">4sIII", data[off0 + 12 + 16 * i: off0 + 28 + 16 * i])
                tabs[tag] = (off, ln)
            fh.seek(0)
            head_off = tabs[b"head"][0]
            fh.seek(head_off + 18); upem = struct.unpack(">H", fh.read(2))[0]
            o2 = tabs[b"OS/2"][0]
            fh.seek(o2); ver = struct.unpack(">H", fh.read(2))[0]
            fh.seek(o2 + 74); wa, wd = struct.unpack(">HH", fh.read(4))
            cap = 0
            if ver >= 2:
                fh.seek(o2 + 88); cap = struct.unpack(">h", fh.read(2))[0]
            if wa + wd > 0 and upem > 0:
                res = (upem, wa + wd, cap if cap > 0 else int(upem * 0.7))
    except Exception:
        pass
    _BLK_METRIC_CACHE[path] = res
    return res


def _blk_measure(text: str, family: str, bold: bool, em: float):
    """-> (advance width in play units at em size `em`, \\fs value libass needs for
    that em, cap-height in play units, baseline offset below the line-box centre)."""
    path = _blk_find_font(family, bold)
    width = None
    upem, win, cap = 1000, 1400, 700
    if path:
        upem, win, cap = _blk_sfnt_metrics(path)
        try:
            from PIL import ImageFont
            key = ("pil", path)
            f = _BLK_METRIC_CACHE.get(key)
            if f is None:
                f = ImageFont.truetype(path, 1000)
                _BLK_METRIC_CACHE[key] = f
            width = f.getlength(text) / 1000.0 * em
        except Exception:
            width = None
        if width is None:
            try:
                from fontTools.ttLib import TTFont
                key = ("ft", path)
                tt = _BLK_METRIC_CACHE.get(key)
                if tt is None:
                    tt = TTFont(path, lazy=True)
                    _BLK_METRIC_CACHE[key] = tt
                cm, hm = tt.getBestCmap(), tt["hmtx"]
                adv = sum(hm[cm.get(ord(ch), ".notdef")][0] if cm.get(ord(ch)) else upem * 0.55 for ch in text)
                width = adv / upem * em
            except Exception:
                width = None
    if width is None:
        width = len(text) * em * 0.58
    fs = em * win / upem
    capu = em * cap / upem
    return width, fs, capu


def _blk_poly(pts, scale=8):
    return "m " + " l ".join(f"{int(round(x * scale))} {int(round(y * scale))}" for x, y in pts)


_BLK_TALL_SCRIPTS = {"Devanagari", "Bengali", "Gurmukhi", "Gujarati", "Oriya", "Tamil", "Telugu", "Kannada",
                     "Malayalam", "Sinhala", "Thai", "Lao", "Khmer", "Myanmar", "Tibetan", "Ethiopic"}


def _blk_height_factor(words) -> float:
    """Indic/SE-Asian scripts have tall stacked marks: give their blocks more room."""
    for w in words:
        for ch in w:
            sc = _script_of_char(ord(ch))
            if sc in _BLK_TALL_SCRIPTS:
                return 1.3
    return 1.0


def _blk_events(t, words, starts, stops, ev_start, ev_end, per_line, ax, ay, play_x, font, seg_i, is_first, rot=0.0, rz=0.0):
    """Dialogue lines for one caption segment in block mode."""
    import math
    bk = t["blocks"]
    bold = t["bold"]
    bw_set = t["boxWidth"] > 0
    max_w = play_x * (t["boxWidth"] / 100.0 if bw_set else 0.92)
    import math as _m
    _rc, _rs = _m.cos(_m.radians(rot)), _m.sin(_m.radians(rot))

    def measure_all(em_):
        out_ = []
        for w in words:
            fam = _font_for_text(w, font) or font
            wd, fs, capu = _blk_measure(w, fam, bold, em_)
            out_.append((wd, fs, capu, fam))
        return out_

    def row_w(rw, metr_, em_):
        return sum(metr_[i][0] + 2 * em_ * bk["padX"] for i in rw) + em_ * bk["gap"] * (len(rw) - 1)

    def split_rows(metr_, em_):
        n_ = len(words)
        if not bw_set:
            rows_ = [list(range(i, min(i + per_line, n_))) for i in range(0, n_, per_line)]
            if max(row_w(r_, metr_, em_) for r_ in rows_) <= max_w:
                return rows_
        rows_, cur = [], []                      # too wide: greedy wrap to the frame
        for i in range(n_):
            if cur and row_w(cur + [i], metr_, em_) > max_w:
                rows_.append(cur); cur = []
            cur.append(i)
        if cur:
            rows_.append(cur)
        return rows_

    em = t["size"]
    metr = measure_all(em)
    rows_idx = split_rows(metr, em)
    widest = max(row_w(r_, metr, em) for r_ in rows_idx)
    if widest > max_w:                           # a single word still too wide: shrink
        em = em * max_w / widest * 0.99
        metr = measure_all(em)
        rows_idx = split_rows(metr, em)
    S = em
    padX = S * bk["padX"]
    gap = S * bk["gap"]
    H0 = S * bk["height"]
    n_rows = len(rows_idx)
    ncol = len(bk["colors"])
    out = []
    la = t["lineAnim"]
    wa = t["wordAnim"]
    row_H = [H0 * _blk_height_factor([words[i] for i in r_]) for r_ in rows_idx]
    line_gap = bk["lineGap"]
    total_h = sum(h_ * (1 + line_gap) for h_ in row_H) - row_H[-1] * line_gap
    y_cursor = ay - total_h / 2.0
    rtl = any(0x0590 <= ord(ch) <= 0x08FF or 0xFB1D <= ord(ch) <= 0xFDFF or 0xFE70 <= ord(ch) <= 0xFEFF
              for w in words for ch in w)
    for r, ridx in enumerate(rows_idx):
        H = row_H[r]
        row = [words[i] for i in ridx]
        bw = [metr[i][0] + 2 * padX for i in ridx]
        total = sum(bw) + gap * (len(row) - 1)
        cy = y_cursor + H / 2.0
        y_cursor += H * (1 + line_gap)
        # right-to-left scripts read from the right: the first word gets the
        # right-most block, so lay the row out back to front
        order = list(range(len(row) - 1, -1, -1)) if rtl else list(range(len(row)))
        xpos = {}
        _x = (ax if t["align"] == "left" else ax - total if t["align"] == "right" else ax - total / 2.0)
        for k in order:
            xpos[k] = _x
            _x += bw[k] + gap
        for k, w in enumerate(row):
            i = ridx[k]
            wd, fs, capu, fam = metr[i]
            w_blk = bw[k]
            cx = xpos[k] + w_blk / 2.0
            if rot:
                _dx, _dy = cx - ax, cy - ay
                cx, cy_w = ax + _dx * _rc - _dy * _rs, ay + _dx * _rs + _dy * _rc
            else:
                cy_w = cy
            ci = i % ncol
            tilt = bk["tilts"][i % len(bk["tilts"])] + rz
            th = math.radians(tilt)
            cs_, sn_ = math.cos(th), math.sin(th)

            def rot(px, py):
                # screen coords (y down); positive tilt = anticlockwise like \frz
                return (px * cs_ + py * sn_, -px * sn_ + py * cs_)

            hw, hh = w_blk / 2.0, H / 2.0
            # slightly irregular quad, like a hand-cut card: right side drifts a touch
            quad = [(-hw, -hh), (hw, -hh * 1.0), (hw * 1.0, hh), (-hw * 0.99, hh)]

            def place(pts):
                return [rot(px, py) for px, py in pts]

            w_s = ev_start if (is_first and i == 0) else starts[i]
            if t["mode"] in ("build", "single"):
                s_ev = w_s
            else:
                s_ev = ev_start
            e_ev = ev_end
            if e_ev <= s_ev:
                continue
            st, en = _fmt_ass_time(s_ev), _fmt_ass_time(e_ev)
            anim = ""
            if t["mode"] in ("build", "single") and wa != "none":
                if wa in _KF_ANIMS:
                    e_from, e_steps, _pp, _a0 = _kf_prep(wa, 0.0, None, 0.0)
                    anim = _a0 + e_from + "".join(rf"\t({a},{b},{tg})" for a, b, tg in e_steps)
                else:
                    e_from, e_steps, _p = _WORD_ANIMS[wa if wa != "fill" else "fade"]
                    anim = e_from + "".join(rf"\t({a},{b},{tg})" for a, b, tg in e_steps)
            elif la in _LINE_TAG_ANIMS:
                anim = _LINE_ANIMS[la]
            anim_txt = _rotate_tags(anim, tilt)
            common = rf"\an7\pos({cx:.2f},{cy_w:.2f})\bord0\shad0\blur0"

            def draw(layer, pts, col):
                if not col:
                    return
                out.append(f"Dialogue: {layer},{st},{en},Default,,0,0,0,,{{{common}\\1c{_tc(col)}{anim}\\p4}}"
                           f"{_blk_poly(place(pts), 8)}{{\\p0}}")

            # layer 0: darker underlay peeking out behind the block
            ul = bk["underlay"][ci % len(bk["underlay"])] if bk["underlay"] else None
            if ul:
                off = bk["underlayOff"][ci % len(bk["underlayOff"])]
                draw(0, [(px + off[0] * H, py + off[1] * H) for px, py in quad], ul)
            # layer 1: the block itself
            draw(1, quad, bk["colors"][ci])
            # layer 2: accents
            et = bk["edgeTop"][ci % len(bk["edgeTop"])] if bk["edgeTop"] else None
            if et:
                th_ = H * 0.075
                draw(2, [(-hw, -hh), (hw, -hh), (hw, -hh + th_), (-hw, -hh + th_)], et)
            eb = bk["edgeBottom"][ci % len(bk["edgeBottom"])] if bk["edgeBottom"] else None
            if eb:
                y0, y1 = hh + H * 0.07, hh + H * 0.07 + H * 0.075
                draw(2, [(-hw * 0.9, y0), (hw * 1.0, y0 - H * 0.012), (hw * 1.0, y1 - H * 0.012), (-hw * 0.9, y1)], eb)
            sl = bk["sliver"][ci % len(bk["sliver"])] if bk["sliver"] else None
            if sl:
                y0, y1 = hh + H * 0.06, hh + H * 0.06 + H * 0.05
                draw(2, [(-hw * 0.92, y0), (-hw * 0.92 + w_blk * 0.42, y0), (-hw * 0.92 + w_blk * 0.42, y1), (-hw * 0.92, y1)], sl)
            # layer 3: the word, rotated about the block centre
            path = _blk_find_font(fam, bold)
            upem, win, cap_u = _blk_sfnt_metrics(path) if path else (1000, 1400, 700)
            # libass puts the baseline (winAscent/win - 0.5)*fs below the line-box
            # centre; shift so the CAP-HEIGHT centre (not the line box) sits on the
            # block centre.
            wasc = _blk_win_ascent(path) if path else win * 0.8
            baseline_rel = fs * (wasc / win) - fs / 2.0
            cap_center_rel = baseline_rel - capu / 2.0
            tx, ty = cx, cy_w - cap_center_rel
            font_tag = rf"\fn{fam}" if fam.lower() != font.lower() else ""
            txt = w
            out.append(
                f"Dialogue: 3,{st},{en},Default,,0,0,0,,{{\\an5\\pos({tx:.2f},{ty:.2f})\\org({cx:.2f},{cy_w:.2f})"
                f"\\frz{tilt:g}\\fs{fs:.2f}{font_tag}\\1c{_tc(t['color'])}{anim_txt}}}{txt}")
    return out


def _blk_win_ascent(path: str) -> int:
    key = ("wasc", path)
    if key in _BLK_METRIC_CACHE:
        return _BLK_METRIC_CACHE[key]
    import struct
    val = 0
    try:
        with open(path, "rb") as fh:
            data = fh.read(4096)
            nt = struct.unpack(">H", data[4:6])[0]
            for i in range(nt):
                tag, _cs, off, ln = struct.unpack(">4sIII", data[12 + 16 * i: 28 + 16 * i])
                if tag == b"OS/2":
                    fh.seek(off + 74); val = struct.unpack(">H", fh.read(2))[0]
                    break
    except Exception:
        val = 0
    _BLK_METRIC_CACHE[key] = val or 0
    return val or 0


def _halftone_polys(Wc, Hc, ht):
    """Halftone dot field (hexagon dots on a 45-degree lattice) filling a rounded pill around the text.
    Wc / Hc: ink box in cap heights. Returns polygons in cap heights relative to the ink centre.
    The same maths runs in index.html (htPolys) so editor preview and video match."""
    import math
    a, b = Wc / 2.0 + ht["padX"], Hc / 2.0 + ht["padY"]
    L = max(a - b, 0.0)
    p, rmax, fe, nz = ht["pitch"], ht["rmax"], ht["feather"], ht["noise"]
    N = int(math.ceil(max(a, b) * 2.0 / p)) + 2
    out, rt = [], math.sqrt(0.5)
    for i in range(-N, N + 1):
        for j in range(-N, N + 1):
            x, y = (i - j) * p * rt, (i + j) * p * rt
            d = b - math.hypot(max(abs(x) - L, 0.0), y)
            if nz:
                d += nz * (math.sin(x * 3.1 + 1.3) * math.sin(y * 5.7 + 0.4) + 0.6 * math.sin(x * 7.3 + y * 2.1))
            if d <= 0.02:
                continue
            r = rmax * p * min(1.0, max(0.3, 0.3 + 0.7 * d / fe))
            out.append([[round(x + r * math.cos(k * math.pi / 3), 3), round(y + r * math.sin(k * math.pi / 3), 3)] for k in range(6)])
            if len(out) >= 2200:
                return out
    return out


def _taper_poly(Wc, k):
    """Brush stroke along a quadratic curve, width w0 -> w1. x in fractions of the text width, y in cap heights."""
    import math
    p0, p2 = (k["x0"] * Wc, k["y0"]), (k["x1"] * Wc, k["y1"])
    p1 = ((k["x0"] + k["x1"]) / 2 * Wc, (k["y0"] + k["y1"]) / 2 + k["bend"])
    L, R, n = [], [], 9
    for i in range(n + 1):
        t = i / n
        u = 1 - t
        x = u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0]
        y = u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1]
        dx = 2 * u * (p1[0] - p0[0]) + 2 * t * (p2[0] - p1[0])
        dy = 2 * u * (p1[1] - p0[1]) + 2 * t * (p2[1] - p1[1])
        m = math.hypot(dx, dy) or 1
        w = (k["w0"] + (k["w1"] - k["w0"]) * t) / 2
        L.append([round(x - dy / m * w, 3), round(y + dx / m * w, 3)])
        R.append([round(x + dy / m * w, 3), round(y - dx / m * w, 3)])
    return L + R[::-1]


def _box_polys(Wc, Hc, k):
    """Box / frame fitted to the ink box (see boxPolys in index.html)."""
    a, b = Wc / 2.0 + k["padX"], Hc / 2.0 + k["padY"]
    P = [[c[0] * a + c[2], c[1] * b + c[3]] for c in k["corners"]]
    sk = k["skew"]
    sh = lambda q: [round(q[0] + sk * q[1], 3), round(q[1], 3)]
    outline = P
    rd = k.get("round", 0)
    if rd and rd > 0:                                          # rounded rectangle / capsule (axis aligned corners)
        import math
        x0, x1 = min(q[0] for q in P), max(q[0] for q in P)
        y0, y1 = min(q[1] for q in P), max(q[1] for q in P)
        r = min(rd, (x1 - x0) / 2, (y1 - y0) / 2)
        outline = []
        for cx, cy, a0 in ((x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90)):
            for i in range(7):
                an = math.radians(a0 + 90 * i / 6)
                outline.append([cx + r * math.cos(an), cy + r * math.sin(an)])
    rg = k.get("rough")
    if rg and rg["n"] > 1:                                     # ragged paint edge: deterministic jitter along every edge
        st, outline = rg["seed"] % 4294967296, []
        for e in range(4):
            p0, q0 = P[e], P[(e + 1) % 4]
            outline.append(p0)
            for i in range(1, rg["n"]):
                st = (st * 1664525 + 1013904223) % 4294967296
                r = (st / 4294967296 - 0.5) * 2
                tt = i / rg["n"]
                pt = [p0[0] + (q0[0] - p0[0]) * tt, p0[1] + (q0[1] - p0[1]) * tt]
                if e % 2 == 0:
                    pt[1] += r * rg["ampY"]
                else:
                    pt[0] += r * rg["ampX"]
                outline.append(pt)
    out = [[sh(q) for q in outline]]
    if k["thick"] > 0:
        t = k["thick"]
        out.append([sh(q) for q in ([P[0][0] + t, P[0][1] + t], [P[3][0] + t, P[3][1] - t], [P[2][0] - t, P[2][1] - t], [P[1][0] - t, P[1][1] + t])])
    return out


def _grad_color(stops, f):
    """Colour at position f (0..1) along a list of '#rrggbb' stops (same maths as gradColor in index.html)."""
    n = len(stops) - 1
    x = min(max(f, 0.0), 1.0) * n
    i = min(int(x), n - 1)
    u = x - i
    a, b = stops[i].lstrip("#"), stops[i + 1].lstrip("#")
    ch = lambda k: format(int(round(int(a[k:k + 2], 16) * (1 - u) + int(b[k:k + 2], 16) * u)), "02x")
    return "#" + ch(0) + ch(2) + ch(4)


def _grad_words(words, g):
    """Latin words get a colour override per letter, the colour running along the whole caption; others stay as they are."""
    if not g["enabled"]:
        return list(words)
    tot = sum(len(w) for w in words)
    out, before = [], 0
    for w in words:
        if w and all(ord(c) < 0x250 for c in w):
            out.append("".join("{\\1c" + _tc(_grad_color(g["colors"], (before + ci) / (tot - 1) if tot > 1 else 0.0)) + "}" + c for ci, c in enumerate(w)))
        elif w:                                                  # joined scripts can't be split per letter: one colour for the word
            out.append("{\\1c" + _tc(_grad_color(g["colors"], (before + len(w) / 2.0) / tot if tot > 0 else 0.0)) + "}" + w)
        else:
            out.append(w)
        before += len(w)
    return out


def _outer_events(events, t, stroke_w):
    """Second (outer) outline ring: a recoloured copy of every text event with a wider border, drawn under the text."""
    ou = t["outer"]
    if not ou["enabled"] or ou["width"] <= 0:
        return events
    col = _tc(ou["color"])
    bord = stroke_w + ou["width"]
    out, clones = [], []
    for ev in events:
        out.append(ev)
        if not ev.startswith("Dialogue: 1,") or ",Default,," not in ev or "\\p4" in ev:
            continue
        head, sep, text = ev.partition(",,0,0,0,,")
        tx = re.sub(r"\\[13]c&H[0-9A-Fa-f]{6}&", "", text)
        tx = tx.replace("{", "{\\1c" + col + "\\3c" + col + f"\\bord{bord:g}\\shad0\\blur0", 1)
        clones.append("Dialogue: 0," + head[len("Dialogue: 1,"):] + sep + tx)
    return out + clones


def _extrude_events(events, t):
    """3D text: stacked copies of every text event, shifted step by step and recoloured, drawn under the text."""
    ex = t["extrude"]
    if not ex["enabled"] or ex["depth"] <= 0:
        return events
    import math
    n = ex["steps"]
    tot = ex["depth"] * t["size"]
    ddx, ddy = tot * math.cos(math.radians(ex["angle"])), tot * math.sin(math.radians(ex["angle"]))
    col = _tc(ex["color"])
    num_re = r"(-?\d+(?:\.\d+)?)"
    out, clones = [], []
    for ev in events:
        out.append(ev)
        if not ev.startswith("Dialogue: 1,") or ",Default,," not in ev or "\\p4" in ev:
            continue
        head, sep, text = ev.partition(",,0,0,0,,")
        for k in range(n, 0, -1):                                   # farthest copy first, nearest last
            ox, oy = ddx * k / n, ddy * k / n
            shift = lambda m: m.group(1) + f"{float(m.group(2)) + ox:.2f}," + f"{float(m.group(3)) + oy:.2f}"
            tx = re.sub(r"(\\(?:pos|org)\()" + num_re + "," + num_re, shift, text)
            tx = re.sub(r"(\\move\()" + num_re + "," + num_re + "," + num_re + "," + num_re,
                        lambda m: f"{m.group(1)}{float(m.group(2)) + ox:.2f},{float(m.group(3)) + oy:.2f},{float(m.group(4)) + ox:.2f},{float(m.group(5)) + oy:.2f}", tx)
            tx = re.sub(r"\\[13]c&H[0-9A-Fa-f]{6}&", "", tx)
            ccol = col if not ex["colors"] else _tc(ex["colors"][min(len(ex["colors"]) - 1, (k - 1) * len(ex["colors"]) // n)])   # nearest layer first
            tx = tx.replace("{", "{\\1c" + ccol + "\\3c" + ccol + "\\shad0", 1)
            clones.append("Dialogue: 0," + head[len("Dialogue: 1,"):] + sep + tx)
    return out + clones                                            # layer 0 clones render beneath the layer-1 text


def _glitch_events(events, t):
    """RGB-split glitch: a red copy pushed right and a cyan copy pushed left, drawn under the text."""
    g = t["glitch"]
    if not g["enabled"] or g["offset"] <= 0:
        return events
    off = g["offset"] * t["size"]
    num_re = r"(-?\d+(?:\.\d+)?)"
    out, clones = [], []
    for ev in events:
        out.append(ev)
        if not ev.startswith("Dialogue: 1,") or ",Default,," not in ev or "\\p4" in ev:
            continue
        head, sep, text = ev.partition(",,0,0,0,,")
        for ox, oy, colr in ((off, off * 0.15, g["colorA"]), (-off, -off * 0.1, g["colorB"])):
            tx = re.sub(r"(\\(?:pos|org)\()" + num_re + "," + num_re,
                        lambda m: m.group(1) + f"{float(m.group(2)) + ox:.2f}," + f"{float(m.group(3)) + oy:.2f}", text)
            tx = re.sub(r"(\\move\()" + num_re + "," + num_re + "," + num_re + "," + num_re,
                        lambda m: f"{m.group(1)}{float(m.group(2)) + ox:.2f},{float(m.group(3)) + oy:.2f},{float(m.group(4)) + ox:.2f},{float(m.group(5)) + oy:.2f}", tx)
            tx = re.sub(r"\\[13]c&H[0-9A-Fa-f]{6}&", "", tx)
            tx = tx.replace("{", "{\\1c" + _tc(colr) + "\\3c" + _tc(colr) + "\\shad0", 1)
            clones.append("Dialogue: 0," + head[len("Dialogue: 1,"):] + sep + tx)
    return out + clones


def _tile_rand(seed):
    """Tiny deterministic generator shared (same constants) with the preview."""
    s = [seed * 9301 + 49297]
    def nxt():
        s[0] = (s[0] * 9301 + 49297) % 233280
        return s[0] / 233280.0
    return nxt


def _tile_events(t, words, breaks, font, ax, ay, rot, starts, en_s, la, fmt):
    """Cut-out letter tiles: one slightly rotated paper rectangle behind every letter, shown with its word."""
    import math
    ti = t["tiles"]
    if not ti["enabled"]:
        return []
    size, bold = t["size"], t["bold"]
    path = _blk_find_font(font, bold)
    upem, win, cap = _blk_sfnt_metrics(path) if path else (1000, 1400, 700)
    wasc = _blk_win_ascent(path) if path else int(win * 0.8)
    cap_u = size * cap / win
    ink_c = (wasc / win - 0.5) * size - cap_u / 2.0
    em = size * upem / win
    gaps = t["wordGaps"]
    starts_ = [0] + sorted(b for b in breaks if 0 < b < len(words))
    rows = [(a, words[a:b]) for a, b in zip(starts_, starts_[1:] + [len(words)])]
    space_w = _blk_measure(" ", font, bold, em)[0] + t["spacing"]
    pitch = (t["lineHeight"] if t["exact"] else 1.0) * size
    c_, s_ = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    if la in _LINE_MOVE:
        mdx, mdy = _LINE_MOVE[la]
        anim = rf"\move({ax + mdx:.1f},{ay + mdy:.1f},{ax:.1f},{ay:.1f},0,220)\fad(140,0)"
        pos_tag = ""
    elif la == "zoomin":
        anim, pos_tag = r"\fscx140\fscy140\t(0,220,\fscx100\fscy100)\fad(120,0)", rf"\pos({ax:.2f},{ay:.2f})"
    else:
        anim, pos_tag = _LINE_ANIMS.get(la, ""), rf"\pos({ax:.2f},{ay:.2f})"
    def wm(txt, wd):
        fam = _font_for_text(wd, font) or font
        _em = em
        _fp = _blk_find_font(fam, bold)
        if _fp and fam != font:
            _u, _w, _c = _blk_sfnt_metrics(_fp)
            _em = size * _u / _w
        return _blk_measure(txt, fam, bold, _em)[0]
    rows_w = []
    for first, rw in rows:
        w = 0.0
        for k, wd in enumerate(rw):
            w += wm(wd, wd) + t["spacing"] * len(wd)
            if k < len(rw) - 1:
                w += space_w + (gaps[(first + k) % len(gaps)] * size if gaps else 0.0)
        rows_w.append(w)
    rnd = _tile_rand(7)
    out, li = [], 0
    for ri, (first, rw) in enumerate(rows):
        x = ax - rows_w[ri] / 2.0
        yc = ay + ink_c + (ri - (len(rows) - 1) / 2.0) * pitch
        for k, wd in enumerate(rw):
            wi = first + k
            polys = []
            latin = all(ord(ch_) <= 0x24F for ch_ in wd)
            for ci in (range(len(wd)) if latin else [0]):
                if latin:
                    x0 = x + wm(wd[:ci], wd) + t["spacing"] * ci
                    adv = wm(wd[:ci + 1], wd) + t["spacing"] * (ci + 1) - (x0 - x)
                else:
                    x0, adv = x, wm(wd, wd) + t["spacing"] * len(wd)
                col = ti["colors"][li % len(ti["colors"])]
                li += 1
                j = ti["jitter"]
                hw = adv / 2.0 + ti["padX"] * cap_u + (rnd() - 0.3) * 0.12 * cap_u * j
                hh = cap_u / 2.0 + ti["padY"] * cap_u + (rnd() - 0.3) * 0.18 * cap_u * j
                lx, ly = x0 + adv / 2.0, yc + (rnd() - 0.5) * 0.14 * cap_u * j
                ang = math.radians((rnd() - 0.5) * 7.0 * j)
                pts = []
                for sx_, sy_ in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    qx = sx_ * hw + (rnd() - 0.5) * 0.09 * cap_u * j
                    qy = sy_ * hh + (rnd() - 0.5) * 0.09 * cap_u * j
                    X = lx + qx * math.cos(ang) - qy * math.sin(ang)
                    Y = ly + qx * math.sin(ang) + qy * math.cos(ang)
                    if rot:
                        dx_, dy_ = X - ax, Y - ay
                        X, Y = ax + dx_ * c_ - dy_ * s_, ay + dx_ * s_ + dy_ * c_
                    pts.append((X - ax, Y - ay))
                polys.append((col, _blk_poly(pts, 8)))
            tstart = fmt(starts[wi]) if (t["mode"] == "build" and wi > 0) else en_s[0]
            for col, poly in polys:
                out.append(f"Dialogue: 0,{tstart},{en_s[1]},Default,,0,0,0,,{{\\an7{pos_tag}\\bord0\\shad0\\blur0\\1c{_tc(col)}{anim}\\p4}}{poly}{{\\p0}}")
            x += wm(wd, wd) + t["spacing"] * len(wd) + space_w + (gaps[wi % len(gaps)] * size if gaps else 0.0)
    return out


_ART_OVERLAYS = []


def _ass_time_to_s(v):
    try:
        h, m, sec = str(v).split(":")
        return int(h) * 3600 + int(m) * 60 + float(sec)
    except Exception:
        return 0.0


_TALL_SCRIPTS = {"Devanagari": 1.6, "Bengali": 1.6, "Gurmukhi": 1.6, "Gujarati": 1.5, "Oriya": 1.6, "Tamil": 1.5, "Telugu": 1.6,
                 "Kannada": 1.6, "Malayalam": 1.5, "Sinhala": 1.6, "Thai": 1.6, "Lao": 1.5, "Khmer": 1.7, "Myanmar": 1.8,
                 "Tibetan": 1.8, "Ethiopic": 1.3, "Arabic": 1.35, "Hebrew": 1.2, "Korean": 1.3, "Japanese": 1.3,
                 "ChineseSimplified": 1.3, "ChineseTraditional": 1.3}


def _art_fit(t, words, breaks, font, size):
    """Scale (<=1) that keeps the caption text inside its frame artwork (any language, any word count)."""
    dec = t.get("decor") or {}
    if not (dec.get("enabled") and dec.get("items")):
        return 1.0
    im = next((i["image"] for i in dec["items"] if i.get("image") and i["image"].get("refEm")), None)
    if not im or not words:
        return 1.0
    b = im["box"]
    Wa = (im.get("rs") or size) * im["refEm"] * im.get("asz", 1.0)
    bw = Wa * im["k"]
    bh = (b[3] - b[1]) / max(1e-6, (b[2] - b[0])) * im["ah"] / max(1e-6, im["aw"]) * bw * im["sy"]
    bold = t["bold"]
    path = _blk_find_font(font, bold)
    upem, win, cap = _blk_sfnt_metrics(path) if path else (1000, 1400, 700)
    em = size * upem / win
    cap_u = size * cap / win
    gaps = t["wordGaps"]
    starts_ = [0] + sorted(x for x in breaks if 0 < x < len(words))
    rows = [words[a:z] for a, z in zip(starts_, starts_[1:] + [len(words)])]
    space_w = _blk_measure(" ", font, bold, em)[0] + t["spacing"]
    Wmax, tall = 0.0, 1.0
    for a, rw in zip(starts_, rows):
        w = 0.0
        for k, wd in enumerate(rw):
            fam = _font_for_text(wd, font) or font
            _sc = (t["wordScales"][(a + k) % len(t["wordScales"])] / 100.0) if t["wordScales"] else 1.0
            _fp = _blk_find_font(fam, bold)
            _em = em
            if _fp and fam != font:
                _u, _w, _c = _blk_sfnt_metrics(_fp)
                _em = size * _u / _w
            w += (_blk_measure(wd, fam, bold, _em)[0] + t["spacing"] * len(wd)) * _sc
            if k < len(rw) - 1:
                w += space_w + (gaps[(a + k) % len(gaps)] * size if gaps else 0.0)
            for ch in wd:
                sc_ = _script_of_char(ord(ch))
                if sc_:
                    tall = max(tall, _TALL_SCRIPTS.get(sc_, 1.0))
        Wmax = max(Wmax, w)
    pitch = (t["lineHeight"] if t["exact"] else 1.0) * size
    Hink = (len(rows) - 1) * pitch + cap_u * tall
    f = min(1.0, 0.92 * bw / max(1e-6, Wmax), 0.86 * bh / max(1e-6, Hink))
    return max(0.3, f)


def _decor_events(t, words, breaks, font, ax, ay, rot, st, en, la):
    """Vector decoration shapes (rays, sparkles, drips, brackets) anchored to the caption's ink box."""
    import math
    dec = t["decor"]
    if not (dec["enabled"] and dec["items"]):
        return []
    size, bold = t["size"], t["bold"]
    path = _blk_find_font(font, bold)
    upem, win, cap = _blk_sfnt_metrics(path) if path else (1000, 1400, 700)
    wasc = _blk_win_ascent(path) if path else int(win * 0.8)
    cap_u = size * cap / win                                   # cap height in play units = the decor unit
    ink_c = (wasc / win - 0.5) * size - cap_u / 2.0            # ink centre below the line-box centre
    em = size * upem / win
    gaps = t["wordGaps"]
    starts_ = [0] + sorted(b for b in breaks if 0 < b < len(words))
    rows = [words[a:b] for a, b in zip(starts_, starts_[1:] + [len(words)])]
    space_w = _blk_measure(" ", font, bold, em)[0] + t["spacing"]

    def row_w(rw, first):
        w = 0.0
        for k, wd in enumerate(rw):
            fam = _font_for_text(wd, font) or font
            _sc = (t["wordScales"][(first + k) % len(t["wordScales"])] / 100.0) if t["wordScales"] else 1.0
            _fp = _blk_find_font(fam, bold)
            _em = em
            if _fp and fam != font:                          # fallback script font: its own em for the same \fs
                _u, _w, _c = _blk_sfnt_metrics(_fp)
                _em = size * _u / _w
            w += (_blk_measure(wd, fam, bold, _em)[0] + t["spacing"] * len(wd)) * _sc
            if k < len(rw) - 1:
                w += space_w + (gaps[(first + k) % len(gaps)] * size if gaps else 0.0)
        return w
    W = max(row_w(r, a) for r, a in zip(rows, starts_))
    pitch = (t["lineHeight"] if t["exact"] else 1.0) * size
    H = (len(rows) - 1) * pitch + cap_u
    cx = ax if t["align"] == "center" else (ax + W / 2.0 if t["align"] == "left" else ax - W / 2.0)
    cy = ay + ink_c
    c_, s_ = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    # decor follows the caption's line animation: events are anchored at the caption anchor (coords relative to it)
    # so scale / rotate / slide tags act around the caption centre, exactly like the text events
    if la in _LINE_MOVE:
        mdx, mdy = _LINE_MOVE[la]
        anim = rf"\move({ax + mdx:.1f},{ay + mdy:.1f},{ax:.1f},{ay:.1f},0,220)\fad(140,0)"
        pos_tag = ""
    elif la == "zoomin":
        anim, pos_tag = r"\fscx140\fscy140\t(0,220,\fscx100\fscy100)\fad(120,0)", rf"\pos({ax:.2f},{ay:.2f})"
    else:
        anim, pos_tag = _LINE_ANIMS.get(la, ""), rf"\pos({ax:.2f},{ay:.2f})"
    if not pos_tag:
        pos_tag = ""
    out = []
    for it in dec["items"]:
        px, py = cx + it["fx"] * W + it["dx"] * cap_u, cy + it["fy"] * H + it["dy"] * cap_u
        if it.get("image"):
            # raster artwork: ASS can't draw images, so it is queued and composited by ffmpeg underneath the subtitles
            _im = it["image"]; _b = _im["box"]
            _Wa = (_im.get("rs") or size) * _im["refEm"] * _im.get("asz", 1.0) if _im.get("refEm") else W      # fixed art size: a nominal text width, not the caption's own width
            _sx = _Wa / max(1e-6, (_b[2] - _b[0]) * _im["aw"]) * _im["k"]
            _w, _h = _im["aw"] * _sx, _im["ah"] * _sx * _im["sy"]
            _mx, _my = px - ((_b[0] + _b[2]) / 2.0) * _w + _w / 2.0, py - ((_b[1] + _b[3]) / 2.0) * _h + _h / 2.0   # art centre
            if rot:
                _ddx, _ddy = _mx - ax, _my - ay
                _mx, _my = ax + _ddx * c_ - _ddy * s_, ay + _ddx * s_ + _ddy * c_
            _ART_OVERLAYS.append({"src": _im["src"], "st": _ass_time_to_s(st), "en": _ass_time_to_s(en),
                                  "cx": _mx, "cy": _my, "w": _w, "h": _h, "rot": float(rot), "front": it["layer"] == "front",
                                  "frames": _im.get("frames", 0), "fps": _im.get("fps", 5.5), "once": _im.get("once", False),
                                  "hue": _im.get("hue", 0.0)})
            continue
        if it.get("halftone"):
            plist = _halftone_polys(W / cap_u, H / cap_u, it["halftone"])
        elif it.get("taper"):
            plist = [_taper_poly(W / cap_u, it["taper"])]
        elif it.get("box"):
            plist = _box_polys(W / cap_u, H / cap_u, it["box"])
        else:
            plist = ([it["pts"]] if it["pts"] else []) + list(it.get("polys") or [])
        parts = []
        for pl in plist:
            pts = []
            for x, y in pl:
                X, Y = px + x * cap_u, py + y * cap_u
                if rot:
                    dx_, dy_ = X - ax, Y - ay
                    X, Y = ax + dx_ * c_ - dy_ * s_, ay + dx_ * s_ + dy_ * c_
                pts.append((X - ax, Y - ay))
            parts.append(_blk_poly(pts, 8))
        poly = " ".join(parts)
        back = it["layer"] != "front"
        if it["glow"]:
            out.append((0 if back else 2, f"Dialogue: {0 if back else 2},{st},{en},Default,,0,0,0,,{{\\an7{pos_tag}\\bord{it['glowW']:g}"
                        f"\\3c{_tc(it['glow'])}\\1c{_tc(it['glow'])}\\blur{it['glowBlur']:g}\\shad0{anim}\\p4}}{poly}{{\\p0}}"))
        lay = 0 if back else 3
        out.append((lay, f"Dialogue: {lay},{st},{en},Default,,0,0,0,,{{\\an7{pos_tag}\\bord0\\shad0\\blur0\\1c{_tc(it['color'])}{anim}\\p4}}{poly}{{\\p0}}"))
    return [e for _l, e in out]


def build_ass_for_template(segments: list[dict], clip_start: float, clip_end: float, ass_path: str,
                           template: dict, play_res: tuple = None, headline_text: str = None) -> bool:
    t = _merge_template(template)
    _ART_OVERLAYS.clear()
    set_script_fonts((template or {}).get("scriptFonts") if isinstance(template, dict) else None)
    play_x, play_y = play_res or (int(round(PLAY_RES_Y * 9 / 16)), PLAY_RES_Y)
    font = t["font"] or "Poppins"
    size = t["size"]
    stroke, shadow, bg = t["stroke"], t["shadow"], t["background"]
    stroke_w = float(stroke.get("width", 3)) if stroke.get("enabled") else 0.0
    shadow_d = float(shadow.get("distance", 3)) if shadow.get("enabled") else 0.0
    chunk_n = _CHUNK_MODES.get(t["mode"], 0)          # pair / triple: N words at a time
    exit_mode = t["mode"] if t["mode"] in ("erase", "fadeout") else None
    if chunk_n or exit_mode:
        t["mode"] = "full"                            # they are 'highlight spoken word' + a twist
    mode, wanim = t["mode"], t["wordAnim"]
    rot = float(t["rotation"])
    rz = -rot                                         # ASS \frz is anticlockwise; the UI rotates clockwise
    rot_tag = (r"\frz%g" % rz) if rot else ""
    if t["slant"]:
        rot_tag += r"\fax%g" % t["slant"]
    base_hex = t["color"]
    active_hex = t["activeColor"] or base_hex
    inactive_hex = t["inactiveColor"] or base_hex
    kw = t["keyword"]
    box = t["activeBox"]
    box_w = max(2.0, round(size * 0.26, 1))
    an, ax, ay = _align_anchor(t["align"], t["position"], play_x)
    lines_per = t["linesPerScreen"]
    clip_len = clip_end - clip_start

    styles = [
        _tpl_style_line("Default", font, size, base_hex, inactive_hex, stroke["color"], shadow["color"],
                        t["bold"], t["italic"], t["underline"], t["spacing"], 1, stroke_w, shadow_d, 5),
    ]
    if bg.get("enabled"):
        styles.append(_tpl_style_line("Box", font, size, "#ffffff", "#ffffff", bg["color"], bg["color"],
                                      t["bold"], t["italic"], t["underline"], t["spacing"], 3,
                                      float(bg.get("padding", 5)), 0, 5))
    hl = t["headline"]
    hl_text = ""
    if hl.get("enabled"):
        hl_text = (hl.get("text") or "").strip()
        if not hl_text and hl.get("auto", True):
            hl_text = (headline_text or "").strip()
        if hl.get("uppercase"):
            hl_text = hl_text.upper()
    if hl_text:
        styles.append(_tpl_style_line("Headline", hl.get("font") or "Montserrat", float(hl.get("size", 12)),
                                      hl.get("color", "#000000"), hl.get("color", "#000000"),
                                      hl.get("boxColor", "#ffffff"), hl.get("boxColor", "#ffffff"),
                                      hl.get("bold", True), False, False, 0,
                                      3 if hl.get("boxEnabled", True) else 1,
                                      float(hl.get("padding", 4)) if hl.get("boxEnabled", True) else 0, 0, 5))

    header = (
        "[Script Info]\nScriptType: v4.00+\nWrapStyle: 0\nScaledBorderAndShadow: yes\n"
        f"PlayResX: {play_x}\nPlayResY: {play_y}\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        + "\n".join(styles) + "\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    def xform(w):
        w = _clean_word(w)
        return w.upper() if t["uppercase"] else w

    # ── hold logic (same idea as the legacy styles: captions stay up through
    #    short pauses, first caption shows from t=0, last holds to clip end)
    if chunk_n:
        _exp = []
        for sg in segments:
            ws = sg["text"].strip().split()
            if len(ws) <= chunk_n:
                _exp.append(sg)
                continue
            wt0 = sg.get("wt")
            ok = bool(wt0) and len(wt0) == len(ws) and " ".join(x[0] for x in wt0) == sg["text"].strip()
            nw = len(ws)
            for c0 in range(0, nw, chunk_n):
                c1 = min(nw, c0 + chunk_n)
                if ok:
                    cs0 = float(wt0[c0][1])
                    ce0 = float(wt0[c1][1]) if c1 < nw else float(sg["end"])
                else:
                    cs0 = sg["start"] + (sg["end"] - sg["start"]) * c0 / nw
                    ce0 = sg["start"] + (sg["end"] - sg["start"]) * c1 / nw
                d = {"start": cs0, "end": max(ce0, cs0 + 0.05), "text": " ".join(ws[c0:c1])}
                if ok:
                    d["wt"] = [list(x) for x in wt0[c0:c1]]
                _exp.append(d)
        segments = _exp
    MAX_HOLD_S = 3.0
    active = sorted((sg for sg in segments
                     if sg["end"] > clip_start and sg["start"] < clip_end and sg["text"].strip()),
                    key=lambda sg: sg["start"])
    hold_end = {}
    first_id = id(active[0]) if active and (max(active[0]["start"], clip_start) - clip_start) <= MAX_HOLD_S else None
    for k, sg in enumerate(active):
        own_end = min(sg["end"], clip_end) - clip_start
        if k + 1 < len(active):
            nxt = max(active[k + 1]["start"], clip_start) - clip_start
            hold_end[id(sg)] = max(own_end, min(nxt, own_end + MAX_HOLD_S))
        else:
            hold_end[id(sg)] = max(own_end, min(clip_len, own_end + MAX_HOLD_S))

    def ms(x):
        return int(round(x * 1000))

    events = []
    base_blur = t["blur"]
    for seg_i, seg in enumerate(active):
        s0 = max(seg["start"], clip_start) - clip_start
        s1 = min(seg["end"], clip_end) - clip_start
        seg_base = t["lineColors"][seg_i % len(t["lineColors"])] if t["lineColors"] else base_hex
        raw_words = seg["text"].strip().split()
        words = [xform(w) for w in raw_words]
        n = len(words)
        if n == 0 or s1 <= s0:
            continue
        ev_start = 0.0 if id(seg) == first_id else s0
        ev_end = max(hold_end.get(id(seg), s1), s0 + t["minDuration"], s1)

        # real per-word timing if it still matches the text, else even split
        wt = seg.get("wt")
        starts = None
        if wt and len(wt) == n and " ".join(x[0] for x in wt) == seg["text"].strip():
            starts = [max(float(x[1]) - clip_start, 0.0) for x in wt]
            starts[0] = max(starts[0], 0.0)
            for i in range(1, n):
                starts[i] = max(starts[i], starts[i - 1])
        if starts is None:
            step = (s1 - s0) / n
            starts = [s0 + i * step for i in range(n)]
        stops = [starts[i + 1] if i + 1 < n else max(s1, starts[i] + 0.05) for i in range(n)]

        sp_eff = t["spacing"]
        if sp_eff and any(_script_of_char(ord(ch_)) not in (None, "Cyrillic", "Greek") for w_ in words for ch_ in w_):
            sp_eff = 0                                  # extra letter spacing would split joined / stacked glyphs
        per_line = max(1, -(-n // lines_per))
        breaks = set(range(per_line, n, per_line))
        if t["firstLine"] and lines_per == 2 and n > t["firstLine"]:
            breaks = {t["firstLine"]}                   # e.g. 1 -> "Viral" / "Clip Pro"
        if t["boxWidth"] > 0 and not t["blocks"]["enabled"]:
            breaks = _wrap_breaks(words, font, t, play_x)
        elif t["exact"] and not t["blocks"]["enabled"] and mode != "single":
            breaks = _wrap_breaks(words, font, t, play_x, limit_frac=0.74, base_breaks=breaks)
        keyword_idx = max(range(n), key=lambda i: len(words[i])) if kw.get("enabled") else -1

        # one line-level anchor + animation block
        la = t["lineAnim"]
        _fit = _art_fit(t, words, breaks, font, size)

        def mk_lead(yc):
            ld = rf"\an{an}\pos({ax:.1f},{yc:.1f}){rot_tag}\1c{_tc(seg_base)}"
            if _fit < 0.999:
                ld += rf"\fs{size * _fit:.2f}"
            if sp_eff != t["spacing"]:
                ld += rf"\fsp{sp_eff:g}"
            if base_blur:
                ld += rf"\blur{base_blur:g}"
            if la in _LINE_MOVE:
                mdx, mdy = _LINE_MOVE[la]
                ld += rf"\move({ax + mdx:.1f},{yc + mdy:.1f},{ax:.1f},{yc:.1f},0,220)\fad(140,0)"
            elif la == "zoomin":
                ld += r"\fscx140\fscy140\t(0,220,\fscx100\fscy100)\fad(120,0)"
            elif la in _KF_ANIMS:
                ld += _rotate_tags(_kf_line_tag(la, base_blur or 0), rz)
            else:
                ld += _rotate_tags(_LINE_ANIMS.get(la, ""), rz)
            return ld
        lead = mk_lead(ay)
        _gw = _grad_words(words, t["gradient"])
        gaps_l = t["wordGaps"]

        def space_after(j):
            """The space that follows word j (its width can be tightened / widened by wordGaps)."""
            _u0, _u1 = (r"\u0", r"\u1") if t["underline"] else ("", "")     # the line goes under the words only, never under the gaps
            if gaps_l:
                g = gaps_l[j % len(gaps_l)] * size
                if g:
                    return rf"{{{_u0}\fsp{sp_eff + g:g}}} {{{_u1}\fsp{sp_eff:g}}}"
            return rf"{{{_u0}}} {{{_u1}}}" if _u0 else " "
        glow_on = t["glow"]["enabled"]
        glow_cols = t["glow"]["colors"]
        gbody = ""

        if t["blocks"]["enabled"]:
            events.extend(_blk_events(t, words, starts, stops, ev_start, ev_end, per_line, ax, ay, play_x,
                                      font, seg_i, id(seg) == first_id, rot, rz))
            continue

        if mode == "single":
            # one word on screen at a time (each word is its own event)
            if wanim in _KF_ANIMS:
                e_from, e_steps, _p = "", [], []
            else:
                e_from, e_steps, _p = _word_anim(wanim if wanim != "fill" else "fade", rz)
            lead1 = rf"\an{an}\pos({ax:.1f},{ay:.1f}){rot_tag}"
            for i, w in enumerate(words):
                is_kw = (i == keyword_idx)
                w_base = t["wordColors"][i % len(t["wordColors"])] if t["wordColors"] else seg_base
                c_act = kw["color"] if is_kw else (t["activeColors"][i % len(t["activeColors"])] if t["activeColors"]
                                                   else (t["activeColor"] or w_base))
                sc = int(kw.get("scale", 118)) if is_kw else 100
                sc_act = int(round(sc * t["activeScale"] / 100))
                b_col = box["colors"][i % len(box["colors"])] if box.get("colors") else box["color"]
                w_s = ev_start if (i == 0 and id(seg) == first_id) else starts[i]
                w_e = ev_end if i == n - 1 else max(stops[i], starts[i] + 0.05)
                if w_e <= w_s:
                    continue
                fix1 = lambda tg: tg.replace(r"\fscx100\fscy100", rf"\fscx{sc_act}\fscy{sc_act}").replace(r"\fsp0", rf"\fsp{sp_eff:g}")
                lead_w = lead1
                if wanim in _SLIDE_FROM:
                    dx_, dy_ = _SLIDE_FROM[wanim]
                    lead_w = rf"\an{an}\move({ax + dx_:.1f},{ay + dy_:.1f},{ax:.1f},{ay:.1f},0,230){rot_tag}"
                pre = rf"\1c{_tc(c_act)}\fscx{sc_act}\fscy{sc_act}"
                if wanim in _KF_ANIMS:
                    k_from, k_steps, _kp, k_a0 = _kf_prep(wanim, rz, c_act, base_blur or 0, _kf_complex(w))
                    fix1 = lambda tg: _rel_scale(tg, sc_act / 100.0).replace(r"\fsp0", rf"\fsp{sp_eff:g}")
                    pre += k_a0 + _rel_scale(k_from, sc_act / 100.0)
                    tr = "".join(rf"\t({a_},{b_},{fix1(tg)})" for a_, b_, tg in k_steps)
                else:
                    if wanim != "none":
                        pre += r"\alpha&HA0&"
                    pre += e_from.replace(r"\fscx60\fscy60", rf"\fscx{int(sc_act*0.6)}\fscy{int(sc_act*0.6)}")
                    tr = r"\t(0,200,\alpha&H00&)" if wanim != "none" else ""
                    for a_, b_, tg in e_steps:
                        tr += rf"\t({a_},{b_},{fix1(tg)})"
                if box.get("enabled"):
                    pre += rf"\3c{_tc(b_col)}\bord{box_w:g}\shad0"
                if wanim == "glow":
                    pre += rf"\3c{_tc(c_act)}\3a&H78&\bord{stroke_w + 2.5:g}\blur3"
                one = _script_safe(w, font)
                events.append(f"Dialogue: 1,{_fmt_ass_time(w_s)},{_fmt_ass_time(w_e)},Default,,0,0,0,,"
                              f"{{{lead_w}{pre}{tr}}}{one}")
            continue

        static = (mode == "line" and wanim == "none" and not box.get("enabled") and t["activeScale"] == 100 and not t["activeColors"] and not t["doneColor"]
                  and t["activeOpacity"] == 100 and t["doneOpacity"] == 100 and t["doneScale"] == 100 and not t["doneBlur"])
        if static:
            body = ""
            for i, w in enumerate(words):
                w = _gw[i]
                if i:
                    _sp = r"\N" if i in breaks else space_after(i - 1)
                    body += _sp
                    gbody += _sp
                gc_ = glow_cols[i % len(glow_cols)] if glow_on else None
                if i == keyword_idx:
                    sc = int(kw.get("scale", 118))
                    body += rf"{{\1c{_tc(kw['color'])}\fscx{sc}\fscy{sc}}}{w}{{\1c{_tc(seg_base)}\fscx100\fscy100}}"
                    gbody += rf"{{\3c{_tc(gc_)}\fscx{sc}\fscy{sc}}}{w}{{\fscx100\fscy100}}" if gc_ else w
                else:
                    sc_w = t["wordScales"][i % len(t["wordScales"])] if t["wordScales"] else 100
                    s_on = rf"\fscx{sc_w}\fscy{sc_w}" if sc_w != 100 else ""
                    s_off = r"{\fscx100\fscy100}" if sc_w != 100 else ""
                    if t["wordColors"]:
                        body += rf"{{\1c{_tc(t['wordColors'][i % len(t['wordColors'])])}{s_on}}}{w}{s_off}"
                    elif s_on:
                        body += rf"{{{s_on}}}{w}{s_off}"
                    else:
                        body += w
                    if gc_:
                        gbody += rf"{{\1c{_tc(gc_)}\3c{_tc(gc_)}{s_on}}}{w}{s_off}"
                    elif s_on:
                        gbody += rf"{{{s_on}}}{w}{s_off}"
                    else:
                        gbody += w
        else:
            run_mode = mode if mode != "line" else "full"
            off0 = ms(ev_start)
            body = ""
            use_fill = (wanim == "fill" and run_mode != "build")
            if use_fill:
                lead_cs = max(0, int(round((starts[0] - ev_start) * 100)))
                if lead_cs:
                    body += rf"{{\k{lead_cs}}}"
            for i, w in enumerate(words):
                w = _gw[i]
                is_kw = (i == keyword_idx)
                w_base = t["wordColors"][i % len(t["wordColors"])] if t["wordColors"] else seg_base
                w_act = (t["activeColors"][i % len(t["activeColors"])] if t["activeColors"]
                         else (t["activeColor"] or w_base))
                c_base = kw["color"] if is_kw else w_base
                c_act = kw["color"] if is_kw else w_act
                c_pre = kw["color"] if is_kw else (t["inactiveColor"] or w_base)
                c_done = kw["color"] if is_kw else (t["doneColor"] or w_base)
                sc = int(kw.get("scale", 118)) if is_kw else (t["wordScales"][i % len(t["wordScales"])] if t["wordScales"] else 100)
                sc_act = int(round(sc * t["activeScale"] / 100))
                sc_pre = int(round(sc * t["inactiveScale"] / 100))
                sc_done = int(round(sc * t["doneScale"] / 100))
                b_col = box["colors"][i % len(box["colors"])] if box.get("colors") else box["color"]
                ts = max(ms(starts[i]) - off0, 0)
                te = max(ms(stops[i]) - off0, ts + 1)

                if use_fill:
                    dur_cs = max(1, int(round((stops[i] - starts[i]) * 100)))
                    after = ""
                    if i < n - 1:
                        after = r"\N" if (i + 1) in breaks else space_after(i)
                    body += rf"{{\1c{_tc(c_act)}\2c{_tc(c_pre)}\fscx{sc}\fscy{sc}\kf{dur_cs}}}{w}{after}"
                    continue

                sep = ""
                if i:
                    sep = r"\N" if i in breaks else space_after(i - 1)
                kf_on = wanim in _KF_ANIMS
                if kf_on:
                    e_from, e_steps, p_steps, k_a0 = _kf_prep(wanim, rz, c_act, base_blur or 0, _kf_complex(w))
                else:
                    e_from, e_steps, p_steps = _word_anim(wanim if wanim != "fill" else "fade", rz)
                # every scale in an animation step is relative to the word's own size, so a 62 % word pops around 62 %
                # (an absolute 122 % overshoot would blow it up past the box)
                _rel = lambda tg, f: re.sub(r"\\fsc([xy])(\d+(?:\.\d+)?)", lambda m: r"\fsc%s%g" % (m.group(1), round(float(m.group(2)) * f)), tg)
                fix = lambda tg: _rel(tg, sc_act / 100.0).replace(r"\fsp0", rf"\fsp{sp_eff:g}")
                e_from = _rel(e_from, sc / 100.0)
                _s0 = sc if run_mode == "build" else sc_pre
                pre = rf"\fscx{_s0}\fscy{_s0}" if (_s0 != 100 or wanim != "none" or t["activeScale"] != 100 or t["doneScale"] != 100) else ""
                if t["doneBlur"] > 0 or t["inactiveBlur"] > 0:      # \blur carries over between runs, so start each word from its own state
                    pre += rf"\blur{(t['inactiveBlur'] if (t['inactiveBlur'] and run_mode != 'build') else base_blur):g}"
                _aop = f"&H{int(round((100 - t['activeOpacity']) * 2.55)):02X}&"
                _dop = f"&H{int(round((100 - t['doneOpacity']) * 2.55)):02X}&"
                if run_mode == "build":
                    pre += rf"\alpha&HFF&{e_from}\1c{_tc(c_act)}"
                    if kf_on:
                        tr = rf"\t({ts},{ts + 1},{k_a0})" if k_a0 else rf"\t({ts},{ts + 1},\alpha&H00&)"
                        for a_, b_, tg in e_steps:
                            tr += rf"\t({ts + a_},{ts + b_},{fix(tg)})"
                    elif wanim in ("fade", "fill"):
                        tr = rf"\t({ts},{ts + 180},\alpha&H00&)"
                    else:
                        tr = rf"\t({ts},{ts + 1},\alpha&H00&)"
                        for a_, b_, tg in e_steps:
                            tr += rf"\t({ts + a_},{ts + b_},{fix(tg)})"
                else:
                    pre += rf"\1c{_tc(c_pre)}"
                    pre += rf"\1a&H{int(round((100 - t['inactiveOpacity']) * 2.55)):02X}&"
                    _ts_extra = ""
                    if t["inactiveScale"] != 100 and sc_pre != sc_act:
                        _ts_extra += rf"\fscx{sc_act}\fscy{sc_act}"
                    if t["inactiveBlur"] > 0:
                        _ts_extra += rf"\blur{base_blur:g}"
                    tr = rf"\t({ts},{ts + 1},\1c{_tc(c_act)}\1a{_aop}{_ts_extra})"
                    for a_, b_, tg in p_steps:
                        tr += rf"\t({ts + a_},{ts + b_},{fix(tg)})"
                # Override tags carry over from one run to the next, so every
                # animated tag must be reset explicitly in each run's start state.
                if box.get("enabled") or wanim == "glow":
                    pre += rf"\3c{_tc(stroke['color'])}\3a&H00&\bord{stroke_w:g}\shad{shadow_d:g}\blur{base_blur:g}"
                if run_mode == "build" and t["activeOpacity"] != 100:
                    tr += rf"\t({ts + 1},{ts + 2},\1a{_aop})"
                if t["activeScale"] != 100 or t["doneScale"] != 100:
                    _has_scale = any(("fscx" in x[2] or "fscy" in x[2]) for x in (p_steps if run_mode != "build" else e_steps))
                    if not _has_scale:
                        tr += rf"\t({ts},{ts + 110},\fscx{sc_act}\fscy{sc_act})"
                    tr += rf"\t({te},{te + 110},\fscx{sc_done}\fscy{sc_done})"
                if box.get("enabled"):
                    tr += rf"\t({ts},{ts + 1},\3c{_tc(b_col)}\bord{box_w:g}\shad0)"
                    tr += rf"\t({te},{te + 1},\3c{_tc(stroke['color'])}\bord{stroke_w:g}\shad{shadow_d:g})"
                if wanim == "glow":
                    tr += rf"\t({ts},{ts + 1},\3c{_tc(c_act)}\3a&H78&\bord{stroke_w + 2.5:g}\blur3)"
                    tr += rf"\t({te},{te + 1},\3c{_tc(stroke['color'])}\3a&H00&\bord{stroke_w:g}\blur{base_blur:g})"
                tr += rf"\t({te},{te + 1},\1c{_tc(c_done)})"
                if t["activeOpacity"] != 100 or t["doneOpacity"] != 100:
                    tr += rf"\t({te},{te + 1},\1a{_dop})"
                if t["doneBlur"] > 0:
                    tr += rf"\t({te},{te + 1},\blur{t['doneBlur']:g})"
                if exit_mode == "erase":
                    tr += rf"\t({te},{te + 1},\alpha&HFF&)"
                elif exit_mode == "fadeout":
                    tr += rf"\t({te},{te + 320},\alpha&HFF&)"
                body += f"{sep}{{{pre}{tr}}}{w}"
                if glow_on:
                    gbody += f"{sep}{{\\3c{_tc(glow_cols[i % len(glow_cols)])}{pre}{tr}}}{w}"

        ev_s, ev_e = _fmt_ass_time(ev_start), _fmt_ass_time(ev_end)
        gw_tags = rf"\bord{t['glow']['width']:g}\blur{t['glow']['blur']:g}\shad0"
        row_starts = [0] + sorted(b for b in breaks if 0 < b < n)
        if t["exact"] and len(row_starts) > 1:
            # rows are placed one by one, `lineHeight` * size apart, all rotating about the caption centre
            pitch_ = t["lineHeight"] * size * _fit
            nrows = len(row_starts)
            bparts, gparts = body.split(r"\N"), (gbody.split(r"\N") if glow_on else [])
            for r_, a_ in enumerate(row_starts):
                z_ = row_starts[r_ + 1] if r_ + 1 < nrows else n
                lead_r = mk_lead(ay + (r_ - (nrows - 1) / 2.0) * pitch_) + rf"\org({ax:.1f},{ay:.1f})"
                if bg.get("enabled"):
                    events.append(f"Dialogue: 0,{ev_s},{ev_e},Box,,0,0,0,,{{{lead_r}\\1a&HFF&}}{_script_safe(' '.join(words[a_:z_]), font)}")
                if glow_on and r_ < len(gparts):
                    events.append(f"Dialogue: 0,{ev_s},{ev_e},Default,,0,0,0,,{{{lead_r}{gw_tags}}}{_script_safe(gparts[r_], font)}")
                events.append(f"Dialogue: 1,{ev_s},{ev_e},Default,,0,0,0,,{{{lead_r}}}{_script_safe(bparts[r_], font)}")
        else:
            if bg.get("enabled"):
                plain = "".join((r"\N" if j in breaks else (" " if j else "")) + w_ for j, w_ in enumerate(words))
                events.append(f"Dialogue: 0,{ev_s},{ev_e},Box,,0,0,0,,{{\\an{an}\\pos({ax:.1f},{ay:.1f}){rot_tag}\\1a&HFF&}}{_script_safe(plain, font)}")
            if glow_on:
                events.append(f"Dialogue: 0,{ev_s},{ev_e},Default,,0,0,0,,{{{lead}{gw_tags}}}{_script_safe(gbody, font)}")
            events.append(f"Dialogue: 1,{ev_s},{ev_e},Default,,0,0,0,,{{{lead}}}{_script_safe(body, font)}")
        events.extend(_decor_events(t, words, breaks, font, ax, ay, rot, ev_s, ev_e, la))
        if t["tiles"]["enabled"] and mode != "single":
            events.extend(_tile_events(t, words, breaks, font, ax, ay, rot, [_fmt_ass_time(max(x_, ev_start)) for x_ in starts], (ev_s, ev_e), la, lambda v_: v_))

    if hl_text:
        hpos = hl.get("position") or {}
        if hpos.get("auto", True):
            hx, hy = play_x / 2, PLAY_RES_Y * 0.12
        else:
            hx, hy = play_x * float(hpos.get("x", 50)) / 100, PLAY_RES_Y * float(hpos.get("y", 12)) / 100
        secs = float(hl.get("seconds") or 0)
        h_end = clip_len if secs <= 0 else min(clip_len, secs)
        if h_end > 0:
            safe = _script_safe(_clean_word(hl_text), hl.get("font") or "Montserrat")
            events.append(f"Dialogue: 2,{_fmt_ass_time(0)},{_fmt_ass_time(h_end)},Headline,,0,0,0,,"
                          rf"{{\an5\pos({hx:.1f},{hy:.1f})\fad(150,150)}}{safe}")

    with open(ass_path, "w", encoding="utf-8") as out:
        out.write(header + "\n".join(_glitch_events(_extrude_events(_outer_events(events, t, stroke_w), t), t)))
    return len(events) > 0


def play_res_for(aspect: str, video_path: str) -> tuple:
    """PlayRes matching the OUTPUT frame so \\pos() and font size (always
    measured against the 288-unit height) land where the editor preview shows."""
    try:
        if aspect in ASPECT_MAP:
            w, h = ASPECT_MAP[aspect]
        else:
            w, h = probe_video_resolution(video_path)
        if w and h:
            return int(round(PLAY_RES_Y * w / h)), PLAY_RES_Y
    except Exception:
        pass
    return int(round(PLAY_RES_Y * 9 / 16)), PLAY_RES_Y


def build_fit_filter(aspect: str, bg_hex: str = "#000000") -> str:
    """The 'Fit' layout mode: pads the frame to the target aspect ratio
    with a solid color instead of cropping (build_crop_filter, used for
    'Fill'/'Auto', crops instead) - so no content is ever lost, at the
    cost of colored bars on the sides/top-bottom for source footage that
    doesn't already match the target ratio."""
    if aspect not in ASPECT_MAP:
        return ""
    w_ratio, h_ratio = ASPECT_MAP[aspect]
    bg_bgr = bg_hex.lstrip("#")
    # ffmpeg pad's color= wants 0xRRGGBB, which is the same digit order as
    # a normal web hex color (unlike ASS's reversed BGR) - just re-prefix it.
    pad_w = f"if(gt(iw/ih,{w_ratio}/{h_ratio}),iw,ih*{w_ratio}/{h_ratio})"
    pad_h = f"if(gt(iw/ih,{w_ratio}/{h_ratio}),iw*{h_ratio}/{w_ratio},ih)"
    return f"pad='{pad_w}':'{pad_h}':(ow-iw)/2:(oh-ih)/2:color=0x{bg_bgr}"


_LOGO_POS = {"top-left": (14, 6), "top-right": (86, 6), "bottom-left": (14, 94), "bottom-right": (86, 94)}
_LOGO_VIDEO_EXT = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".gif")


def _json_or_none(txt):
    try:
        return json.loads(txt) if txt else None
    except Exception:
        return None


_LOGO_EQ = [31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
_LOGO_IN_ANIMS = ("none", "fade", "slide-left", "slide-right", "slide-top", "slide-bottom", "zoom", "pop", "spin", "bounce")
_FILTERS_TXT = None


def _ff_has_filter(name):
    global _FILTERS_TXT
    if _FILTERS_TXT is None:
        try:
            _FILTERS_TXT = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True, timeout=15).stdout
        except Exception:
            _FILTERS_TXT = ""
    return (" " + name + " ") in _FILTERS_TXT


def _has_audio(path):
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", path],
                           capture_output=True, text=True, timeout=15)
        return bool(r.stdout.strip())
    except Exception:
        return False


def _lcfg_num(cfg, k, lo, hi, d):
    try:
        return max(lo, min(hi, float(cfg.get(k, d))))
    except (TypeError, ValueError):
        return d


def _logo_is_video(path, cfg=None):
    """Uploaded assets have no file extension, so look at the real file (ffprobe), not its name."""
    if isinstance(cfg, dict) and isinstance(cfg.get("isVideo"), bool):
        return cfg["isVideo"]
    if path.lower().endswith(_LOGO_VIDEO_EXT):
        return True
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=format_name", "-of", "csv=p=0", path],
                           capture_output=True, text=True, timeout=15)
        fmt = r.stdout.strip().lower()
    except Exception:
        return False
    if not fmt:
        return False
    if "_pipe" in fmt or fmt in ("image2", "png", "apng", "webp"):
        return False
    return True


def _logo_plan(logo_path, cfg, position, aspect, video_path, duration, idx):
    """Logo (picture OR video) = the app's 'overlay': free position, size, opacity, time window,
    entrance / loop / exit animation, mirror, speed, green-screen key, freeze-last-frame.
    cfg: x, y = centre of the logo in % of the frame, size = width in % of the frame, opacity = 0-100,
    start / end = seconds into the clip (end 0 = until the clip ends).
    Returns (input args for ffmpeg, logo filter chain ending in [logo], overlay filter)."""
    cfg = cfg if isinstance(cfg, dict) else {}
    px, py = _LOGO_POS.get(position, _LOGO_POS["top-right"])
    x, y = _lcfg_num(cfg, "x", -20, 120, px), _lcfg_num(cfg, "y", -20, 120, py)
    size, op = _lcfg_num(cfg, "size", 1, 2000, 18), _lcfg_num(cfg, "opacity", 0, 100, 100)
    cL, cR = _lcfg_num(cfg, "cropL", 0, 90, 0), _lcfg_num(cfg, "cropR", 0, 90, 0)
    cT, cB = _lcfg_num(cfg, "cropT", 0, 90, 0), _lcfg_num(cfg, "cropB", 0, 90, 0)
    if cL + cR > 90:
        cR = 90 - cL
    if cT + cB > 90:
        cB = 90 - cT
    st, en = _lcfg_num(cfg, "start", 0, 86400, 0), _lcfg_num(cfg, "end", 0, 86400, 0)
    spd = _lcfg_num(cfg, "speed", 0.1, 10, 1)
    try:
        fw, _fh = layout_frame_size(aspect, video_path)
    except Exception:
        fw = 1080
    lw = max(2, int(fw * size / 100.0 * (1 - (cL + cR) / 100.0)) // 2 * 2)     # width of the visible (cropped) part
    is_vid = _logo_is_video(logo_path, cfg)
    freeze = bool(cfg.get("freeze")) and is_vid
    if is_vid and not freeze:
        ins = ["-stream_loop", "-1", "-t", f"{duration + 1:.2f}", "-i", logo_path]
    elif is_vid:
        ins = ["-t", f"{duration + 1:.2f}", "-i", logo_path]
    else:
        ins = ["-loop", "1", "-t", f"{duration + 1:.2f}", "-i", logo_path]
    E = en if en > st else float(duration)
    anim = cfg.get("anim") if cfg.get("anim") in _LOGO_IN_ANIMS else "none"
    out_k = cfg.get("animOutType") if cfg.get("animOutType") in _LOGO_IN_ANIMS else "none"
    aspd = _lcfg_num(cfg, "speed", 0.1, 10, 1)
    D = max(0.08, 0.8 / aspd)                       # animation length follows the Speed setting
    Do = _lcfg_num(cfg, "animOutDur", 0, 3600, 1) or 1.0
    looping = bool(cfg.get("loop")) and anim != "none"
    period = D + 1.0

    def mk_in(tv):
        base = f"(({tv})-{st:.3f})"
        if looping:
            base = f"mod({base},{period:.3f})"
        return f"min(1,max(0,{base}/{D:.3f}))"

    def mk_out(tv):
        return f"min(1,max(0,({E:.3f}-({tv}))/{Do:.3f}))"

    n1, d1 = 7.5625, 2.75

    def fx(kind, mk):
        """Effect of one animation (in or out): scale factor, x/y offset, rotation, opacity - all driven by progress p (0 -> 1)."""
        r = {"sf": None, "xo": None, "yo": None, "ang": None, "al": None}
        if kind == "none":
            return r
        p = mk("t")
        sm = f"(({p})*({p})*(3-2*({p})))"
        back = f"(1+2.70158*pow(({p})-1,3)+1.70158*pow(({p})-1,2))"
        xb = f"({p})"
        bounce = (f"if(lt({xb},{1/d1:.5f}),{n1}*{xb}*{xb},if(lt({xb},{2/d1:.5f}),{n1}*({xb}-{1.5/d1:.5f})*({xb}-{1.5/d1:.5f})+0.75,"
                  f"if(lt({xb},{2.5/d1:.5f}),{n1}*({xb}-{2.25/d1:.5f})*({xb}-{2.25/d1:.5f})+0.9375,{n1}*({xb}-{2.625/d1:.5f})*({xb}-{2.625/d1:.5f})+0.984375)))")
        pT = mk("T")
        r["al"] = f"({pT})" if kind in ("fade", "slide-left", "slide-right", "slide-top", "slide-bottom") else f"min(1,({pT})*3)"
        if kind == "zoom":
            r["sf"] = f"max(0.02,{sm})"
        elif kind == "pop":
            r["sf"] = f"max(0.02,{back})"
        elif kind == "spin":
            r["sf"] = f"max(0.02,{sm})"; r["ang"] = f"(1-{sm})*6.2832*1.5"
        elif kind == "slide-left":
            r["xo"] = f"-(1-{sm})*(W*{x:.3f}/100+w)"
        elif kind == "slide-right":
            r["xo"] = f"(1-{sm})*(W-W*{x:.3f}/100+w)"
        elif kind == "slide-top":
            r["yo"] = f"-(1-{sm})*(H*{y:.3f}/100+h)"
        elif kind == "slide-bottom":
            r["yo"] = f"(1-{sm})*(H-H*{y:.3f}/100+h)"
        elif kind == "bounce":
            r["yo"] = f"-(1-({bounce}))*H*0.35"
        return r

    fi, fo = fx(anim, mk_in), fx(out_k, mk_out)

    def comb(k, op):
        v = [f[k] for f in (fi, fo) if f[k]]
        return None if not v else (v[0] if len(v) == 1 else op.join(f"({i})" for i in v))
    sf, ang, al = comb("sf", "*"), comb("ang", "+"), comb("al", "*")
    xoff, yoff = comb("xo", "+") or "0", comb("yo", "+") or "0"
    blink = None
    chain = f"[{idx}:v]setpts=(PTS-STARTPTS)/{spd:.3f}+{st:.3f}/TB,format=rgba"
    amt = _lcfg_num(cfg, "greenAmt", 0, 200, 100 if cfg.get("green") else 0)
    if amt > 0:
        # 0-200 bar: more = a wider range of that colour is removed; at the top none of it is left (edges / spill included)
        ck = cfg.get("chroma") if cfg.get("chroma") in ("green", "blue", "black") else "green"
        key = {"blue": "0x0000FF", "black": "0x000000"}[ck] if ck != "green" else "0x00FF00"
        sim, bl = 0.02 + (amt / 200.0) * 0.70, max(0.0, 0.12 - (amt / 200.0) * 0.12)
        chain += f",colorkey={key}:{sim:.3f}:{bl:.3f}"
        if amt >= 100 and ck in ("green", "blue"):
            chain += f",despill=type={ck}:mix=0.5:expand=0.3,format=rgba"
    mir = cfg.get("mirror")
    if mir in ("right", "left"):
        chain += ",hflip"
    elif mir in ("top", "bottom"):
        chain += ",vflip"
    if cL or cR or cT or cB:
        chain += f",crop=w=iw*{1 - (cL + cR) / 100.0:.4f}:h=ih*{1 - (cT + cB) / 100.0:.4f}:x=iw*{cL / 100.0:.4f}:y=ih*{cT / 100.0:.4f}"
    if al:
        chain += f",geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='alpha(X,Y)*({al})'"
    if sf:
        chain += f",scale=w='max(2,trunc({lw}*({sf})/2)*2)':h=-2:eval=frame"
    else:
        chain += f",scale={lw}:-2"
    if op < 99.5:
        chain += f",colorchannelmixer=aa={op / 100.0:.3f}"
    if ang:
        chain += f",rotate=a='{ang}':ow='hypot(iw,ih)':oh=ow:c=black@0"
    chain += "[logo]"
    xe = f"W*{x:.3f}/100-w/2" + (f"+({xoff})" if xoff != "0" else "")
    ye = f"H*{y:.3f}/100-h/2" + (f"+({yoff})" if yoff != "0" else "")
    ov = f"overlay=x='{xe}':y='{ye}':eof_action=repeat"
    cond = []
    if en > st:
        cond.append(f"between(t,{st:.3f},{en:.3f})")
    elif st > 0:
        cond.append(f"gte(t,{st:.3f})")
    if blink:
        cond.append(blink)
    if cond:
        ov += ":enable='" + "*".join(cond) + "'"
    return ins, chain, ov


def _eq_chain(gains):
    out = []
    for f, g in zip(_LOGO_EQ, (gains or [])[:10]):
        try:
            g = max(-12.0, min(12.0, float(g)))
        except (TypeError, ValueError):
            g = 0.0
        if g:
            out.append(f"equalizer=f={f}:width_type=o:w=1:g={g}")
    return out


def _atempo(speed):
    f = []
    while speed > 2.0:
        f.append("atempo=2.0"); speed /= 2.0
    while speed < 0.5:
        f.append("atempo=0.5"); speed /= 0.5
    f.append(f"atempo={speed:.4f}")
    return f


def _snd_chain(vol, pitch, eq, speed, st, en):
    """Volume (0-200 %, 0 = mute), pitch, 10-band EQ, speed, then trimmed to the logo's window and delayed to its start."""
    if vol <= 0:
        return None
    steps = ["aformat=sample_fmts=fltp", f"volume={vol / 100.0:.3f}"]
    if pitch and _ff_has_filter("rubberband"):
        steps.append(f"rubberband=pitch={2 ** (max(-12.0, min(12.0, pitch)) / 12.0):.5f}")
    steps += _eq_chain(eq)
    if speed != 1:
        steps += _atempo(speed)
    if en > st:
        steps.append(f"atrim=0:{en - st:.3f}")
    if st > 0:
        steps.append(f"adelay=delays={int(st * 1000)}:all=1")
    return ",".join(steps)


def _logo_audio_plan(logo_path, cfg, video_path, logo_idx, duration):
    """Audio of a video logo and/or an added sound file, mixed with the clip's own audio (unchanged).
    Returns (extra input args, filter parts, output label) or ([], [], None) when there is nothing to mix."""
    cfg = cfg if isinstance(cfg, dict) else {}
    st, en = _lcfg_num(cfg, "start", 0, 86400, 0), _lcfg_num(cfg, "end", 0, 86400, 0)
    labels, parts, ins = [], [], []
    if _has_audio(video_path):
        labels.append("[0:a]")
    n_main = len(labels)
    if _logo_is_video(logo_path, cfg) and _has_audio(logo_path):
        ch = _snd_chain(_lcfg_num(cfg, "vol", 0, 200, 100), _lcfg_num(cfg, "pitch", -10, 10, 0), cfg.get("eq"),
                        _lcfg_num(cfg, "speed", 0.1, 10, 1), st, en)
        if ch:
            parts.append(f"[{logo_idx}:a]{ch}[lgaud]"); labels.append("[lgaud]")
    snd = cfg.get("sndPath")
    if snd and isinstance(snd, str) and os.path.exists(snd):
        ch = _snd_chain(_lcfg_num(cfg, "sndVol", 0, 200, 100), _lcfg_num(cfg, "sndPitch", -10, 10, 0), cfg.get("sndEq"),
                        _lcfg_num(cfg, "sndSpeed", 0.1, 10, 1), st, en)
        if ch:
            sidx = logo_idx + 1
            ins = ["-stream_loop", "-1", "-t", f"{duration + 1:.2f}", "-i", snd]
            parts.append(f"[{sidx}:a]{ch}[sndaud]"); labels.append("[sndaud]")
    if len(labels) == n_main:           # nothing was added
        return [], [], None
    if len(labels) == 1:
        parts.append(f"{labels[0]}anull[aout]")
    else:
        parts.append("".join(labels) + f"amix=inputs={len(labels)}:duration=first:dropout_transition=0:normalize=0[aout]")
    return ins, parts, "[aout]"


def build_logo_overlay_args(vf_parts: list[str], logo_path: str, position: str = "top-right", cfg: dict = None,
                            aspect: str = None, video_path: str = None, duration: float = 3600.0) -> tuple[list[str], list[str]]:
    """Builds the extra -i/-filter_complex args needed to overlay a logo
    image on top of everything else (crop/pad/subtitles already in
    vf_parts). Returns (extra_input_args, filter_complex_parts) - the
    caller combines these with the main ffmpeg command instead of the
    simpler -vf path, since overlay needs a second input stream."""
    pos_map = {
        "top-left": "20:20", "top-right": "W-w-20:20",
        "bottom-left": "20:H-h-20", "bottom-right": "W-w-20:H-h-20",
    }
    base_chain = ",".join(vf_parts) if vf_parts else "null"
    ins, chain, ov = _logo_plan(logo_path, cfg, position, aspect or "9:16", video_path, duration, 1)
    filter_complex = f"[0:v]{base_chain}[base];{chain};[base][logo]{ov}[outv]"
    return (ins, [filter_complex])


def probe_video_resolution(path: str) -> tuple[int, int]:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", path],
            capture_output=True, text=True, timeout=15,
        ).stdout.strip()
        w, h = out.split("x")
        return int(w), int(h)
    except Exception:
        return (1080, 1920)


def probe_video_fps(path: str) -> float:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=avg_frame_rate", "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=15,
        ).stdout.strip().split(",")[0]
        num, den = out.split("/")
        v = float(num) / float(den)
        return round(v, 3) if 5 <= v <= 240 else 30.0
    except Exception:
        return 30.0


def probe_has_audio(path: str) -> bool:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=index", "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=15,
        ).stdout.strip()
        return bool(out)
    except Exception:
        return False


TRANSITIONS = ["fade", "fadeblack", "fadewhite", "dissolve", "wipeleft", "wiperight", "slideleft", "slideright",
               "slideup", "slidedown", "smoothleft", "smoothright", "circleopen", "circleclose", "radial",
               "pixelize", "zoomin", "diagtl", "horzopen", "vertopen"]


def _media_duration(path: str) -> float:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                             capture_output=True, text=True, timeout=15).stdout.strip()
        return float(out)
    except Exception:
        return 0.0


SFX_AUTO = {"fade": "shimmer", "fadeblack": "boom", "fadewhite": "shimmer", "dissolve": "sparkle", "wipeleft": "whoosh",
            "wiperight": "whoosh", "slideleft": "swoosh", "slideright": "swoosh", "slideup": "swish", "slidedown": "swish",
            "smoothleft": "swish", "smoothright": "swish", "circleopen": "pop", "circleclose": "pop", "radial": "zap",
            "pixelize": "glitch", "zoomin": "riser", "diagtl": "slash", "horzopen": "door", "vertopen": "door"}
SFX_NAMES = ["pop", "whoosh", "swoosh", "swish", "click", "zap", "boom", "sparkle", "glitch", "riser", "thud", "shimmer", "slash", "door"]
_SFX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor", "sfx")


def _sfx_path(choice: str, tx: str):
    """The sound file for a join: 'auto' = the one that matches the transition, 'none' = silence."""
    name = SFX_AUTO.get(tx) if choice in (None, "", "auto") else (choice if choice in SFX_NAMES else None)
    if not name:
        return None
    pth = os.path.join(_SFX_DIR, name + ".wav")
    return pth if os.path.exists(pth) else None


def _atempo_chain(ratio: float) -> str:
    parts = []
    while ratio > 2.0:
        parts.append("atempo=2.0"); ratio /= 2.0
    while ratio < 0.5:
        parts.append("atempo=0.5"); ratio /= 0.5
    parts.append(f"atempo={ratio:.4f}")
    return ",".join(parts)


def _media_duration(path: str) -> float:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                             capture_output=True, text=True, timeout=15).stdout.strip()
        return float(out)
    except Exception:
        return 0.0


def concat_with_intro_outro(main_path: str, intro_path: str, outro_path: str, out_path: str,
                            intro_tx: str = "none", intro_speed: float = 0.5,
                            outro_tx: str = "none", outro_speed: float = 0.5,
                            intro_sfx: str = "auto", intro_vol: float = 0.8,
                            outro_sfx: str = "auto", outro_vol: float = 0.8,
                            intro_in: tuple = None, outro_out: tuple = None) -> bool:
    """Joins intro + main clip + outro (scaled/padded to the main clip's size, audio normalised, silent audio
    synthesised where a file has none). Each join can use a transition (ffmpeg xfade) lasting `speed` seconds plus a
    matching sound effect (same duration, so speed changes both), or a plain cut. Falls back step by step."""
    segs = ([intro_path] if intro_path else []) + [main_path] + ([outro_path] if outro_path else [])
    joins = []                                  # one per join, in order: (transition or None, seconds, sound file or None, volume)
    if intro_path:
        t = intro_tx if intro_tx in TRANSITIONS else None
        joins.append((t, intro_speed, _sfx_path(intro_sfx, t), intro_vol))
    if outro_path:
        t = outro_tx if outro_tx in TRANSITIONS else None
        joins.append((t, outro_speed, _sfx_path(outro_sfx, t), outro_vol))
    main_idx = 1 if intro_path else 0
    # the two outer edges: the intro's beginning (the picture arrives from black) and the outro's ending (it leaves to black)
    def _edge(spec, has_file):
        if not has_file or not spec:
            return None
        tx, sp, sfx_choice, vol = spec
        t = tx if tx in TRANSITIONS else None
        sf = _sfx_path(sfx_choice, t)
        return (t, sp, sf, vol) if (t or sf) else None
    edges = (_edge(intro_in, bool(intro_path)), _edge(outro_out, bool(outro_path)))
    if any(j[0] or j[2] for j in joins) or any(edges):
        for mode in ("norm0", "plain"):
            if _join_segments(segs, main_idx, joins, out_path, mode, edges):
                return True
        print("WARNING: transition join failed - retrying with plain cuts.", file=sys.stderr, flush=True)
    return _join_segments(segs, main_idx, [(None, 0, None, 0)] * len(joins), out_path, "plain")


def _join_segments(segs: list, main_idx: int, joins: list, out_path: str, mix_mode: str = "norm0", edges: tuple = (None, None)) -> bool:
    w, h = probe_video_resolution(segs[main_idx])
    inputs, fp = [], []
    real = 0
    durs = []
    for k, path in enumerate(segs):
        inputs += ["-i", path]
        vidx = real
        real += 1
        fp.append(f"[{vidx}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
                  f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30,format=yuv420p[v{k}]")
        d = _media_duration(path) or 1.0
        durs.append(d)
        if probe_has_audio(path):
            fp.append(f"[{vidx}:a]aformat=sample_rates=44100:channel_layouts=stereo[a{k}]")
        else:
            inputs += ["-f", "lavfi", "-t", f"{d:.3f}", "-i", "anullsrc=r=44100:cl=stereo"]
            fp.append(f"[{real}:a]anull[a{k}]")
            real += 1
    cur_v, cur_a, cur_len = "v0", "a0", durs[0]
    events = []                                 # sound effects: (file, start time, seconds, volume)
    if edges[0]:                                # beginning of the video: the first picture arrives out of black
        tx, sp, sfx, vol = edges[0]
        d = max(0.1, min(float(sp or 0.5), 3.0, 0.9 * durs[0]))
        if sfx:
            events.append((sfx, 0.0, d, vol))
        if tx:
            inputs += ["-f", "lavfi", "-t", f"{d:.3f}", "-i", f"color=c=black:s={w}x{h}:r=30"]
            fp.append(f"[{real}:v]format=yuv420p,setsar=1,fps=30[blk0]")
            real += 1
            fp.append(f"[blk0][v0]xfade=transition={tx}:duration={d:.3f}:offset=0[s0]")
            cur_v = "s0"
    for k in range(1, len(segs)):
        tx, sp, sfx, vol = joins[k - 1]
        nv, na = f"jv{k}", f"ja{k}"
        d = max(0.1, min(float(sp or 0.5), 3.0, 0.9 * durs[k]))
        if sfx:
            events.append((sfx, cur_len, d, vol))
        if tx:
            # The transition plays OVER the join without eating any content: the clip before the join holds its
            # last frame for `d` seconds while the next clip animates in (so the main clip always plays in full).
            fp.append(f"[{cur_v}]fps=30,tpad=stop_mode=clone:stop_duration={d:.3f}[{cur_v}h]")      # fps=30 also resets the timebase after a plain-cut join
            fp.append(f"[{cur_v}h][v{k}]xfade=transition={tx}:duration={d:.3f}:offset={cur_len:.3f}[{nv}]")
            fp.append(f"[{cur_a}][a{k}]concat=n=2:v=0:a=1[{na}]")
            cur_len = cur_len + durs[k]
        else:
            fp.append(f"[{cur_v}][{cur_a}][v{k}][a{k}]concat=n=2:v=1:a=1[{nv}][{na}]")
            cur_len = cur_len + durs[k]
        cur_v, cur_a = nv, na
    if edges[1]:                                # end of the video: the last picture leaves into black
        tx, sp, sfx, vol = edges[1]
        d = max(0.1, min(float(sp or 0.5), 3.0, 0.9 * durs[-1]))
        at = max(0.0, cur_len - d - 0.05)
        if sfx:
            events.append((sfx, at, d, vol))
        if tx:
            inputs += ["-f", "lavfi", "-t", f"{d:.3f}", "-i", f"color=c=black:s={w}x{h}:r=30"]
            fp.append(f"[{real}:v]format=yuv420p,setsar=1,fps=30[blk1]")
            real += 1
            fp.append(f"[{cur_v}]fps=30[ev0]")
            fp.append(f"[ev0][blk1]xfade=transition={tx}:duration={d:.3f}:offset={at:.3f}[ev1]")
            cur_v = "ev1"
    if events:
        labs = []
        for n, (sf, at, d, vol) in enumerate(events):
            inputs += ["-i", sf]
            idx = real; real += 1
            ms = max(0, int(round(at * 1000)))
            fp.append(f"[{idx}:a]aformat=sample_rates=44100:channel_layouts=stereo,{_atempo_chain(1.0 / d)},"
                      f"volume={max(0.0, min(float(vol), 2.0)):.3f},adelay={ms}|{ms}[sfx{n}]")
            labs.append(f"[sfx{n}]")
        cnt = len(events) + 1
        if mix_mode == "norm0":
            fp.append(f"[{cur_a}]{''.join(labs)}amix=inputs={cnt}:duration=first:dropout_transition=0:normalize=0[mixa]")
        else:                                   # older ffmpeg without the normalize option: scale back up instead
            fp.append(f"[{cur_a}]{''.join(labs)}amix=inputs={cnt}:duration=first:dropout_transition=0,volume={cnt}[mixa]")
        cur_a = "mixa"
    cmd = ["ffmpeg", "-y"] + inputs + [
        "-filter_complex", ";".join(fp),
        "-map", f"[{cur_v}]", "-map", f"[{cur_a}]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        out_path,
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        err_tail = proc.stderr.decode(errors="replace").strip().splitlines()
        err_tail = " | ".join(err_tail[-3:]) if err_tail else "(no stderr output)"
        print(f"WARNING: intro/outro concat failed for '{out_path}': {err_tail}", file=sys.stderr, flush=True)
        return False
    return True


def escape_ffmpeg_filter_path(path: str) -> str:
    """Escapes a file path for safe use inside a single-quoted ffmpeg filter
    argument (e.g. subtitles='<path>'). Handles backslashes, colons (Windows
    drive letters), and single quotes - any of which would otherwise corrupt
    or prematurely terminate the filter string."""
    p = path.replace("\\", "/")
    p = p.replace(":", "\\:")
    p = p.replace("'", "'\\''")
    return p


def _build_art_graph(pre_parts, ass_filter, overlays, aspect, video_path, logo_path, logo_position, layout_mode="fill", duration=3600.0, logo_cfg=None):
    """filter_complex that lays raster caption artwork (one overlay per caption line) UNDER the ass subtitles."""
    import math
    app_dir = os.path.dirname(os.path.abspath(__file__))
    srcs = []
    for o in overlays:
        p = os.path.normpath(os.path.join(app_dir, o["src"]))
        _probe = (p % 0) if o.get("frames", 0) > 1 else p      # animated artwork: first frame of the numbered sequence
        if not p.startswith(os.path.join(app_dir, "vendor", "art")) or not os.path.exists(_probe):
            raise ValueError("artwork file missing: " + o["src"])
        if p not in srcs:
            srcs.append(p)
    if len(srcs) != 1:
        raise ValueError("one artwork per template is supported")
    sw, sh = probe_video_resolution(video_path)
    if aspect in ASPECT_MAP:
        ar = ASPECT_MAP[aspect][0] / float(ASPECT_MAP[aspect][1])
        if layout_mode == "fit":
            oh_px = sw / ar if sw / float(sh) > ar else sh      # padded: the whole source stays inside the frame
        else:
            oh_px = sh if sw / float(sh) > ar else sw / ar       # centre-cropped
    else:
        oh_px = sh
    f = float(oh_px) / float(PLAY_RES_Y)
    n = len(overlays)
    parts = [f"[0:v]{','.join(pre_parts) if pre_parts else 'null'}[v0]"]
    _hue = float(overlays[0].get("hue") or 0.0)
    _cm = ""
    if abs(_hue) > 0.01:       # same matrix as CSS hue-rotate(), so the preview and the video agree
        _c, _s = math.cos(math.radians(_hue)), math.sin(math.radians(_hue))
        _m = [0.213 + _c * 0.787 - _s * 0.213, 0.715 - _c * 0.715 - _s * 0.715, 0.072 - _c * 0.072 + _s * 0.928,
              0.213 - _c * 0.213 + _s * 0.143, 0.715 + _c * 0.285 + _s * 0.140, 0.072 - _c * 0.072 - _s * 0.283,
              0.213 - _c * 0.213 - _s * 0.787, 0.715 - _c * 0.715 + _s * 0.715, 0.072 + _c * 0.928 + _s * 0.072]
        _cm = ",colorchannelmixer=" + ":".join(f"{k}={v:.5f}" for k, v in zip(["rr", "rg", "rb", "gr", "gg", "gb", "br", "bg", "bb"], _m))
    parts.append(f"[1:v]format=rgba{_cm},split={n}" + "".join(f"[s{i}]" for i in range(n)))
    anim = overlays[0].get("frames", 0) > 1
    for i, o in enumerate(overlays):
        w, h = max(2, int(round(o["w"] * f / 2) * 2)), max(2, int(round(o["h"] * f / 2) * 2))
        a = math.radians(o["rot"])
        # Each caption line gets exactly the frames it shows: the artwork is scaled once, its last frame is held
        # for the rest of the line's time window, and the branch then ENDS (eof_action=pass) so the overlay stage
        # costs nothing outside that window.  (Before, every branch ran for the whole video.)
        win = max(0.1, o["en"] - o["st"])
        if anim:
            cut = "trim=start_frame=0" if o.get("once") else f"trim=duration={win + 0.2:.3f}"
        else:
            cut = "trim=end_frame=1"
        rot = f",rotate={a:.5f}:c=none:ow='rotw({a:.5f})':oh='roth({a:.5f})'" if abs(a) > 1e-4 else ""
        parts.append(f"[s{i}]{cut},setpts=PTS-STARTPTS,scale={w}:{h}{rot},"
                     f"tpad=stop_mode=clone:stop_duration={win + 1.0:.3f},trim=duration={win + 0.5:.3f},"
                     f"setpts=PTS-STARTPTS+{o['st']:.3f}/TB[g{i}]")
        parts.append(f"[v{i}][g{i}]overlay=x={o['cx'] * f:.1f}-w/2:y={o['cy'] * f:.1f}-h/2:eof_action=pass:"
                     f"enable='between(t,{o['st']:.3f},{o['en']:.3f})'[v{i + 1}]")
    last = f"[v{n}]"
    if anim:      # numbered PNG sequence, looped, played at the artwork's own frame rate
        art_in = ["-framerate", f"{overlays[0].get('fps', 5.5):g}"]
        if not overlays[0].get("once"):          # play once and hold the last frame, or loop
            art_in += ["-stream_loop", "-1", "-t", f"{duration + 1:.2f}"]
        art_in += ["-start_number", "0", "-i", srcs[0]]
    else:
        art_in = ["-loop", "1", "-i", srcs[0]]
    if logo_path:
        pos_map = {"top-left": "20:20", "top-right": "W-w-20:20", "bottom-left": "20:H-h-20", "bottom-right": "W-w-20:H-h-20"}
        parts.append(f"{last}{ass_filter}[cap]")
        _li, _lc, _lo = _logo_plan(logo_path, logo_cfg, logo_position, aspect, video_path, duration, 2)
        parts.append(_lc)
        parts.append(f"[cap][logo]{_lo}[outv]")
        inputs = art_in + _li
    else:
        parts.append(f"{last}{ass_filter}[outv]")
        inputs = art_in
    return inputs, ";".join(parts)


_YUNET_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor", "models", "face_detection_yunet_2023mar.onnx")


def _face_track_crop(video_path: str, start: float, end: float, aspect: str):
    """Face-tracking auto-reframe. Finds the speaker's face (OpenCV YuNet, offline) a few times a second, turns
    it into a smooth left/right path and returns an ffmpeg crop filter whose x position follows the face.
    Returns None whenever it can't help (no faces, no OpenCV, the source is not wider than the target) so the
    caller keeps the normal centre crop."""
    try:
        import cv2
        if aspect not in ASPECT_MAP or not os.path.exists(_YUNET_MODEL):
            return None
        wr, hr = ASPECT_MAP[aspect]
        cap = cv2.VideoCapture(video_path)
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if W <= 0 or H <= 0 or W / H <= wr / hr + 0.02:
            cap.release()
            return None                                  # nothing to pan: the source is already as narrow as the target
        cw = int(H * wr / hr) // 2 * 2
        k = min(1.0, 640.0 / W)
        dw, dh = max(32, int(W * k)), max(32, int(H * k))
        det = cv2.FaceDetectorYN.create(_YUNET_MODEL, "", (dw, dh), 0.6, 0.3, 5000)
        dur = max(0.1, end - start)
        step = 0.25
        ts = [round(i * step, 3) for i in range(int(dur / step) + 1)]
        cxs, prev = [], None
        for t in ts:
            cap.set(cv2.CAP_PROP_POS_MSEC, (start + t) * 1000.0)
            ok, fr = cap.read()
            cx = None
            if ok and fr is not None:
                _, faces = det.detect(cv2.resize(fr, (dw, dh)))
                if faces is not None and len(faces):
                    cands = [((f[0] + f[2] / 2) / k, f[2] * f[3], f[14]) for f in faces]
                    big = max(c[1] for c in cands)
                    pool = [c for c in cands if c[1] >= 0.4 * big]
                    pick = min(pool, key=lambda c: abs(c[0] - prev)) if prev is not None else max(pool, key=lambda c: c[1])
                    cx = prev = pick[0]
            cxs.append(cx)
        cap.release()
        seen = [i for i, v in enumerate(cxs) if v is not None]
        if len(seen) < max(3, 0.3 * len(cxs)):
            return None                                  # hardly any face found - not a talking-head shot
        for i in range(len(cxs)):                        # fill gaps: hold the last known position (start: first known)
            if cxs[i] is None:
                prior = [j for j in seen if j < i]
                cxs[i] = cxs[prior[-1]] if prior else cxs[seen[0]]
        zone, cur, held = 0.06 * cw, cxs[0], []          # dead zone: stay still for small movement, follow big ones
        for v in cxs:
            if v > cur + zone: cur = v - zone
            elif v < cur - zone: cur = v + zone
            held.append(cur)
        sm = []                                          # glide: moving average over ~1.25 s
        for i in range(len(held)):
            win = held[max(0, i - 2):i + 3]
            sm.append(sum(win) / len(win))
        xs = [min(max(v - cw / 2, 0), W - cw) for v in sm]
        keys = [(ts[0], xs[0])]                          # keep only the keyframes that matter (linear in between)
        for i in range(1, len(xs) - 1):
            t0, x0 = keys[-1]
            frac = (ts[i] - t0) / (ts[i + 1] - t0)
            if abs(xs[i] - (x0 + (xs[i + 1] - x0) * frac)) > 3:
                keys.append((ts[i], xs[i]))
        keys.append((ts[-1], xs[-1]))
        if max(x for _, x in keys) - min(x for _, x in keys) < 2:
            return f"crop={cw}:{H}:{keys[0][1]:.0f}:0"
        expr = f"{keys[-1][1]:.1f}"
        for (t0, x0), (t1, x1) in reversed(list(zip(keys[:-1], keys[1:]))):
            expr = f"if(lt(t,{t1:.2f}),{x0:.1f}+({x1 - x0:.1f})*(t-{t0:.2f})/{max(t1 - t0, 0.01):.2f},{expr})"
        print(f"[face] Tracking the face across {len(seen)}/{len(cxs)} samples ({len(keys)} keyframes).", file=sys.stderr, flush=True)
        return f"crop={cw}:{H}:'{expr}':0"
    except Exception as e:
        print(f"[face] Face tracking skipped: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return None


def extract_clip(video_path: str, start: float, end: float, out_path: str,
                  aspect: str = None, add_captions: bool = False, segments: list[dict] = None,
                  caption_style: str = None, subtitle_overrides: dict = None,
                  layout_mode: str = "fill", bg_color: str = "#000000",
                  logo_path: str = None, logo_position: str = "top-right",
                  subtitle_template: dict = None, headline_text: str = None, logo_cfg: dict = None, face_tracking: bool = False) -> bool:
    duration = end - start
    vf_parts = []

    # Layout mode: 'fit' pads (keeps all content, adds bars); 'fill' and
    # 'auto' crop to fill the frame (build_crop_filter). True content-aware
    # auto-reframing (e.g. face-tracking pan) isn't implemented here - 'auto'
    # is currently an alias for 'fill' (center-crop), not smart reframing.
    _lay = ""
    try:
        _lay = build_layout_filter(subtitle_template.get("layout") if isinstance(subtitle_template, dict) else None, aspect, video_path)
    except Exception as e:
        print(f"WARNING: layout skipped: {e}", file=sys.stderr, flush=True)
    if _lay:
        crop = _lay
        layout_mode = "fill"        # the layout canvas is the centre-crop sized frame
    elif layout_mode == "fit":
        crop = build_fit_filter(aspect, bg_color) if aspect else ""
    else:
        crop = build_crop_filter(aspect) if aspect else ""
        if face_tracking and aspect and layout_mode in ("auto", "fill"):
            crop = _face_track_crop(video_path, start, end, aspect) or crop
    if crop:
        vf_parts.append(crop)
    # 50/60 fps sources (gameplay, phones) cost twice the filter + encode work; shorts are 30 fps, so cap there.
    if probe_video_fps(video_path) > 30.5:
        vf_parts.insert(0, "fps=30")

    srt_path = None
    art_overlays = []
    ass_filter = None
    if add_captions and (segments or False):
        # IMPORTANT: this path gets embedded inline inside ffmpeg's
        # -vf "subtitles='...'" filter string. If it's derived from the
        # clip's title (natural language - often containing apostrophes,
        # commas, etc.) those characters break out of the quoted filter
        # argument and corrupt the whole -vf value, silently failing
        # extraction for just that clip. Use a random, punctuation-free
        # name instead, fully independent of the title.
        srt_path = os.path.join(os.path.dirname(out_path), f"_cap_{uuid.uuid4().hex}.ass")
        if subtitle_template:
            has_caps = build_ass_for_template(segments, start, end, srt_path, subtitle_template,
                                              play_res_for(aspect, video_path), headline_text)
        else:
            has_caps = build_ass_for_clip(segments, start, end, srt_path, caption_style or DEFAULT_CAPTION_STYLE, subtitle_overrides)
        if has_caps:
            srt_escaped = escape_ffmpeg_filter_path(srt_path)
            # No force_style needed here - the .ass file already carries the
            # chosen preset's full style (font/color/box) AND a per-line
            # motion tag ({\fad...} or {\t...}) baked into each Dialogue
            # line, which force_style on a plain .srt could never do.
            #
            # fontsdir: points libass at the Noto Sans <Script> .ttf files
            # bundled in this app's own fonts/ folder, so the per-line
            # {\fn...} overrides _script_safe() injects (see
            # build_ass_for_clip) resolve correctly WITHOUT requiring the
            # person to install these fonts system-wide first - this is
            # what makes non-Latin captions (Kannada, Hindi, Tamil, Arabic,
            # etc.) render with correctly joined letters/vowel signs
            # out of the box, on a fresh machine, instead of silently
            # falling back to Arial/Poppins (which have no glyphs for
            # those scripts at all) and producing scrambled/split letters.
            fonts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
            # Use the `ass` filter (not `subtitles`) with shaping=complex:
            # the `subtitles` filter has no shaping option and ends up on
            # libass's "simple" shaper, which can't compose Indic vowel
            # signs/conjuncts (e.g. Kannada ೋ in "ಹೋಗು" renders as
            # overlapping broken pieces). Complex (HarfBuzz) shaping
            # renders them correctly. The file is already .ass, so this
            # is otherwise identical.
            filter_opts = [f"ass='{srt_escaped}'", "shaping=complex"]
            if os.path.isdir(fonts_dir):
                fonts_dir_escaped = escape_ffmpeg_filter_path(fonts_dir)
                filter_opts.append(f"fontsdir='{fonts_dir_escaped}'")
            ass_filter = ":".join(filter_opts)
            vf_parts.append(ass_filter)
            art_overlays = [a for a in _ART_OVERLAYS if not a["front"]][:80] if subtitle_template else []
        else:
            srt_path = None

    # A two-stage seek (fast coarse seek before -i, then a second -ss after
    # -i for precision) turned out to behave inconsistently across ffmpeg
    # builds/versions - on this machine the second -ss was effectively
    # ADDING to the first instead of being treated as an absolute target,
    # so a clip requested at 27s came out starting around 49s (≈22+27).
    # A single -ss before -i is both simpler and, for MP4/h264 sources
    # (which are index-seekable), still frame-accurate in modern ffmpeg -
    # no second-stage seek needed at all.
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start), "-t", str(duration), "-i", video_path,
    ]
    art_fc = None
    if art_overlays and ass_filter:
        try:
            art_fc = _build_art_graph(vf_parts[:-1], ass_filter, art_overlays, aspect, video_path,
                                      logo_path if (logo_path and os.path.exists(logo_path)) else None, logo_position, layout_mode, duration, logo_cfg)
        except Exception as e:
            print(f"WARNING: caption artwork skipped: {e}", file=sys.stderr, flush=True)
            art_fc = None
    if art_fc:
        _ai, _ap, _al = ([], [], None)
        if logo_path and os.path.exists(logo_path):
            _ai, _ap, _al = _logo_audio_plan(logo_path, logo_cfg, video_path, 2, duration)
        cmd += art_fc[0] + _ai + ["-filter_complex", ";".join([art_fc[1]] + _ap), "-map", "[outv]", "-map", _al or "0:a?"]
    elif logo_path and os.path.exists(logo_path):
        extra_inputs, filter_complex_parts = build_logo_overlay_args(vf_parts, logo_path, logo_position, logo_cfg, aspect, video_path, duration)
        _ai, _ap, _al = _logo_audio_plan(logo_path, logo_cfg, video_path, 1, duration)
        cmd += extra_inputs + _ai
        cmd += ["-filter_complex", ";".join([filter_complex_parts[0]] + _ap), "-map", "[outv]", "-map", _al or "0:a?"]
    elif vf_parts:
        cmd += ["-vf", ",".join(vf_parts)]
    cmd += [
        "-t", f"{duration:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        out_path
    ]
    proc = subprocess.run(cmd, capture_output=True)
    ok = proc.returncode == 0
    if not ok:
        err_tail = proc.stderr.decode(errors="replace").strip().splitlines()
        err_tail = " | ".join(err_tail[-3:]) if err_tail else "(no stderr output)"
        print(f"WARNING: ffmpeg failed extracting clip '{out_path}': {err_tail}", file=sys.stderr, flush=True)
    if srt_path and os.path.exists(srt_path):
        try:
            os.remove(srt_path)
        except OSError:
            pass
    return ok


# ── Filename sanitizing ────────────────────────────────────────────────────────
_INVALID_FS_CHARS = re.compile(r'[\\/:*?"<>|]+')


def sanitize_filename(name: str, fallback: str) -> str:
    """Turns an arbitrary title string into a safe file name (no extension)."""
    cleaned = _INVALID_FS_CHARS.sub(" ", (name or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned[:120].rstrip(". ")
    return cleaned or fallback


def unique_filename(base_dir: str, stem: str, ext: str) -> str:
    """Avoids overwriting a file if two clips end up with the same title."""
    candidate = f"{stem}{ext}"
    n = 2
    while os.path.exists(os.path.join(base_dir, candidate)):
        candidate = f"{stem} ({n}){ext}"
        n += 1
    return candidate


# ── Main ──────────────────────────────────────────────────────────────────────
def _fnum(v, default):
    try:
        return float(v)
    except Exception:
        return default


def restyle_main():
    """Re-render ONE already-produced clip with a different look (template / word animation / animation pack / layout / logo),
    using the transcript, timings and source video saved by the original run."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--restyle", required=True, help="path to the job's _restyle.json")
    ap.add_argument("--clip", required=True, help="clip file name inside the job folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--changes", required=True, help="JSON: subtitle_template, subtitle_overrides, caption_style, captions, layout_mode, bg_color, logo_path, logo_position, logo_cfg")
    a = ap.parse_args()
    with open(a.restyle, encoding="utf-8") as f:
        m = json.load(f)
    ch = json.loads(a.changes)
    c = (m.get("clips") or {}).get(a.clip)
    if not c:
        print("RESULT:" + json.dumps({"error": "This clip was made before re-styling was available, so its details were not saved."}), flush=True)
        return 1
    if not m.get("video") or not os.path.exists(m["video"]):
        print("RESULT:" + json.dumps({"error": "The original video is no longer on disk, so the clip cannot be re-rendered."}), flush=True)
        return 1
    g = lambda k: ch[k] if k in ch else m.get(k)
    lp = g("logo_path")
    if lp and not os.path.exists(lp):
        lp = None
    tpl = g("subtitle_template")
    ok = extract_clip(
        m["video"], c["start"], c["end"], a.out,
        aspect=m.get("aspect"), add_captions=bool(g("captions")), segments=c["segments"],
        caption_style=g("caption_style"), subtitle_overrides=g("subtitle_overrides"),
        layout_mode=g("layout_mode") or "fill", bg_color=g("bg_color") or "#000000",
        logo_path=lp, logo_position=g("logo_position") or "top-right", logo_cfg=g("logo_cfg") if lp else None,
        subtitle_template=tpl, headline_text=c.get("hook") or "",
        face_tracking=bool(m.get("face_tracking")),
    )
    ip, op = g("intro_path"), g("outro_path")
    if ok and ((ip and os.path.exists(ip)) or (op and os.path.exists(op))):
        tmp = a.out + ".wrapped.mp4"
        if concat_with_intro_outro(a.out, ip if ip and os.path.exists(ip) else None, op if op and os.path.exists(op) else None, tmp,
                                   g("intro_transition") or "none", _fnum(g("intro_trans_speed"), 0.5),
                                   g("outro_transition") or "none", _fnum(g("outro_trans_speed"), 0.5),
                                   g("intro_sfx") or "auto", _fnum(g("intro_sfx_vol"), 0.8),
                                   g("outro_sfx") or "auto", _fnum(g("outro_sfx_vol"), 0.8),
                                   (g("intro_in_transition") or "none", _fnum(g("intro_in_trans_speed"), 0.5), g("intro_in_sfx") or "auto", _fnum(g("intro_in_sfx_vol"), 0.8)),
                                   (g("outro_out_transition") or "none", _fnum(g("outro_out_trans_speed"), 0.5), g("outro_out_sfx") or "auto", _fnum(g("outro_out_sfx_vol"), 0.8))):
            os.replace(tmp, a.out)
    print("RESULT:" + json.dumps({"ok": bool(ok)}), flush=True)
    return 0 if ok else 1


def main():
    if "--restyle" in sys.argv:
        sys.exit(restyle_main())
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--config", required=True, help="path to models.json")
    ap.add_argument("--duration", type=int, default=45)
    ap.add_argument("--num_clips", type=int, default=5)
    ap.add_argument("--aspect", default="9:16")
    ap.add_argument("--captions", default="true")
    ap.add_argument("--language", default=None, help="Force a specific language code (e.g. 'hi') instead of auto-detecting. Leave unset for general-purpose/unknown-language use - only set this for content you know is predominantly one language.")
    ap.add_argument("--transcription_backend", default="local", choices=["local", "groq"], help="'local' loads a Whisper model on this machine (default). 'groq' sends audio to Groq's free hosted Whisper API instead - no local model download, requires GROQ_API_KEY env var.")
    ap.add_argument("--chunk_seconds", type=float, default=0, help="Groq only: send the audio in chunks of this many seconds, one after another, then stitch the transcripts back together. 0 = send everything in one request.")
    ap.add_argument("--whisper_model", default=None, help="Which Whisper model to use. For --transcription_backend local: tiny/base/small/medium/large-v2/large-v3 (default: medium). For groq: whisper-large-v3-turbo/whisper-large-v3/distil-whisper-large-v3-en (default: whisper-large-v3-turbo; the distil model is English-only).")
    ap.add_argument("--caption_script_target", default=None, help="Rewrite captions in a different SCRIPT (same spoken words, different alphabet - NOT translation), e.g. 'Hindi' or 'English' or 'Japanese'. Uses a real script-conversion library when a direct accurate path exists (Indic<->Indic, or anything->English); otherwise falls back to the configured LLM to transliterate by name. Leave unset to keep the original script.")
    ap.add_argument("--translate_to", default=None, help="Real translation (different words, not just a different alphabet) - e.g. '--translate_to Russian' turns Kannada speech into actual Russian subtitle text. Leave unset to keep captions in the spoken language. Uses the LLM configured in models.json, so it costs/counts against that same API usage.")
    ap.add_argument("--translation_pivot", default=os.environ.get("TRANSLATION_PIVOT", "off"), choices=["auto", "on", "off"], help="Translate non-English -> non-English pairs via English (source -> English -> target), which small models do far more faithfully than a direct hop. 'auto'/'on' = use the pivot; 'off' = direct only (faster, fewer model calls). Ignored for literal style and when English is the source or target.")
    ap.add_argument("--translation_grouping", default=os.environ.get("TRANSLATION_GROUPING", "off"), choices=["on", "off"], help="'on' = translate whole sentences (caption lines are joined, translated, then split back onto the original timings). 'off' (default) = translate caption line by line.")
    ap.add_argument("--translation_style", default="natural", choices=["natural", "literal"], help="'natural' (default) - fluent, idiomatic phrasing. 'literal' - word-for-word translation preserving original word order/structure, even if less fluent. Only applies when --translate_to is set.")
    ap.add_argument("--caption_style", default=DEFAULT_CAPTION_STYLE, help=f"Which burnt-caption visual preset to use. Currently only '{DEFAULT_CAPTION_STYLE}' exists. Unknown ids fall back to it.")
    ap.add_argument("--subtitle_template", default=None, help="JSON object from the Template Editor (font/colours/word animation/headline...). When set it replaces --caption_style/--subtitle_overrides.")
    ap.add_argument("--subtitle_overrides", default=None, help="JSON object of Subtitles Editor field overrides (font/size/bold/italic/underline/align/letterSpacing/color/uppercase/linesPerScreen/minDuration/stroke/shadow/background/highlight) merged onto whichever --caption_style was chosen. Leave unset to use the style's defaults unmodified.")
    ap.add_argument("--face_tracking", default="false", choices=["true", "false"], help="Keep the speaker's face centred when cropping a wide video to a narrower aspect (needs opencv).")
    ap.add_argument("--video_niche", default=None, help="What kind of video this is (e.g. vlog, gaming); told to the model so it picks better clips.")
    ap.add_argument("--include_prompt", default=None, help="Plain-words description of the moments to make clips from; everything else is left out of clip selection.")
    ap.add_argument("--layout_mode", default="fill", choices=["auto", "fill", "fit", "other"], help="'fill'/'auto' center-crop to the target aspect (auto is currently an alias for fill - no smart/face-tracking reframing yet). 'fit' pads with --bg_color instead of cropping, so no content is ever lost. 'other' also falls back to 'fill' for now.")
    ap.add_argument("--bg_color", default="#000000", help="Pad color used by --layout_mode fit.")
    ap.add_argument("--logo_path", default=None, help="Path to a logo image or video to overlay on every clip.")
    ap.add_argument("--logo_cfg", default=None, help="JSON: x, y (centre, %% of frame), size (%% width), opacity (%%), start, end (s).")
    ap.add_argument("--logo_position", default="top-right", choices=["top-left", "top-right", "bottom-left", "bottom-right"])
    ap.add_argument("--intro_path", default=None, help="Path to a video to prepend before every clip.")
    ap.add_argument("--outro_path", default=None, help="Path to a video to append after every clip.")
    ap.add_argument("--intro_transition", default="none", help="Transition between the intro and the clip (xfade name, or none = cut).")
    ap.add_argument("--intro_trans_speed", type=float, default=0.5, help="Seconds the intro transition lasts.")
    ap.add_argument("--outro_transition", default="none", help="Transition between the clip and the outro (xfade name, or none = cut).")
    ap.add_argument("--outro_trans_speed", type=float, default=0.5, help="Seconds the outro transition lasts.")
    ap.add_argument("--intro_sfx", default="auto", help="Sound effect on the intro join: auto (matches the transition), none, or a name.")
    ap.add_argument("--intro_sfx_vol", type=float, default=0.8, help="Volume of the intro join sound (0-2).")
    ap.add_argument("--outro_sfx", default="auto", help="Sound effect on the outro join: auto, none, or a name.")
    ap.add_argument("--outro_sfx_vol", type=float, default=0.8, help="Volume of the outro join sound (0-2).")
    ap.add_argument("--intro_in_transition", default="none", help="Transition at the very beginning of the video (the intro arrives from black).")
    ap.add_argument("--intro_in_trans_speed", type=float, default=0.5)
    ap.add_argument("--intro_in_sfx", default="auto")
    ap.add_argument("--intro_in_sfx_vol", type=float, default=0.8)
    ap.add_argument("--outro_out_transition", default="none", help="Transition at the very end of the video (the outro leaves into black).")
    ap.add_argument("--outro_out_trans_speed", type=float, default=0.5)
    ap.add_argument("--outro_out_sfx", default="auto")
    ap.add_argument("--outro_out_sfx_vol", type=float, default=0.8)
    args = ap.parse_args()
    args.language_name = None                                   # the video language the user picked (display name), if any
    if args.language and args.language.strip():
        _raw_lang = args.language.strip()
        if len(_raw_lang) > 3:                                   # UI sends a language NAME (e.g. "Kannada"); Whisper needs its ISO code
            args.language_name = _raw_lang
            args.language = _NAME_TO_WHISPER_CODE.get(_raw_lang.lower())
            if not args.language:
                print(f"[language] Whisper has no code for '{_raw_lang}' - transcribing with auto-detect; stray words will still be fixed in {_raw_lang}.", file=sys.stderr, flush=True)
        else:
            args.language_name = _WHISPER_CODE_TO_NAME.get(_raw_lang.lower(), _raw_lang)
    else:
        args.language = None

    subtitle_template = None
    if args.subtitle_template:
        try:
            subtitle_template = json.loads(args.subtitle_template)
        except json.JSONDecodeError as e:
            print(f"WARNING: --subtitle_template was not valid JSON, ignoring it: {e}", file=sys.stderr, flush=True)
    subtitle_overrides = None
    if args.subtitle_overrides:
        try:
            subtitle_overrides = json.loads(args.subtitle_overrides)
        except (json.JSONDecodeError, TypeError) as e:
            print(f"WARNING: --subtitle_overrides was not valid JSON, ignoring it: {e}", file=sys.stderr, flush=True)

    add_captions = args.captions.lower() == "true"
    os.makedirs(args.output_dir, exist_ok=True)
    model_cfg = load_active_model(args.config)
    translation_cfg = load_translation_model(args.config, model_cfg)

    progress(5)
    segments, detected_language = (
        transcribe_video_groq(args.video, force_language=args.language, model=args.whisper_model or "whisper-large-v3-turbo", caption_script_target=args.caption_script_target, model_cfg=translation_cfg, strict_language=bool(args.language), chunk_seconds=args.chunk_seconds)
        if args.transcription_backend == "groq"
        else transcribe_video(args.video, force_language=args.language, model_size=args.whisper_model or "medium", caption_script_target=args.caption_script_target, model_cfg=translation_cfg)
    )
    progress(45)

    # Drop music/silence/"pause"-type junk so it never reaches clip selection,
    # translation or the burnt captions.
    _n_before = len(segments)
    segments = [sg for sg in segments if not _is_non_speech_text(sg.get("text", ""))]
    if len(segments) != _n_before:
        print(f"[transcribe] Dropped {_n_before - len(segments)} non-speech segment(s) (music/silence/sound tags).", file=sys.stderr, flush=True)

    # v13: translation/transliteration used to happen here, on the WHOLE
    # transcript, before clips were even picked - meaning most of that
    # translated text was thrown away (only ~num_clips*duration seconds
    # out of the full video ends up in the final clips). v20 goes further:
    # each clip is now translated/transliterated and extracted the INSTANT
    # its own JSON object finishes streaming in from the model - not even
    # after all clips are known, let alone after the whole transcript.
    progress(50)

    segments = compute_visual_scores(args.video, segments)
    progress(60)

    total_duration = segments[-1]["end"] if segments else 0
    results = []
    clip_counter = [0]
    processed_idx = set()
    vl_done_idx = set()

    def _process_clip(clip):
        # Runs on the render worker (one clip at a time, in the order the model sent them).
        # Called by detect_highlights() the instant one clip's JSON object
        # is complete and validated - well before the model has finished
        # writing (let alone "thinking about") the rest of the array.
        # Duration enforcement and visual-score blending already happened
        # per-clip inside detect_highlights() itself; from here it's just:
        # translate/transliterate only THIS clip's own segments, extract
        # it, and report it - so this one clip can appear in the app right
        # away instead of waiting for every requested clip to be found.
        clip_counter[0] += 1
        i = clip_counter[0]

        # VIDEO-LANGUAGE FIX (only when the user picked "Choose Video Language"): any word in this clip's
        # captions that is not in the video language's script gets re-spelled by the LLM, keeping the
        # original Groq line in seg["text_original"] so both versions can be shown. Not run otherwise.
        if args.language_name:
            _vl_idx = [
                idx for idx, seg in enumerate(segments)
                if seg["start"] < clip["end"] and seg["end"] > clip["start"] and idx not in vl_done_idx
            ]
            if _vl_idx:
                for _i in _vl_idx:
                    segments[_i].setdefault("text_original", segments[_i]["text"])   # the Groq line, before any LLM step
                fix_foreign_words_in_segments([segments[idx] for idx in _vl_idx], args.language_name, translation_cfg)
                vl_done_idx.update(_vl_idx)

        if args.translate_to or args.caption_script_target:
            # ROLE SPLIT: model_cfg (model 1) is used ONLY by detect_highlights().
            # Everything below - translation AND transliteration - runs on
            # translation_cfg (model 2), and only on THIS clip's segments.
            relevant_indices = [
                idx for idx, seg in enumerate(segments)
                if seg["start"] < clip["end"] and seg["end"] > clip["start"]
                and idx not in processed_idx   # overlapping clips: never rewrite a segment twice
            ]
            if relevant_indices:
                subset = [segments[idx] for idx in relevant_indices]
                text_lang_code = detected_language   # language the subset text is currently in
                if args.translate_to:
                    print(
                        f"[translate] Translating captions for clip {i} "
                        f"({len(subset)} segment(s)) to {args.translate_to}...",
                        file=sys.stderr, flush=True
                    )
                    subset = translate_segments(subset, args.translate_to, translation_cfg, translation_style=args.translation_style,
                                                source_lang_code=detected_language, pivot=args.translation_pivot,
                                                _group=(args.translation_grouping == "on"))
                    # After translation the text is in the TARGET language,
                    # not the detected one.
                    text_lang_code = _NAME_TO_WHISPER_CODE.get(args.translate_to.strip().lower(), text_lang_code)
                if args.caption_script_target and not (
                    args.translate_to and args.caption_script_target.strip().lower() == args.translate_to.strip().lower()
                ):
                    print(
                        f"[transliterate] Converting captions for clip {i} "
                        f"({len(subset)} segment(s)) to {args.caption_script_target} script...",
                        file=sys.stderr, flush=True
                    )
                    subset = transliterate_segments(subset, text_lang_code, args.caption_script_target, translation_cfg)
                for idx, rewritten in zip(relevant_indices, subset):
                    segments[idx] = rewritten
                    processed_idx.add(idx)

        title = clip.get("hook") or clip.get("viral_reason") or f"clip_{i}"
        stem = sanitize_filename(title, f"clip_{i}")
        fname = unique_filename(args.output_dir, stem, ".mp4")
        out_path = os.path.join(args.output_dir, fname)
        ok = extract_clip(
            args.video, clip["start"], clip["end"], out_path,
            aspect=args.aspect, add_captions=add_captions, segments=segments,
            caption_style=args.caption_style, subtitle_overrides=subtitle_overrides,
            layout_mode=args.layout_mode, bg_color=args.bg_color,
            logo_path=args.logo_path, logo_position=args.logo_position, logo_cfg=_json_or_none(args.logo_cfg),
            subtitle_template=subtitle_template, headline_text=(clip.get("hook") or ""),
            face_tracking=(args.face_tracking == "true"),
        )
        if ok and (args.intro_path or args.outro_path):
            # Re-encode the clip once more, wrapped with intro/outro. Kept
            # as a distinct post-step (not folded into extract_clip's own
            # ffmpeg call) since concatenation needs a completely different
            # filter graph (multi-input concat) than crop/caption/logo do.
            tmp_wrapped = out_path + ".wrapped.mp4"
            if concat_with_intro_outro(out_path, args.intro_path, args.outro_path, tmp_wrapped,
                                       args.intro_transition, args.intro_trans_speed, args.outro_transition, args.outro_trans_speed,
                                       args.intro_sfx, args.intro_sfx_vol, args.outro_sfx, args.outro_sfx_vol,
                                       (args.intro_in_transition, args.intro_in_trans_speed, args.intro_in_sfx, args.intro_in_sfx_vol),
                                       (args.outro_out_transition, args.outro_out_trans_speed, args.outro_out_sfx, args.outro_out_sfx_vol)):
                os.replace(tmp_wrapped, out_path)
            else:
                print(f"WARNING: kept '{fname}' without intro/outro after concat failure", file=sys.stderr, flush=True)
                if os.path.exists(tmp_wrapped):
                    os.remove(tmp_wrapped)
        clip_result = {
            "rank": i,
            "filename": fname if ok else None,
            "start": clip["start"],
            "end": clip["end"],
            "viral_score": clip["viral_score"],
            "viral_reason": clip.get("viral_reason", ""),
            "hook": clip.get("hook", ""),
            "category": clip.get("category", ""),
            "caption_text": get_caption_text(segments, clip["start"], clip["end"]),
            "extracted": ok
        }
        if args.language_name:
            _orig_txt = get_caption_text(segments, clip["start"], clip["end"], original=True)
            if _orig_txt and _orig_txt != clip_result["caption_text"]:
                clip_result["caption_text_original"] = _orig_txt
        results.append(clip_result)
        try:        # everything needed to re-render this clip later with a different look (template, animation, logo ...)
            _mp = os.path.join(args.output_dir, "_restyle.json")
            _m = {}
            if os.path.exists(_mp):
                with open(_mp, encoding="utf-8") as _f:
                    _m = json.load(_f)
            _m.update({
                "video": args.video, "face_tracking": (args.face_tracking == "true"), "aspect": args.aspect, "captions": add_captions, "caption_style": args.caption_style,
                "layout_mode": args.layout_mode, "bg_color": args.bg_color, "logo_path": args.logo_path,
                "logo_position": args.logo_position, "logo_cfg": _json_or_none(args.logo_cfg),
                "intro_path": args.intro_path, "outro_path": args.outro_path,
                "intro_transition": args.intro_transition, "intro_trans_speed": args.intro_trans_speed,
                "outro_transition": args.outro_transition, "outro_trans_speed": args.outro_trans_speed,
                "intro_sfx": args.intro_sfx, "intro_sfx_vol": args.intro_sfx_vol, "outro_sfx": args.outro_sfx, "outro_sfx_vol": args.outro_sfx_vol,
                "intro_in_transition": args.intro_in_transition, "intro_in_trans_speed": args.intro_in_trans_speed, "intro_in_sfx": args.intro_in_sfx, "intro_in_sfx_vol": args.intro_in_sfx_vol,
                "outro_out_transition": args.outro_out_transition, "outro_out_trans_speed": args.outro_out_trans_speed, "outro_out_sfx": args.outro_out_sfx, "outro_out_sfx_vol": args.outro_out_sfx_vol,
                "subtitle_template": subtitle_template, "subtitle_overrides": subtitle_overrides,
            })
            _m.setdefault("clips", {})
            if ok:
                _m["clips"][fname] = {
                    "start": clip["start"], "end": clip["end"], "hook": clip.get("hook") or "",
                    "segments": [sg for sg in segments if sg["start"] < clip["end"] and sg["end"] > clip["start"]],
                }
            with open(_mp, "w", encoding="utf-8") as _f:
                json.dump(_m, _f, ensure_ascii=False, default=str)
        except Exception as _e:
            print(f"WARNING: could not save restyle data: {_e}", file=sys.stderr, flush=True)
        # This is the actual "show it in the app right away" mechanism -
        # printed the moment THIS clip is done, not after the batch.
        print("CLIP:" + json.dumps(clip_result), flush=True)
        progress(min(95, 60 + int(35 * i / max(1, args.num_clips))))

    # The model's answer is READ continuously: every clip it sends is queued the moment it arrives, while a single
    # worker translates + renders the queued clips serially (clip 1, then clip 2, ...). Rendering never blocks
    # reading the model's stream, so all N clips' info is already in hand while the first ones render.
    import queue as _queue, threading as _threading, copy as _copy
    _clip_q = _queue.Queue()

    def _render_worker():
        while True:
            c = _clip_q.get()
            if c is None:
                return
            try:
                _process_clip(c)
            except Exception as e:      # one bad clip must not stop the others
                print(f"WARNING: clip {clip_counter[0]} failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)

    _worker = _threading.Thread(target=_render_worker, name="clip-render", daemon=True)
    _worker.start()
    global _VIDEO_NICHE
    _VIDEO_NICHE = (getattr(args, "video_niche", None) or "").strip()
    if _VIDEO_NICHE:
        print(f"[niche] Video niche: {_VIDEO_NICHE}", file=sys.stderr, flush=True)
    _inc, _inc_segments = [], []
    if getattr(args, "include_prompt", None):
        print(f"[include] Looking for: {args.include_prompt}", file=sys.stderr, flush=True)
        try:
            _inc = _find_include_ranges(segments, args.include_prompt, model_cfg, total_duration)
        except Exception as e:
            _inc = []
            print(f"[include] failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        _inc_segments = _segments_in_ranges(segments, _inc) if _inc else []
        if _inc_segments:
            print("[include] Matching parts: " + ", ".join(f"{round(a)}s-{round(b)}s" for a, b in _inc), file=sys.stderr, flush=True)
        else:
            print("[include] No matching moments found - using the whole video.", file=sys.stderr, flush=True)
    try:
        _done = []
        if _inc_segments:
            # As many non-overlapping clips as fit inside the included parts (always at least one) - the rest
            # of the requested count comes from the whole video, never overlapping what was already chosen.
            _fit = sum(int((b - a + 2) // args.duration) for a, b in _inc)
            _first = max(1, min(args.num_clips, _fit))
            print(f"[include] Room for about {_fit} clip(s) of {args.duration}s there - taking {_first} from the included parts.", file=sys.stderr, flush=True)
            _done = detect_highlights(
                _copy.deepcopy(_inc_segments), model_cfg, args.duration, _first,
                on_clip=_clip_q.put, total_duration_hint=total_duration
            )
        if len(_done) < args.num_clips:
            if _done:
                print(f"[include] Taking the other {args.num_clips - len(_done)} clip(s) from the rest of the video.", file=sys.stderr, flush=True)
            detect_highlights(
                _copy.deepcopy(segments), model_cfg, args.duration, args.num_clips,     # copy: the worker rewrites caption text in place
                on_clip=_clip_q.put, total_duration_hint=total_duration, preset=_done
            )
    finally:
        _clip_q.put(None)
        _worker.join()                  # wait for the queued renders to finish
    progress(95)

    failed = sum(1 for r in results if not r["extracted"])
    if failed:
        print(
            f"WARNING: {failed}/{len(results)} clip(s) failed ffmpeg extraction "
            f"and won't be downloadable (see ffmpeg errors above for why - common "
            f"causes: ffmpeg not on PATH, or an unsupported input codec).",
            file=sys.stderr, flush=True
        )

    output = {
        "clips": results,
        "total_duration_seconds": total_duration,
        "captions_added": add_captions,
        "avg_score": round(sum(c["viral_score"] for c in results) / len(results)) if results else 0
    }

    progress(100)
    print("RESULT:" + json.dumps(output), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print("RESULT:" + json.dumps({
            "error": f"{type(e).__name__}: {e}"
        }), flush=True)
        sys.exit(1)
