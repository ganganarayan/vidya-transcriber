"""Vidya cloud transcriber worker (runs on GitHub Actions, no external speech API).

Input: a one-time job key. The recording's link is fetched from Vidya with the shared secret, so it
never appears in this public repo's logs. Output: an SRT posted back to Vidya, which saves the .txt/.srt
into the LMS repo. Logs show progress only, never transcript text.

Language: whatever is spoken - Hindi, English or both. Each 30-second window detects its own language
(multilingual), and a window Whisper writes in Urdu script is redone as Hindi (Devanagari).
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request

MODEL = os.environ.get("WHISPER_MODEL", "large-v3-turbo")
JOB = os.environ["JOB"]
CALLBACK = os.environ["CALLBACK"]
SECRET = os.environ["WORKER_SECRET"]
RUN_URL = os.environ.get("RUN_URL", "")
MAX_WORDS = 12  # words per subtitle line
VAD = {"threshold": 0.35, "speech_pad_ms": 600}  # same as the local transcriber
ARABIC = re.compile(r"[؀-ۿ]")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def call(method, query=None, body=None):
    url = CALLBACK + ("?" + urllib.parse.urlencode(query) if query else "")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {SECRET}", "Content-Type": "application/json", "User-Agent": "vidya-transcriber"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())


def download(url, folder="dl"):
    os.makedirs(folder, exist_ok=True)
    host = urllib.parse.urlparse(url).hostname or ""
    if "mega.nz" in host or "mega.co.nz" in host:
        subprocess.run(["megatools", "dl", "--no-progress", "--path", folder, url], check=True,
                       stdout=subprocess.DEVNULL)
    elif "drive.google.com" in host or "docs.google.com" in host:
        subprocess.run([sys.executable, "-m", "gdown", "--fuzzy", "-q", url, "-O", folder + "/"], check=True)
    else:
        subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", f"{folder}/source", url], check=True)
    files = [os.path.join(folder, f) for f in os.listdir(folder)]
    if not files:
        raise RuntimeError("Download gave no file")
    return max(files, key=os.path.getsize), host


def srt_time(s):
    ms = int(round(max(0.0, s) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    sec, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def cues_from(segments):
    """Short subtitle lines from word timestamps (as the local transcriber's 'Short lines')."""
    cues = []
    for seg in segments:
        words = [w for w in seg["words"] if w[2].strip()]
        if not words:
            if seg["text"].strip():
                cues.append((seg["start"], seg["end"], seg["text"].strip()))
            continue
        chunk = []
        for w in words:
            chunk.append(w)
            if len(chunk) >= MAX_WORDS or w[2].strip()[-1:] in ".?!।":
                cues.append((chunk[0][0], chunk[-1][1], "".join(x[2] for x in chunk).strip()))
                chunk = []
        if chunk:
            cues.append((chunk[0][0], chunk[-1][1], "".join(x[2] for x in chunk).strip()))
    out, prev = [], None
    for c in sorted(cues):
        if prev and c[2].lower() == prev[2].lower():  # repeated line glitch
            continue
        out.append(c)
        prev = c
    return out


def main():
    started = time.time()
    job = call("GET", {"job": JOB, "run": RUN_URL})
    url = job["audio_url"]
    print(f"::add-mask::{url}", flush=True)
    log(f"Job for video {job['youtube_id']}: downloading the recording")
    src, host = download(url)
    log(f"Downloaded {os.path.getsize(src) / 1e6:,.0f} MB from {host}; converting to 16 kHz mono")
    # Raw 32-bit float PCM: read straight into numpy (no PyAV, whose API changes broke decode_audio).
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-vn", "-ac", "1", "-ar", "16000",
                    "-f", "f32le", "-acodec", "pcm_f32le", "audio.raw"], check=True)
    os.remove(src)

    import numpy as np
    from faster_whisper import WhisperModel

    audio = np.fromfile("audio.raw", dtype=np.float32)
    duration = len(audio) / 16000
    log(f"Audio {duration / 60:.0f} min; loading {MODEL} on {os.cpu_count()} CPU cores")
    model = WhisperModel(MODEL, device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 4)

    def run(lang=None, start=0.0, end=None):
        """Transcribe audio[start:end]; returns plain dicts with absolute times."""
        part = audio[int(start * 16000):int(end * 16000) if end else None]
        segs, _ = model.transcribe(
            part, language=lang, multilingual=lang is None, vad_filter=True, vad_parameters=VAD,
            word_timestamps=True, beam_size=5, condition_on_previous_text=False)
        for g in segs:
            yield {"start": g.start + start, "end": g.end + start, "text": g.text,
                   "words": [(w.start + start, w.end + start, w.word) for w in (g.words or [])]}

    segments, last = [], time.time()
    for seg in run():
        segments.append(seg)
        if time.time() - last > 300:
            log(f"{min(100, seg['end'] / duration * 100):.0f}% done")
            last = time.time()

    # Lines Whisper wrote in Urdu script are Hindi speech: redo them in Hindi (Devanagari).
    fixed, redone = [], 0
    for seg in segments:
        if ARABIC.search(seg["text"]):
            redone += 1
            fixed.extend(run("hi", max(0.0, seg["start"] - 0.3), seg["end"] + 0.3))
        else:
            fixed.append(seg)
    if redone:
        log(f"Redid {redone} lines in Hindi script")

    cues = cues_from(fixed)
    srt = "\n".join(f"{i}\n{srt_time(s)} --> {srt_time(max(e, s + 0.5))}\n{t}\n" for i, (s, e, t) in enumerate(cues, 1))
    log(f"{len(cues)} subtitle lines; sending to Vidya")
    r = call("POST", body={"job": JOB, "ok": True, "srt": srt, "model": MODEL, "seconds": round(time.time() - started)})
    log(f"Saved: {r.get('status')} ({r.get('language')})")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # report the failure to Vidya, then fail the run
        msg = f"{type(e).__name__}: {e}"[:400]
        log(f"Failed: {type(e).__name__}")
        try:
            call("POST", body={"job": JOB, "ok": False, "error": msg})
        except Exception:
            pass
        sys.exit(1)
