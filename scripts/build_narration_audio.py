"""Record the Explain / Quick revision scripts (narration/<dir>/<id>.json) as MP3 with the Kokoro neural voice,
and write narration/index.json, which the player reads to know what exists.

Per lesson and mode: one MP3 (narration/<dir>/<id>.<mode>.mp3) with every paragraph of the script, a short pause
between paragraphs and a 3-second pause between chapters. index.json stores each paragraph's start / end time, so
the player can highlight, skip chapters and resume exactly. Incremental: a mode is re-recorded only when its script
text, the voice or the timing settings change (or --force).

Runs in the TTS environment (kept outside the repo, on /storage):
    ~/storage/ml_dash_tts/.venv/bin/python scripts/build_narration_audio.py            # every script
    ~/storage/ml_dash_tts/.venv/bin/python scripts/build_narration_audio.py topics/pca # one lesson
    ... --index-only   rewrite index.json from existing scripts / audio without recording
Setup of that environment and the model files: docs/LISTEN.md ("Recorded narration").
The local server must be running for the source fingerprint (scripts/narration_source.py); without it the
fingerprint is left unchanged and check_listen.py cannot tell whether the audio is out of date.
"""
import argparse, hashlib, json, os, re, subprocess, sys, tempfile, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
NARR = ROOT / "narration"
INDEX = NARR / "index.json"
MODELS = pathlib.Path(os.environ.get("KOKORO_MODELS", "/home/abalasubramanian/storage/ml_dash_tts/models"))
SITE_PY = os.path.expanduser("~/my_env/bin/python")  # has Playwright, for narration_source.py

VOICE, LANG, SPEED = "af_heart", "en-us", 1.0
PARA_GAP, CHAPTER_GAP, LEAD_IN = 0.6, 3.0, 0.3   # seconds
BITRATE = "48k"
SETTINGS = f"{VOICE}|{LANG}|{SPEED}|{PARA_GAP}|{CHAPTER_GAP}|{BITRATE}|lex2"
MODES = ("explain", "revision")
ARC = ("what", "why", "where", "how", "pitfalls", "recap")

# Pronunciation fixes, applied only to the audio (whole words, case-sensitive). Checked with
# kokoro.tokenizer.phonemize(): without these, "AUC" is read "awk", "CI" "sigh", "Seurat" "sue-rat".
LEXICON = [
    (r"\bAUCs\b", "A U Cs"), (r"\bAUC\b", "A U C"), (r"\bCIs\b", "C Is"), (r"\bCI\b", "C I"),
    (r"\bSeurat\b", "Sir-ah"), (r"\bROC\b", "R O C"), (r"\be\.g\.", "for example"), (r"\bi\.e\.", "that is"),
    (r"\bvs\.?\b", "versus"), (r"%", " percent"), (r"\bscRNA-seq\b", "single-cell RNA-seq"),
]


def tts_text(s):
    for pat, rep in LEXICON: s = re.sub(pat, rep, s)
    return re.sub(r"\s+", " ", s).strip()


def para_text(p):
    return p if isinstance(p, str) else p["say"]


def validate(key, script):
    errs = []
    for mode in script:
        if mode not in MODES: errs.append(f"unknown mode '{mode}'")
        chs = script[mode]
        keys = list(chs)
        if any(k not in ARC for k in keys): errs.append(f"{mode}: unknown chapter keys {[k for k in keys if k not in ARC]}")
        if keys != sorted(keys, key=ARC.index): errs.append(f"{mode}: chapters out of arc order {keys}")
        for k, paras in chs.items():
            if not isinstance(paras, list) or not paras: errs.append(f"{mode}.{k}: must be a non-empty list"); continue
            for j, p in enumerate(paras):
                t = para_text(p) if isinstance(p, (str, dict)) else None
                if not t or not t.strip(): errs.append(f"{mode}.{k}[{j}]: empty")
                elif re.search(r"[α-ωΓΔΘΛΠΦΨΩ²³₀-₉→×≥≤≈±−∂√Σ<>|]", t): errs.append(f"{mode}.{k}[{j}]: symbols must be spelled out: {t[:60]!r}")
    if errs: raise SystemExit(f"{key}: invalid script\n  " + "\n  ".join(errs))


def sha(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def source_sha(keys):
    try:
        out = subprocess.run([SITE_PY, str(ROOT / "scripts/narration_source.py"), "--sha", *keys], capture_output=True, text=True, timeout=600)
        return dict(line.split() for line in out.stdout.strip().splitlines() if line.strip())
    except Exception as e:  # server down / Playwright missing: keep the old fingerprints
        print("  (source fingerprint skipped:", e, ")"); return {}


_kokoro = None
def kokoro():
    global _kokoro
    if _kokoro is None:
        from kokoro_onnx import Kokoro
        _kokoro = Kokoro(str(MODELS / "kokoro-v1.0.onnx"), str(MODELS / "voices-v1.0.bin"))
    return _kokoro


def record(script_mode, mp3_path):
    """Synthesize every paragraph, join with pauses, encode to MP3. Returns (duration, chapters timing)."""
    import soundfile as sf, imageio_ffmpeg
    k = kokoro()
    sr, parts, t, chapters = 24000, [], LEAD_IN, []
    parts.append(np.zeros(int(LEAD_IN * sr), dtype=np.float32))
    for ci, (key, paras) in enumerate(script_mode.items()):
        if ci:
            parts.append(np.zeros(int(CHAPTER_GAP * sr), dtype=np.float32)); t += CHAPTER_GAP
        times = []
        for j, p in enumerate(paras):
            if j:
                parts.append(np.zeros(int(PARA_GAP * sr), dtype=np.float32)); t += PARA_GAP
            audio, sr = k.create(tts_text(para_text(p)), voice=VOICE, speed=SPEED, lang=LANG)
            audio = audio.astype(np.float32)
            times.append([round(t, 2), round(t + len(audio) / sr, 2)])
            parts.append(audio); t += len(audio) / sr
        chapters.append({"key": key, "paras": times})
    parts.append(np.zeros(int(0.5 * sr), dtype=np.float32))
    wav = np.concatenate(parts)
    with tempfile.TemporaryDirectory() as td:
        w = os.path.join(td, "n.wav"); sf.write(w, wav, sr)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", w, "-ac", "1", "-b:a", BITRATE, str(mp3_path)], check=True)
    return round(len(wav) / sr, 1), chapters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="*", help="<dir>/<id>; default: every script in narration/")
    ap.add_argument("--force", action="store_true"); ap.add_argument("--index-only", action="store_true")
    a = ap.parse_args()
    index = json.loads(INDEX.read_text()) if INDEX.exists() else {}
    found = sorted(str(p.relative_to(NARR))[:-5] for p in NARR.glob("*/*.json"))
    keys = a.keys or found
    for k in keys:
        if k not in found: raise SystemExit(f"no script narration/{k}.json")
    srcs = {} if a.index_only else source_sha(keys)
    for k in keys:
        script = json.loads((NARR / f"{k}.json").read_text())
        validate(k, script)
        entry = index.get(k, {"modes": {}})
        entry["script"] = f"narration/{k}.json"
        if k in srcs: entry["source_sha"] = srcs[k]
        modes = {}
        for mode in MODES:
            if mode not in script: continue
            old = entry.get("modes", {}).get(mode, {})
            mp3 = NARR / f"{k}.{mode}.mp3"
            want = sha([script[mode], SETTINGS])
            if a.index_only or (not a.force and old.get("sha") == want and mp3.exists()):
                modes[mode] = old if mp3.exists() and old.get("sha") == want else {}
                print(f"{k} {mode}: {'up to date' if modes[mode] else 'no audio (browser voice)'}")
                continue
            print(f"{k} {mode}: recording …", flush=True)
            dur, chapters = record(script[mode], mp3)
            modes[mode] = {"audio": f"narration/{k}.{mode}.mp3", "voice": VOICE, "duration": dur, "sha": want, "chapters": chapters}
            print(f"{k} {mode}: {dur / 60:.1f} min, {mp3.stat().st_size / 1e6:.1f} MB")
        entry["modes"] = modes
        index[k] = entry
    for k in list(index):  # scripts that were deleted
        if k not in found: del index[k]
    INDEX.write_text(json.dumps(dict(sorted(index.items())), indent=1) + "\n")
    print(f"wrote {INDEX.relative_to(ROOT)} ({len(index)} lessons)")


if __name__ == "__main__":
    main()
