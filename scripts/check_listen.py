"""Test Listen & Learn (js/listen/) in headless Chromium with scripted stand-ins for the Web Speech API and <audio>.

Headless browsers have no real voices, so a fake `speechSynthesis` is injected that "speaks" each utterance for a
fixed time and logs it. Recorded narration (narration/<dir>/<id>.<mode>.mp3) is played through a fake `Audio` that
logs every play() (file, start time, speed) and whose clock the test moves by hand (window.__seek / __end).
Both make playback deterministic.

Sections: 1. Read aloud on every lesson. 2. Recorded Explain / Quick revision on every lesson that has it: files,
timings, staleness, and playback in the page. 3. Player controls on What is ML? 4. Fallbacks (scripts without audio,
lessons without scripts, browsers without speech).

Usage:  ~/my_env/bin/python scripts/check_listen.py [--only id1,id2] [--shots DIR]
Needs the local server running (tmux ml-dash:serve -> http://127.0.0.1:8765). Exit code 1 on any failure.
"""
import argparse, glob, json, os, re, sys, pathlib
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from check_pages import routes, BASE  # noqa: E402
from narration_source import EXTRACT, sha_of  # noqa: E402
from build_narration_audio import sha as script_sha, SETTINGS, MODES as AUDIO_MODES  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]

FAKE_TTS = r"""
(() => {
  const log = (window.__spoken = []);
  window.__cancels = 0;
  const voices = [
    { name: 'Test English', lang: 'en-US', voiceURI: 'test-en', default: true, localService: true },
    { name: 'Test Second', lang: 'en-GB', voiceURI: 'test-gb', default: false, localService: true },
  ];
  let queue = [], cur = null, timer = null;
  const next = () => {
    cur = queue.shift(); if (!cur) return;
    log.push({ text: cur.text, rate: cur.rate, voice: cur.voice && cur.voice.voiceURI, hash: location.hash });
    cur.onstart && cur.onstart({});
    const c = cur;
    timer = setTimeout(() => { if (cur !== c) return; cur = null; c.onend && c.onend({}); if (!cur) next(); }, window.__ttsMs || 2);
  };
  const ss = {
    speaking: false, paused: false, pending: false,
    getVoices: () => voices, addEventListener() {}, removeEventListener() {},
    speak(u) { queue.push(u); if (!cur) next(); },
    cancel() { window.__cancels++; queue = []; clearTimeout(timer); const c = cur; cur = null; if (c && c.onerror) c.onerror({ error: 'interrupted' }); },
    pause() {}, resume() {},
  };
  Object.defineProperty(window, 'speechSynthesis', { value: ss, configurable: true });
  window.SpeechSynthesisUtterance = function (t) { this.text = t; this.rate = 1; this.voice = null; this.lang = ''; };
})();
"""
FAKE_AUDIO = r"""
(() => {
  window.__audio = [];
  class FakeAudio {
    constructor() { this._l = {}; this.src = ''; this.currentTime = 0; this.playbackRate = 1; this.readyState = 1; this.paused = true; this.preload = ''; }
    addEventListener(t, f) { (this._l[t] = this._l[t] || []).push(f); }
    removeEventListener(t, f) { this._l[t] = (this._l[t] || []).filter((g) => g !== f); }
    fire(t) { (this._l[t] || []).slice().forEach((f) => f({})); }
    play() { this.paused = false; window.__audioCur = this; window.__audio.push({ src: this.src, t: this.currentTime, rate: this.playbackRate, hash: location.hash }); return Promise.resolve(); }
    pause() { this.paused = true; }
    load() {} removeAttribute(a) { if (a === 'src') this.src = ''; }
  }
  window.Audio = FakeAudio;
  window.__seek = (t) => { const a = window.__audioCur; if (!a) return; a.currentTime = t; a.fire('timeupdate'); };
  window.__end = () => { const a = window.__audioCur; if (!a) return; a.paused = true; a.fire('ended'); };
})();
"""
FAKE_TTS += FAKE_AUDIO
NO_TTS = "delete window.speechSynthesis; delete window.SpeechSynthesisUtterance;"
# symbols that should never reach the voice (speech.js speakable() must have spelled them out)
RAW = re.compile(r"[α-ωΓΔΘΛΠΦΨΩ²³⁰-⁹₀-₉→←×≥≤≈±−∂√Σ·]|<\/?\w+>")

fails = []
def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond: fails.append(msg)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only"); ap.add_argument("--shots")
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else None
    with sync_playwright() as p:
        exe = sorted(glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell")))
        b = p.chromium.launch(executable_path=exe[-1] if exe else None)

        def new(init=FAKE_TTS, **kw):
            ctx = b.new_context(viewport=kw.pop("viewport", {"width": 1366, "height": 900}), **kw)
            ctx.add_init_script(init)
            pg = ctx.new_page(); pg.errs = []
            pg.on("console", lambda m: pg.errs.append(m.text) if m.type == "error" else None)
            pg.on("pageerror", lambda e: pg.errs.append(str(e)))
            return ctx, pg

        def goto(pg, route):
            pg.goto(f"{BASE}#/{route}"); pg.wait_for_selector(".lesson-nav .ll-open", timeout=15000); pg.wait_for_timeout(300)

        def spoken(pg): return pg.evaluate("window.__spoken")
        def now(pg): return pg.inner_text(".ll-now")

        # ---- 1. Read Aloud reads every lesson end to end ------------------------------------------------------
        print("1. Read Aloud on every lesson (full play-through)")
        ctx, pg = new()
        for tab, d, tid in routes():
            if only and tid not in only: continue
            pg.errs.clear()
            goto(pg, f"{tab}/{tid}")
            pg.evaluate("window.__spoken.length = 0; window.__ttsMs = 1")
            if pg.is_hidden("#ll-bar"): pg.click(".ll-open")
            pg.click(".ll-play")
            pg.wait_for_function("document.querySelector('.ll-msg') && /End of the lesson/.test(document.querySelector('.ll-msg').textContent)", timeout=60000)
            s = [x["text"] for x in spoken(pg)]
            sections = [t for t in s if t.startswith("Section ")]
            raw = sorted({m for t in s for m in RAW.findall(t)})
            ok = len(sections) == 6 and not raw and not pg.errs and len(s) > 30
            check(ok, f"{tab}/{tid}: {len(s)} utterances, {len(sections)} sections" + (f", raw symbols {raw}" if raw else "") + (f", errors {pg.errs[:2]}" if pg.errs else ""))
        ctx.close()

        # ---- 2. recorded narration on every lesson that has it ----------------------------------------------------
        print("2. Recorded Explain / Quick revision (narration/index.json)")
        index = json.loads((ROOT / "narration/index.json").read_text())
        script0 = None
        ctx, pg = new()
        for tab, d, tid in routes():
            key = f"{d}/{tid}"
            if only and tid not in only: continue
            e = index.get(key)
            if not e:
                print(f"  --   {key}: no narration yet"); continue
            script = json.loads((ROOT / f"narration/{key}.json").read_text())
            if key == "topics/what-is-ml": script0 = script
            goto(pg, f"{tab}/{tid}")
            src_now = sha_of(pg.evaluate(EXTRACT))
            check(e.get("source_sha") == src_now, f"{key}: lesson text unchanged since the narration was written"
                  + ("" if e.get("source_sha") == src_now else f" (recorded {e.get('source_sha')}, page now {src_now}: re-check the script, then re-record)"))
            if pg.is_hidden("#ll-bar"): pg.click(".ll-open")
            for mode in AUDIO_MODES:
                m = e["modes"].get(mode)
                if mode not in script:
                    check(not m, f"{key} {mode}: no script, no index entry"); continue
                tag = f"{key} {mode}"
                if not m or "audio" not in m:
                    check(False, f"{tag}: script has no recorded audio (run build_narration_audio.py {key})"); continue
                mp3 = ROOT / m["audio"]
                keys = list(script[mode]); paras = [len(v) if isinstance(v, list) else 1 for v in script[mode].values()]
                times = [t for c in m["chapters"] for t in c["paras"]]
                flat = [x for t in times for x in t]
                file_ok = mp3.exists() and mp3.stat().st_size > 10_000
                timing_ok = (keys == [c["key"] for c in m["chapters"]] and paras == [len(c["paras"]) for c in m["chapters"]]
                             and all(a < b for a, b in zip(flat, flat[1:])) and flat[-1] <= m["duration"] + 0.05)
                fresh = m.get("sha") == script_sha([script[mode], SETTINGS])
                # play in the page: right file, starts at the first paragraph, highlight follows the clock, ends cleanly
                pg.evaluate("window.__audio.length = 0; window.__spoken.length = 0")
                pg.select_option(".ll-mode", mode); pg.wait_for_timeout(150)
                pg.click(".ll-play"); pg.wait_for_timeout(150)
                log = pg.evaluate("window.__audio")
                played = bool(log) and log[0]["src"] == m["audio"] and abs(log[0]["t"] - times[0][0]) < 0.01 and not pg.evaluate("window.__spoken.length")
                last = m["chapters"][-1]
                pg.evaluate(f"window.__seek({last['paras'][-1][0] + 0.1})"); pg.wait_for_timeout(50)
                follows = pg.locator(f"#ch-{last['key']}.ll-chapter").count() == 1 and "(recorded)" in now(pg)
                pg.evaluate("window.__end()"); pg.wait_for_timeout(100)
                ended = "End of the lesson" in pg.inner_text(".ll-msg") and pg.get_attribute(".ll-play", "aria-label") == "Play"
                problems = [w for w, ok in [("mp3 missing or empty", file_ok), ("timings do not match the script", timing_ok),
                                            ("script changed since recording", fresh), (f"did not play from {times[0][0]}s: {log[:1]}", played),
                                            ("highlight did not follow the audio", follows), ("did not end cleanly", ended)] if not ok]
                check(not problems, f"{tag}: {m['duration'] / 60:.1f} min, {sum(paras)} paragraphs" + (f": {'; '.join(problems)}" if problems else ""))
            check(not pg.errs, f"{key}: no console errors {pg.errs[:2]}"); pg.errs.clear()
            pg.select_option(".ll-mode", "read")
        ctx.close()
        missing = [f"{d}/{i}" for _, d, i in routes() if (not only or i in only) and f"{d}/{i}" not in index]
        if missing: print(f"  ({len(missing)} lesson(s) without narration: {' '.join(missing)})")

        if only and "what-is-ml" not in only:
            b.close(); return finish()

        # ---- 3. controls on What is ML? -----------------------------------------------------------------------
        print("3. Controls, highlighting and preferences (concepts/what-is-ml)")
        ctx, pg = new()
        goto(pg, "concepts/what-is-ml")
        check(pg.is_hidden("#ll-bar"), "player starts closed")
        pg.click(".ll-open")
        check(pg.is_visible("#ll-bar"), "Listen button opens the player")
        check("1/6" in now(pg), f"status shows chapter count before playing: {now(pg)!r}")
        pg.evaluate("window.__ttsMs = 250")
        pg.click(".ll-play"); pg.wait_for_timeout(900)
        s = spoken(pg)
        check(s and s[0]["text"].startswith("What is machine learning"), f"starts with the lesson title: {s[0]['text'][:60] if s else None!r}")
        check(pg.locator("#ch-what.ll-chapter").count() == 1, "chapter 1 is highlighted")
        check(pg.locator(".lesson-nav button[aria-current=step]").inner_text().endswith("What is it"), "chapter strip marks chapter 1")
        check(pg.locator(".ll-current").count() == 1, "the paragraph being read is highlighted")
        check(pg.get_attribute(".ll-play", "aria-label") == "Pause", "play button turns into pause")
        # pause / resume
        pg.click(".ll-play"); pg.wait_for_timeout(100); n = len(spoken(pg)); last = spoken(pg)[-1]["text"]
        pg.wait_for_timeout(800)
        check(len(spoken(pg)) == n, "pause stops speech")
        check(pg.get_attribute(".ll-play", "aria-label") == "Resume", "button reads Resume while paused")
        pg.click(".ll-play"); pg.wait_for_timeout(200)
        check(spoken(pg)[n]["text"] == last, "resume restarts the interrupted sentence")
        # next / previous chapter
        pg.click(".ll-btn[aria-label='Next chapter']"); pg.wait_for_timeout(300)
        check(any(x["text"].startswith("Section 2") for x in spoken(pg)[-3:]), f"next chapter jumps to chapter 2: {[x['text'][:30] for x in spoken(pg)[-3:]]!r}")
        check(pg.locator("#ch-why.ll-chapter").count() == 1 and pg.locator("#ch-what.ll-chapter").count() == 0, "highlight moves to chapter 2")
        pg.click(".ll-btn[aria-label='Previous chapter']"); pg.wait_for_timeout(300)
        check(pg.locator("#ch-what.ll-chapter").count() == 1, "previous chapter returns to chapter 1")
        # automatic progression
        pg.evaluate("window.__ttsMs = 1"); pg.click(".ll-btn[aria-label='Next chapter']")
        pg.wait_for_function("window.__spoken.some(x => x.text.startsWith('Section 3'))", timeout=20000)
        check(True, "chapter 2 runs into chapter 3 automatically")
        pg.click(".ll-btn[aria-label='Stop']"); pg.wait_for_timeout(100); n = len(spoken(pg)); pg.wait_for_timeout(400)
        check(len(spoken(pg)) == n and pg.locator(".ll-chapter, .ll-current").count() == 0, "stop silences and clears highlights")
        # preferences
        exp = index["topics/what-is-ml"]["modes"]["explain"]; rev = index["topics/what-is-ml"]["modes"]["revision"]
        t0 = lambda m, ci=0: m["chapters"][ci]["paras"][0][0]
        pg.click(".ll-btn[aria-label='Listening settings']")
        pg.select_option(".ll-settings select[aria-label=Speed]", "1.5")
        pg.select_option(".ll-settings select[aria-label=Voice]", "test-gb")
        pg.select_option(".ll-mode", "explain")
        pg.reload(); pg.wait_for_selector(".ll-open"); pg.wait_for_timeout(400)
        check(pg.is_visible("#ll-bar"), "player stays open after reload")
        check(pg.eval_on_selector("select[aria-label=Speed]", "s => s.value") == "1.5", "speed is remembered")
        check(pg.eval_on_selector("select[aria-label=Voice]", "s => s.value") == "test-gb", "voice is remembered")
        check(pg.eval_on_selector(".ll-mode", "s => s.value") == "explain", "mode is remembered")
        # recorded Explain
        check("(recorded)" in now(pg), f"Explain is marked as recorded: {now(pg)!r}")
        pg.click(".ll-btn[aria-label='Listening settings']")
        check(pg.is_hidden(".ll-settings label.ll-field >> nth=0") and pg.is_visible(".ll-note"), "voice choice is replaced by the recorded-voice note")
        pg.click(".ll-btn[aria-label='Listening settings']")
        pg.evaluate("window.__audio.length = 0; window.__spoken.length = 0"); pg.click(".ll-play"); pg.wait_for_timeout(200)
        al = pg.evaluate("window.__audio")
        check(al and al[0]["src"] == exp["audio"] and abs(al[0]["t"] - t0(exp)) < 0.01, f"Explain plays the recording from the start: {al[:1]}")
        check(al and al[0]["rate"] == 1.5, "saved speed is applied to the recording")
        check(not spoken(pg), "the browser voice stays silent while the recording plays")
        pg.click(".ll-btn[aria-label='Listening settings']")
        pg.select_option(".ll-settings select[aria-label=Speed]", "1.25")
        pg.click(".ll-btn[aria-label='Listening settings']")
        check(pg.evaluate("window.__audioCur.playbackRate") == 1.25, "changing speed mid-play changes the recording's speed")
        pg.evaluate(f"window.__seek({exp['chapters'][0]['paras'][1][0] + 0.1})"); pg.wait_for_timeout(50)
        check(pg.locator("#ch-what.ll-chapter").count() == 1, "highlight stays in chapter 1 during chapter 1")
        pg.evaluate(f"window.__seek({t0(exp, 1) + 0.1})"); pg.wait_for_timeout(50)
        check(pg.locator("#ch-why.ll-chapter").count() == 1 and "2/6" in now(pg), f"highlight follows the recording into chapter 2: {now(pg)!r}")
        pg.click(".ll-play"); pg.wait_for_timeout(100)
        check(pg.evaluate("window.__audioCur.paused") and pg.get_attribute(".ll-play", "aria-label") == "Resume", "pause pauses the recording")
        n = len(pg.evaluate("window.__audio")); pg.click(".ll-play"); pg.wait_for_timeout(100)
        al = pg.evaluate("window.__audio")
        check(len(al) == n + 1 and abs(al[-1]["t"] - t0(exp, 1)) < 0.01, f"resume restarts the paragraph that was playing: {al[-1:]}")
        pg.click(".ll-btn[aria-label='Next chapter']"); pg.wait_for_timeout(100)
        al = pg.evaluate("window.__audio")
        check(abs(al[-1]["t"] - t0(exp, 2)) < 0.01 and pg.locator("#ch-where.ll-chapter").count() == 1, f"next chapter seeks to chapter 3: {al[-1:]}")
        pg.click(".ll-btn[aria-label='Previous chapter']"); pg.wait_for_timeout(100)
        check(abs(pg.evaluate("window.__audio")[-1]["t"] - t0(exp, 1)) < 0.01, "previous chapter seeks back to chapter 2")
        pg.select_option(".ll-mode", "revision"); pg.wait_for_timeout(300)
        al = pg.evaluate("window.__audio"); ci = [c["key"] for c in rev["chapters"]].index("why")
        check(al[-1]["src"] == rev["audio"] and abs(al[-1]["t"] - t0(rev, ci)) < 0.01,
              f"switching to Quick revision mid-play continues in the same chapter of the revision recording: {al[-1:]}")
        pg.evaluate("window.__end()"); pg.wait_for_timeout(100)
        check("End of the lesson" in pg.inner_text(".ll-msg"), "the end of the recording ends the lesson")
        # Read aloud uses the saved voice and speed
        pg.select_option(".ll-mode", "read"); pg.evaluate("window.__ttsMs = 50; window.__spoken.length = 0")
        pg.click(".ll-play"); pg.wait_for_timeout(300)
        s = spoken(pg)
        check(s and s[0]["rate"] == 1.25 and s[0]["voice"] == "test-gb", f"Read aloud uses the saved speed and voice: {s[:1]}")
        # cleanup on navigation
        pg.evaluate("window.__ttsMs = 200")
        pg.evaluate("location.hash = '#/concepts/pca'"); pg.wait_for_selector("#ch-what"); pg.wait_for_timeout(600)
        s = spoken(pg)
        check(all("what-is-ml" in x["hash"] for x in s), "navigating away stops narration of the old lesson")
        check(pg.locator(".ll-bar").count() == 1 and pg.locator(".lesson-nav .ll-open").count() == 1, "exactly one player after navigation")
        # continue to next lesson
        pg.evaluate("location.hash = '#/concepts/what-is-ml'"); pg.wait_for_timeout(800)
        pg.select_option(".ll-mode", "read")
        pg.click(".ll-btn[aria-label='Listening settings']")
        pg.check(".ll-settings input >> nth=1")  # Continue to the next lesson
        pg.evaluate("window.__ttsMs = 1")
        for _ in range(5): pg.click(".ll-btn[aria-label='Next chapter']"); pg.wait_for_timeout(150)
        pg.click(".ll-play") if pg.get_attribute(".ll-play", "aria-label") != "Pause" else None
        pg.wait_for_function("location.hash.endsWith('/train-test') && window.__spoken.some(x => x.hash.endsWith('/train-test'))", timeout=30000)
        check(True, "end of lesson continues into the next lesson (train-test)")
        pg.click(".ll-btn[aria-label='Stop']"); pg.click(".ll-btn[aria-label='Listening settings']"); pg.uncheck(".ll-settings input >> nth=1")
        check(not pg.errs, f"no console errors {pg.errs[:3]}")
        if a.shots:
            d = pathlib.Path(a.shots); d.mkdir(parents=True, exist_ok=True)
            pg.evaluate("location.hash = '#/concepts/what-is-ml'"); pg.wait_for_timeout(800)
            pg.evaluate("window.__ttsMs = 100000"); pg.click(".ll-btn[aria-label='Next chapter']"); pg.click(".ll-play"); pg.wait_for_timeout(800)
            pg.screenshot(path=str(d / "listen_desktop_light.png"))
        ctx.close()

        # ---- screenshots: dark + mobile ----------------------------------------------------------------------
        if a.shots:
            for name, kw in [("listen_desktop_dark", {"color_scheme": "dark"}), ("listen_mobile", {"viewport": {"width": 390, "height": 800}})]:
                ctx, pg = new(**kw)
                goto(pg, "concepts/what-is-ml"); pg.click(".ll-open")
                pg.click(".ll-btn[aria-label='Listening settings']")
                pg.evaluate("window.__ttsMs = 100000"); pg.click(".ll-play"); pg.wait_for_timeout(800)
                pg.screenshot(path=str(pathlib.Path(a.shots) / f"{name}.png"))
                ctx.close()

        # ---- 4. fallbacks --------------------------------------------------------------------------------------
        print("4. Fallbacks")
        def strip_audio(route):  # index as if the scripts had never been recorded
            idx = json.loads((ROOT / "narration/index.json").read_text())
            for e in idx.values():
                for k in list(e["modes"]): e["modes"][k] = {}
            route.fulfill(status=200, content_type="application/json", body=json.dumps(idx))
        ctx, pg = new(); ctx.route("**/narration/index.json", strip_audio)
        goto(pg, "concepts/what-is-ml"); pg.click(".ll-open")
        pg.select_option(".ll-mode", "explain"); pg.evaluate("window.__ttsMs = 20; window.__spoken.length = 0")
        pg.click(".ll-play"); pg.wait_for_timeout(300)
        s = spoken(pg); first = script0["explain"]["what"][0] if script0 else ""
        first = first if isinstance(first, str) else first["say"]
        check(s and s[0]["text"][:25] == first[:25] and not pg.evaluate("window.__audio.length") and "(recorded)" not in now(pg),
              f"a script without audio is read by the browser voice: {s[0]['text'][:50] if s else None!r}")
        pg.click(".ll-btn[aria-label='Stop']")
        check(not pg.errs, f"no console errors {pg.errs[:3]}")
        ctx.close()

        ctx, pg = new(); ctx.route("**/narration/index.json", lambda r: r.fulfill(status=404, body="not found"))
        goto(pg, "concepts/what-is-ml"); pg.click(".ll-open"); pg.wait_for_timeout(300)
        check(pg.eval_on_selector(".ll-mode", "s => s.value") == "read", "a lesson without scripts falls back to Read aloud")
        check(pg.eval_on_selector(".ll-mode option[value=explain]", "o => o.disabled"), "Explain is disabled where no script exists")
        ctx.close()

        ctx, pg = new(NO_TTS)
        goto(pg, "concepts/what-is-ml"); pg.click(".ll-open")
        pg.select_option(".ll-mode", "read"); pg.wait_for_timeout(200)
        check(pg.is_disabled(".ll-play"), "without the Web Speech API, Read aloud is disabled")
        check("does not provide" in pg.inner_text(".ll-msg"), "an explanation is shown")
        if "topics/what-is-ml" in index:
            pg.select_option(".ll-mode", "explain"); pg.wait_for_timeout(300)
            check(not pg.is_disabled(".ll-play"), "recorded Explain still plays without the Web Speech API")
        pg.evaluate("location.hash = '#/concepts/pca'"); pg.wait_for_selector("#ch-what"); pg.wait_for_timeout(400)
        check(not pg.errs, f"no console errors {pg.errs[:3]}")
        ctx.close()
        b.close()
    finish()


def finish():
    print(f"\n{len(fails)} failure(s)" if fails else "\nall checks passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
