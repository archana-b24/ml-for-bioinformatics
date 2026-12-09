"""Test Listen & Learn (js/listen/) in headless Chromium with a scripted stand-in for the Web Speech API.

Headless browsers have no real voices, so a fake `speechSynthesis` is injected that "speaks" each utterance for a
fixed time and logs it. That makes playback deterministic: what was said, at what rate, with which voice, in order.

Usage:  ~/my_env/bin/python scripts/check_listen.py [--only id1,id2] [--shots DIR]
Needs the local server running (tmux ml-dash:serve -> http://127.0.0.1:8765). Exit code 1 on any failure.
"""
import argparse, glob, os, re, sys, pathlib
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from check_pages import routes, BASE  # noqa: E402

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

        if only and "what-is-ml" not in only:
            b.close(); return finish()

        # ---- 2. controls on What is ML? -----------------------------------------------------------------------
        print("2. Controls, highlighting and preferences (concepts/what-is-ml)")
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
        pg.click(".ll-btn[aria-label='Listening settings']")
        pg.select_option(".ll-settings select[aria-label=Speed]", "1.5")
        pg.select_option(".ll-settings select[aria-label=Voice]", "test-gb")
        pg.select_option(".ll-mode", "explain")
        pg.reload(); pg.wait_for_selector(".ll-open"); pg.wait_for_timeout(400)
        check(pg.is_visible("#ll-bar"), "player stays open after reload")
        check(pg.eval_on_selector("select[aria-label=Speed]", "s => s.value") == "1.5", "speed is remembered")
        check(pg.eval_on_selector("select[aria-label=Voice]", "s => s.value") == "test-gb", "voice is remembered")
        check(pg.eval_on_selector(".ll-mode", "s => s.value") == "explain", "mode is remembered")
        pg.evaluate("window.__ttsMs = 50; window.__spoken.length = 0"); pg.click(".ll-play"); pg.wait_for_timeout(400)
        s = spoken(pg)
        check(s and s[0]["text"].startswith("Start with the simplest definition"), f"Explain mode reads the Explain script: {s[0]['text'][:50] if s else None!r}")
        check(s and s[0]["rate"] == 1.5 and s[0]["voice"] == "test-gb", "saved speed and voice are applied")
        pg.select_option(".ll-mode", "revision"); pg.wait_for_timeout(400)
        check(spoken(pg)[-1]["text"].startswith("Quick revision") or any(x["text"].startswith("Quick revision") for x in spoken(pg)), "switching to Quick revision mid-play continues in the new mode")
        # cleanup on navigation
        pg.evaluate("window.__ttsMs = 200"); pg.click(".ll-play") if pg.get_attribute(".ll-play", "aria-label") != "Pause" else None
        pg.evaluate("location.hash = '#/concepts/pca'"); pg.wait_for_selector("#ch-what"); pg.wait_for_timeout(600)
        s = spoken(pg)
        check(all("what-is-ml" in x["hash"] for x in s), "navigating away stops narration of the old lesson")
        check(pg.locator(".ll-bar").count() == 1 and pg.locator(".lesson-nav .ll-open").count() == 1, "exactly one player after navigation")
        check(pg.eval_on_selector(".ll-mode", "s => s.value") == "read", "lesson without scripts falls back to Read aloud")
        check(pg.eval_on_selector(".ll-mode option[value=explain]", "o => o.disabled"), "Explain is disabled where no script exists")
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

        # ---- 3. dark + mobile screenshots ----------------------------------------------------------------------
        if a.shots:
            for name, kw in [("listen_desktop_dark", {"color_scheme": "dark"}), ("listen_mobile", {"viewport": {"width": 390, "height": 800}})]:
                ctx, pg = new(**kw)
                goto(pg, "concepts/what-is-ml"); pg.click(".ll-open")
                pg.click(".ll-btn[aria-label='Listening settings']")
                pg.evaluate("window.__ttsMs = 100000"); pg.click(".ll-play"); pg.wait_for_timeout(800)
                pg.screenshot(path=str(pathlib.Path(a.shots) / f"{name}.png"))
                ctx.close()

        # ---- 4. unsupported browser ----------------------------------------------------------------------------
        print("3. Browser without the Web Speech API")
        ctx, pg = new(NO_TTS)
        goto(pg, "concepts/what-is-ml"); pg.click(".ll-open")
        check(pg.is_disabled(".ll-play"), "play is disabled")
        check("does not provide" in pg.inner_text(".ll-msg"), "an explanation is shown")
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
