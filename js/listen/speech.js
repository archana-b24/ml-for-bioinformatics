// Listen & Learn: the speech layer. Two parts:
//   speakable(text)  turns lesson text (Greek letters, sub/superscripts, ×, ≥, →, …) into words a voice reads well.
//   Speaker          plays a list of short text chunks through the browser's Web Speech API, one utterance at a time.
// No network, no API key: the voices are the ones installed in the reader's browser / operating system.

export const supported = () => typeof window !== 'undefined' && 'speechSynthesis' in window && 'SpeechSynthesisUtterance' in window;

// ---------------------------------------------------------------------------------------------------------------
// Text normalisation for speech
// ---------------------------------------------------------------------------------------------------------------
const GREEK = {
  α: 'alpha', β: 'beta', γ: 'gamma', δ: 'delta', ε: 'epsilon', ζ: 'zeta', η: 'eta', θ: 'theta', ι: 'iota', κ: 'kappa',
  λ: 'lambda', μ: 'mu', ν: 'nu', ξ: 'xi', π: 'pi', ρ: 'rho', σ: 'sigma', ς: 'sigma', τ: 'tau', υ: 'upsilon', φ: 'phi',
  χ: 'chi', ψ: 'psi', ω: 'omega', Γ: 'Gamma', Δ: 'Delta', Θ: 'Theta', Λ: 'Lambda', Π: 'Pi', Φ: 'Phi', Ψ: 'Psi', Ω: 'Omega',
};
const SUP = { '⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4', '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9', '⁻': 'minus ', '⁺': 'plus ', 'ⁿ': 'n', 'ᵀ': 'T' };
const SUB = { '₀': '0', '₁': '1', '₂': '2', '₃': '3', '₄': '4', '₅': '5', '₆': '6', '₇': '7', '₈': '8', '₉': '9', 'ᵢ': 'i', 'ⱼ': 'j', 'ₖ': 'k', 'ₒ': 'o', 'ₙ': 'n', 'ₜ': 't' };
const SYMBOLS = [
  ['×', ' times '], ['÷', ' divided by '], ['±', ' plus or minus '], ['≈', ' approximately '], ['≥', ' at least '], ['≤', ' at most '],
  ['≠', ' not equal to '], ['≫', ' much greater than '], ['≪', ' much less than '], ['∝', ' proportional to '], ['√', ' square root of '],
  ['Σ', ' the sum of '], ['∑', ' the sum of '], ['∂', ' partial '], ['∇', ' gradient of '], ['∞', ' infinity '], ['‖', ' norm '],
  ['′', ' prime '], ['°', ' degrees '], ['µ', 'micro'], ['…', '... '], ['←', ' from '], ['↓', ' '], ['↑', ' '], ['↖', ' '],
  ['✓', ' yes '], ['✗', ' no '], ['⚠', ' Warning: '], ['▸', ' '], ['▶', ' '], ['①', ' (1) '], ['②', ' (2) '], ['③', ' (3) '], ['④', ' (4) '],
  ['“', '"'], ['”', '"'], ['’', "'"],
];
const ABBREV = [
  [/\be\.g\.,?/g, 'for example,'], [/\bi\.e\.,?/g, 'that is,'], [/\bvs\.?(?=\s)/g, 'versus'], [/\betc\./g, 'et cetera.'],
  [/\bcf\./g, 'compare'], [/\bapprox\./g, 'approximately'], [/\bFig\./g, 'Figure'],
];
const isMathToken = (t) => [...t].length <= 3 || /[\d()]/.test(t);

/** Lesson text → words that read well aloud. Safe to call on plain prose (it leaves ordinary words alone). */
export function speakable(input, { math = false } = {}) {
  let s = String(input || '').normalize('NFC');
  // absolute values: |z| → "the absolute value of z"
  s = s.replace(/\|([^|\s][^|]{0,14})\|/g, ' absolute $1 ');
  // accents used as maths marks: ŷ, ȳ, x̄, σ̂, π̂, x̃
  s = s.replace(/ŷ/g, 'y hat').replace(/ȳ/g, 'y bar');
  s = s.replace(/(\S)̂/g, '$1 hat').replace(/(\S)̃/g, '$1 tilde').replace(/(\S)̄/g, '$1 bar');
  // super- and subscripts (before Greek, so "π̂₀" → "pi hat 0")
  s = s.replace(/[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺ⁿᵀ]+/g, (m) => (m === '²' ? ' squared ' : m === '³' ? ' cubed ' : m === 'ᵀ' ? ' transpose ' : ' to the power ' + [...m].map((c) => SUP[c]).join('') + ' '));
  s = s.replace(/[₀₁₂₃₄₅₆₇₈₉ᵢⱼₖₒₙₜ]+/g, (m) => ' ' + [...m].map((c) => SUB[c]).join(' ') + ' ');
  // a slash between short symbolic tokens is a ratio ("∂L/∂z", "TP/(TP+FN)", "λ2/λ1"); between words it means "or"
  for (let k = 0; k < 3 && s.includes('/'); k++) { // repeat for chains such as "a / b / c"
    s = s.replace(/(\S+?)\s*\/\s*(\S+)/g, (m, a, b) => {
      if (/^https?:|^#/.test(a)) return m;
      return isMathToken(a.replace(/[^\p{L}\d()]/gu, '')) && isMathToken(b.replace(/[^\p{L}\d()]/gu, '')) ? `${a} over ${b}` : `${a} or ${b}`;
    });
  }
  // Greek letters, attached to a word ("IFN-γ") or alone ("λ")
  s = s.replace(/[α-ωΓΔΘΛΠΦΨΩ]/g, (c) => (GREEK[c] ? ' ' + GREEK[c] + ' ' : c)).replace(/(\w)-\s+(?=[a-zA-Z])/g, '$1 ');
  // arrows: "λ → 0" reads "goes to"; "examples → rule" reads "then"
  s = s.replace(/\s*→\s*(?=[\d−\-∞])/g, ' goes to ').replace(/\s*→\s*/g, ', then ');
  // dashes and minus signs
  s = s.replace(/(\d)\s*–\s*(\d)/g, '$1 to $2').replace(/\b([A-Z])–([A-Z])\b/g, '$1 to $2').replace(/\s*[–—]\s*/g, ', ');
  for (const [a, b] of SYMBOLS) s = s.split(a).join(b);
  s = s.replace(/(^|[\s(=,:])[−-]\s*(?=[\d.])/g, '$1minus ').replace(/(^|[\s(=,:])−\s*(?=[a-zA-Z])/g, '$1minus ').replace(/−/g, ' minus ');
  for (const [re, b] of ABBREV) s = s.replace(re, b);
  // middle dot: "a·b" is a product, " · " is a separator
  s = s.replace(/(\S)·(\S)/g, '$1 times $2').replace(/\s*·\s*/g, math ? ' times ' : ', ');
  s = s.replace(/\s+\+\s+/g, ' plus ');
  // plain ASCII maths
  s = s.replace(/\s*<=\s*/g, ' at most ').replace(/\s*>=\s*/g, ' at least ');
  s = s.replace(/\s+<\s+/g, ' less than ').replace(/\s+>\s+/g, ' greater than ').replace(/\s+=\s+/g, ' equals ');
  s = s.replace(/(\w)\s*\^\s*(\w+)/g, '$1 to the power $2').replace(/(\w)\s*\*\s*(\w)/g, '$1 times $2');
  return s.replace(/\s+([,.;:!?])/g, '$1').replace(/,\s*,/g, ',').replace(/\s+/g, ' ').trim();
}

/** Make sure a block of text ends with a sentence pause. */
export const sentence = (t) => (t && !/[.!?:;]["')\]]?$/.test(t) ? t + '.' : t);

/** Split text into utterance-sized chunks (sentences, merged up to ~200 characters; long sentences split at commas).
 *  Short utterances avoid Chrome's cut-off on long ones and give fine-grained pause / resume / highlighting. */
export function chunk(text, max = 200) {
  const parts = text.replace(/([.!?;:])\s+(?=["'(\[]?[A-Z0-9])/g, '$1\u0000').split('\u0000'); // (no lookbehind: older Safari)
  const out = [];
  const push = (p) => {
    if (p.length <= max) { out.push(p); return; }
    let rest = p;
    while (rest.length > max) {
      let cut = rest.lastIndexOf(', ', max);
      if (cut < max / 3) cut = rest.lastIndexOf(' ', max);
      if (cut < max / 3) cut = max;
      out.push(rest.slice(0, cut + 1).trim()); rest = rest.slice(cut + 1).trim();
    }
    if (rest) out.push(rest);
  };
  let buf = '';
  for (const p of parts.map((x) => x.trim()).filter(Boolean)) {
    if (buf && (buf + ' ' + p).length > max) { push(buf); buf = p; } else buf = buf ? buf + ' ' + p : p;
  }
  if (buf) push(buf);
  return out;
}

// ---------------------------------------------------------------------------------------------------------------
// Voices
// ---------------------------------------------------------------------------------------------------------------
/** Installed voices. Chrome fills the list asynchronously, so wait briefly for `voiceschanged`. */
export function loadVoices(timeout = 1500) {
  if (!supported()) return Promise.resolve([]);
  const now = speechSynthesis.getVoices();
  if (now.length) return Promise.resolve(now);
  return new Promise((resolve) => {
    const done = () => { speechSynthesis.removeEventListener('voiceschanged', done); clearTimeout(t); resolve(speechSynthesis.getVoices()); };
    const t = setTimeout(done, timeout);
    speechSynthesis.addEventListener('voiceschanged', done);
  });
}

/** The voice to use: the saved one if still installed, else the browser default for the page language, else any English voice. */
export function pickVoice(voices, uri) {
  if (!voices.length) return null;
  const lang = (document.documentElement.lang || 'en').toLowerCase();
  return voices.find((v) => v.voiceURI === uri)
    || voices.find((v) => v.default && v.lang.toLowerCase().startsWith(lang))
    || voices.find((v) => v.lang.toLowerCase().startsWith(lang + '-'))
    || voices.find((v) => v.lang.toLowerCase().startsWith('en'))
    || voices[0];
}

// ---------------------------------------------------------------------------------------------------------------
// Engines. Both play a lesson-wide list of items and report through the same handlers:
//   onChunk(i)    item i started          proceed(i) → false to halt before item i (chapter boundary, no auto-advance)
//   onHalt(i)     halted before item i     onDone()   reached the end          onError(message)
// ---------------------------------------------------------------------------------------------------------------

/** Browser text-to-speech, one utterance at a time, so pause / resume / seeking never depend on the browser's own
 *  (buggy) queue. Items: { text, gapBefore (ms) }. */
export class Speaker {
  constructor(handlers) {
    this.h = handlers;
    this.gen = 0;        // bumps on every play/stop, so late events from cancelled utterances are ignored
    this.current = null; // keep a reference: Chrome can garbage-collect an utterance and never fire its onend
  }

  /** Speak items[start..]. opts = { voice, rate }. */
  play(items, start, opts) {
    const gen = ++this.gen;
    speechSynthesis.cancel();
    // Safari / Chrome can drop a speak() issued in the same tick as cancel()
    setTimeout(() => { if (gen === this.gen) this._say(items, start, opts, gen, true); }, 60);
  }

  setRate() { /* applied by the player restarting the current sentence */ }

  _say(items, i, opts, gen, first = false) {
    if (gen !== this.gen) return;
    if (i >= items.length) { this.current = null; this.h.onDone(); return; }
    if (!first && this.h.proceed && !this.h.proceed(i)) { this.gen++; this.current = null; this.h.onHalt(i); return; }
    if (!first && items[i].gapBefore) {
      this.h.onChunk(i); // move the highlight now; speak after the pause
      this.current = null;
      setTimeout(() => this._utter(items, i, opts, gen), items[i].gapBefore);
      return;
    }
    this._utter(items, i, opts, gen);
  }

  _utter(items, i, opts, gen) {
    if (gen !== this.gen) return;
    const u = new SpeechSynthesisUtterance(items[i].text);
    if (opts.voice) { u.voice = opts.voice; u.lang = opts.voice.lang; } else u.lang = document.documentElement.lang || 'en';
    u.rate = opts.rate || 1;
    let started = false;
    u.onstart = () => { started = true; if (gen === this.gen) this.h.onChunk(i); };
    u.onend = () => { started = true; if (gen === this.gen) this._say(items, i + 1, opts, gen); };
    u.onerror = (e) => {
      if (gen !== this.gen || e.error === 'interrupted' || e.error === 'canceled') return;
      this.gen++; this.current = null;
      this.h.onError(e.error === 'not-allowed'
        ? 'The browser blocked speech until the page is clicked. Press play again.'
        : `Speech stopped (${e.error || 'unknown error'}). Try another voice in the settings.`);
    };
    this.current = u;
    this.h.onChunk(i); // some engines fire onstart late or never; highlight immediately
    speechSynthesis.speak(u);
    if (speechSynthesis.paused) speechSynthesis.resume(); // Chrome can be left paused by an earlier page
    // some engines (e.g. Linux without a speech backend) neither speak nor report an error: give up after a while
    setTimeout(() => {
      if (gen === this.gen && this.current === u && !started && !speechSynthesis.speaking) {
        this.gen++; this.current = null; this.h.onError('No speech was produced.');
      }
    }, 8000);
  }

  stop() {
    this.gen++;
    this.current = null;
    if (supported()) speechSynthesis.cancel();
  }

  destroy() { this.stop(); }
}

/** Recorded narration: one MP3 per lesson and mode. Items: { t0, t1 } in seconds (the pauses between chapters are
 *  recorded in the file, so playback continues with the screen locked). Pausing is exact. */
export class AudioTrack {
  constructor(handlers) {
    this.h = handlers;
    this.a = new Audio();
    this.a.preload = 'auto';
    this.items = []; this.idx = -1; this.from = 0; this.active = false;
    this.a.addEventListener('timeupdate', () => this.tick());
    this.a.addEventListener('ended', () => { if (this.active) { this.active = false; this.h.onDone(); } });
    this.a.addEventListener('error', () => { if (this.active) { this.active = false; this.h.onError('The recorded narration could not be loaded. Check the connection and press play again.'); } });
  }

  play(items, start, opts, src) {
    this.items = items; this.from = start; this.idx = -1; this.active = true;
    if (!this.a.src.endsWith(src)) this.a.src = src;
    this.a.playbackRate = opts.rate || 1;
    const go = () => {
      if (!this.active) return;
      this.a.currentTime = items[start].t0;
      this.a.playbackRate = opts.rate || 1;
      this.a.play().catch((e) => { if (this.active && e.name !== 'AbortError') { this.active = false; this.h.onError('Playback was blocked by the browser. Press play again.'); } });
    };
    if (this.a.readyState >= 1) go(); else this.a.addEventListener('loadedmetadata', go, { once: true });
    this.h.onChunk(start);
  }

  tick() {
    if (!this.active) return;
    const t = this.a.currentTime;
    let i = this.idx < 0 ? this.from : this.idx;
    while (i + 1 < this.items.length && this.items[i + 1].t0 <= t + 0.05) i++;
    if (i !== this.idx) {
      if (i > this.from && this.h.proceed && !this.h.proceed(i)) {
        this.active = false; this.a.pause(); this.a.currentTime = this.items[i].t0; this.h.onHalt(i); return;
      }
      this.idx = i;
      if (i !== this.from || this.idx === this.from) this.h.onChunk(i);
    }
    if (this.h.onTime) this.h.onTime(t);
  }

  setRate(r) { this.a.playbackRate = r; }
  get time() { return this.a.currentTime; }
  stop() { this.active = false; this.a.pause(); }
  destroy() { this.stop(); this.a.removeAttribute('src'); this.a.load(); }
}
