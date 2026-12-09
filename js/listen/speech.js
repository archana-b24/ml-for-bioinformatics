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
// Speaker: one utterance at a time, so pause / resume / seeking never depend on the browser's own (buggy) queue
// ---------------------------------------------------------------------------------------------------------------
export class Speaker {
  /** handlers: onChunk(i) when chunk i starts, onDone() when the list ends, onError(message). */
  constructor(handlers) {
    this.h = handlers;
    this.gen = 0;        // bumps on every play/stop, so late events from cancelled utterances are ignored
    this.current = null; // keep a reference: Chrome can garbage-collect an utterance and never fire its onend
  }

  /** Speak chunks[start..]. opts = { voice, rate }. */
  play(chunks, start, opts) {
    const gen = ++this.gen;
    speechSynthesis.cancel();
    // Safari / Chrome can drop a speak() issued in the same tick as cancel()
    setTimeout(() => { if (gen === this.gen) this._say(chunks, start, opts, gen); }, 60);
  }

  _say(chunks, i, opts, gen) {
    if (gen !== this.gen) return;
    if (i >= chunks.length) { this.current = null; this.h.onDone(); return; }
    const u = new SpeechSynthesisUtterance(chunks[i]);
    if (opts.voice) { u.voice = opts.voice; u.lang = opts.voice.lang; } else u.lang = document.documentElement.lang || 'en';
    u.rate = opts.rate || 1;
    let started = false;
    u.onstart = () => { started = true; if (gen === this.gen) this.h.onChunk(i); };
    u.onend = () => { started = true; if (gen === this.gen) this._say(chunks, i + 1, opts, gen); };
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
    // some engines (e.g. Linux without a speech backend) neither speak nor report an error: give up after a while
    setTimeout(() => {
      if (gen === this.gen && this.current === u && !started && !speechSynthesis.speaking) {
        this.gen++; this.current = null; this.h.onError('No speech was produced.');
      }
    }, 8000);
    if (speechSynthesis.paused) speechSynthesis.resume(); // Chrome can be left paused by an earlier page
  }

  stop() {
    this.gen++;
    this.current = null;
    if (supported()) speechSynthesis.cancel();
  }
}
