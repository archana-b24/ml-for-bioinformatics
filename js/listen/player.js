// Listen & Learn: the audio player shown on every lesson page.
// The router (js/app.js) calls mountListen() after a lesson renders and unmountListen() before the next route,
// so no lesson file contains any narration code. The player adds a "Listen" button to the lesson's chapter strip
// (js/lib/lesson.js lessonNav) and a bar fixed to the bottom of the window.
//
// Playback model: a lesson is a list of chapters (modes.js); a chapter is a list of segments (a paragraph, a table
// row, a heading …) and each segment is split into short utterances (speech.js chunk). Position = (chapter, chunk),
// so pause / resume / voice and speed changes restart at the current sentence, on every browser.
import { el } from '../lib/ui.js';
import { ARC } from '../lib/lesson.js';
import { supported, loadVoices, pickVoice, Speaker, chunk } from './speech.js';
import { MODES, chaptersFor, scriptedModes } from './modes.js';

const KEY = 'mlatlas-listen';
const RATES = [0.75, 1, 1.25, 1.5, 1.75, 2];
const DEFAULTS = { open: false, mode: 'read', voice: '', rate: 1, autoChapters: true, autoLesson: false, follow: true };

function loadPrefs() {
  let p = {};
  try { p = JSON.parse(localStorage.getItem(KEY) || '{}') || {}; } catch (e) { /* storage blocked or corrupt */ }
  p = { ...DEFAULTS, ...p };
  if (!RATES.includes(+p.rate)) p.rate = 1;
  if (!MODES.some(([m]) => m === p.mode)) p.mode = 'read';
  return p;
}
const prefs = loadPrefs();
const savePrefs = () => { try { localStorage.setItem(KEY, JSON.stringify(prefs)); } catch (e) { /* ignore */ } };

const ICON = {
  listen: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 14v-2a8 8 0 0 1 16 0v2"/><rect x="3" y="14" width="4" height="6" rx="1.5"/><rect x="17" y="14" width="4" height="6" rx="1.5"/></svg>',
  play: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 5l12 7-12 7z" class="fill"/></svg>',
  pause: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="5" width="4" height="14" class="fill"/><rect x="14" y="5" width="4" height="14" class="fill"/></svg>',
  stop: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="1" class="fill"/></svg>',
  prev: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M18 6l-9 6 9 6z" class="fill"/><path d="M6 6v12"/></svg>',
  next: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l9 6-9 6z" class="fill"/><path d="M18 6v12"/></svg>',
  gear: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h10M18 7h2M4 17h4M12 17h8"/><circle cx="16" cy="7" r="2"/><circle cx="10" cy="17" r="2"/></svg>',
  close: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>',
};
const iconBtn = (name, label, extra = {}) => el('button', { type: 'button', class: 'll-btn', 'aria-label': label, title: label, html: ICON[name], ...extra });

let active = null;        // the player on the current page
let autoplayNext = false; // set when "continue to next lesson" navigates, consumed by the next mount

// Chrome keeps speaking queued utterances after a reload or tab close unless cancelled.
if (typeof window !== 'undefined') window.addEventListener('pagehide', () => { if (supported()) speechSynthesis.cancel(); });

class Player {
  constructor(main, ctx) {
    this.main = main; this.ctx = ctx;
    this.nav = main.querySelector('.lesson-nav');
    this.available = ['read', ...scriptedModes(ctx.dir, ctx.id)];
    this.mode = this.available.includes(prefs.mode) ? prefs.mode : 'read';
    this.status = 'idle'; // idle | playing | paused
    this.chapters = []; this.chaptersMode = null;
    this.ch = 0; this.chunks = []; this.pos = 0;
    this.voices = []; this.voice = null;
    this.speaker = supported() ? new Speaker({
      onChunk: (i) => this.onChunk(i),
      onDone: () => this.onChapterEnd(),
      onError: (m) => {
        this.status = 'idle';
        this.message(this.voices.length ? m : 'No text-to-speech voices are available in this browser. Install a system voice (on Linux: speech-dispatcher with espeak-ng), or use Chrome, Edge or Safari.');
        this.render();
      },
    }) : null;
    this.build();
    if (this.speaker) this.initVoices();
    if (prefs.open || autoplayNext) this.open(false);
    if (autoplayNext && this.speaker) this.startChapter(0);
    else if (this.speaker) this.ensureChapters().then(() => this.render()); // chapter count for the status line
    autoplayNext = false;
  }

  // ---------------------------------------------------------------- DOM
  build() {
    this.openBtn = el('button', { type: 'button', class: 'll-open', 'aria-expanded': 'false', 'aria-controls': 'll-bar', title: 'Listen to this lesson', html: ICON.listen + '<span>Listen</span>' });
    this.openBtn.onclick = () => (this.bar.hidden ? this.open(true) : this.close());
    this.nav.append(this.openBtn);

    this.playBtn = iconBtn('play', 'Play', { class: 'll-btn ll-play' });
    this.prevBtn = iconBtn('prev', 'Previous chapter');
    this.nextBtn = iconBtn('next', 'Next chapter');
    this.stopBtn = iconBtn('stop', 'Stop');
    this.gearBtn = iconBtn('gear', 'Listening settings', { 'aria-expanded': 'false', 'aria-controls': 'll-settings' });
    const closeBtn = iconBtn('close', 'Close player');
    this.playBtn.onclick = () => (this.status === 'playing' ? this.pause() : this.play());
    this.stopBtn.onclick = () => this.stop();
    this.prevBtn.onclick = () => this.skip(-1);
    this.nextBtn.onclick = () => this.skip(1);
    this.gearBtn.onclick = () => { const h = !this.settings.hidden; this.settings.hidden = h; this.gearBtn.setAttribute('aria-expanded', String(!h)); };
    closeBtn.onclick = () => this.close();

    this.now = el('div', { class: 'll-now' });
    this.progress = el('i');
    const status = el('div', { class: 'll-status' }, this.now, el('div', { class: 'll-prog', 'aria-hidden': 'true' }, this.progress));

    this.modeSel = el('select', { class: 'll-mode', 'aria-label': 'Narration mode' },
      MODES.map(([m, label]) => el('option', { value: m, disabled: !this.available.includes(m), selected: m === this.mode },
        this.available.includes(m) ? label : `${label} (not yet available)`)));
    this.modeSel.onchange = () => this.setMode(this.modeSel.value);

    this.voiceSel = el('select', { 'aria-label': 'Voice' }, el('option', { value: '' }, 'Loading voices…'));
    this.voiceSel.onchange = () => { prefs.voice = this.voiceSel.value; savePrefs(); this.voice = pickVoice(this.voices, prefs.voice); this.restartSentence(); };
    this.rateSel = el('select', { 'aria-label': 'Speed' }, RATES.map((r) => el('option', { value: r, selected: r === +prefs.rate }, r + '×')));
    this.rateSel.onchange = () => { prefs.rate = +this.rateSel.value; savePrefs(); this.restartSentence(); };
    const check = (key, label) => {
      const c = el('input', { type: 'checkbox', checked: !!prefs[key] });
      c.onchange = () => { prefs[key] = c.checked; savePrefs(); };
      return el('label', { class: 'll-check' }, c, label);
    };
    this.settings = el('div', { class: 'll-settings', id: 'll-settings', hidden: true },
      el('label', { class: 'll-field' }, 'Voice', this.voiceSel),
      el('label', { class: 'll-field' }, 'Speed', this.rateSel),
      check('autoChapters', 'Continue through chapters'),
      check('autoLesson', 'Continue to the next lesson'),
      check('follow', 'Scroll to follow the narration'));
    this.msg = el('div', { class: 'll-msg', role: 'status', hidden: true });

    this.bar = el('div', { class: 'll-bar', id: 'll-bar', role: 'region', 'aria-label': 'Listen and learn player', hidden: true },
      el('div', { class: 'll-row' },
        el('div', { class: 'll-transport' }, this.prevBtn, this.playBtn, this.nextBtn, this.stopBtn),
        status, this.modeSel, this.gearBtn, closeBtn),
      this.settings, this.msg);
    document.body.append(this.bar);

    if (!this.speaker) {
      [this.playBtn, this.prevBtn, this.nextBtn, this.stopBtn, this.modeSel, this.gearBtn].forEach((b) => { b.disabled = true; });
      this.message('Listening needs the Web Speech API, which this browser does not provide. Current versions of Chrome, Edge, Safari and Firefox support it.');
    }
    this.render();
  }

  async initVoices() {
    const fill = () => {
      this.voices = speechSynthesis.getVoices().slice();
      const lang = (document.documentElement.lang || 'en').slice(0, 2).toLowerCase();
      const rank = (v) => (v.lang.toLowerCase().startsWith(lang) ? 0 : 1);
      this.voices.sort((a, b) => rank(a) - rank(b) || a.lang.localeCompare(b.lang) || a.name.localeCompare(b.name));
      this.voice = pickVoice(this.voices, prefs.voice);
      this.voiceSel.innerHTML = '';
      if (!this.voices.length) { this.voiceSel.append(el('option', { value: '' }, 'Browser default')); return; }
      this.voices.forEach((v) => this.voiceSel.append(el('option', { value: v.voiceURI, selected: v === this.voice }, `${v.name} (${v.lang})${v.localService ? '' : ' · online'}`)));
    };
    await loadVoices();
    if (this !== active && active) return;
    fill();
    this.onVoices = fill;
    speechSynthesis.addEventListener('voiceschanged', fill);
  }

  open(focus) {
    this.bar.hidden = false;
    document.body.classList.add('ll-has-bar');
    this.openBtn.setAttribute('aria-expanded', 'true');
    if (!prefs.open) { prefs.open = true; savePrefs(); }
    if (focus) this.playBtn.focus({ preventScroll: true });
  }

  close() {
    this.stop();
    this.bar.hidden = true;
    document.body.classList.remove('ll-has-bar');
    this.openBtn.setAttribute('aria-expanded', 'false');
    prefs.open = false; savePrefs();
    this.openBtn.focus({ preventScroll: true });
  }

  message(text) { this.msg.textContent = text || ''; this.msg.hidden = !text; }

  render() {
    const playing = this.status === 'playing';
    this.playBtn.innerHTML = playing ? ICON.pause : ICON.play;
    const label = playing ? 'Pause' : this.status === 'paused' ? 'Resume' : 'Play';
    this.playBtn.setAttribute('aria-label', label); this.playBtn.title = label;
    this.openBtn.classList.toggle('on', playing);
    const n = this.chapters.length;
    if (this.speaker) {
      this.prevBtn.disabled = !n || this.ch <= 0;
      this.nextBtn.disabled = !n || this.ch >= n - 1;
      this.stopBtn.disabled = this.status === 'idle';
    }
    const c = this.chapters[this.ch];
    const modeLabel = MODES.find(([m]) => m === this.mode)[1];
    this.now.textContent = c ? `${modeLabel} · ${this.ch + 1}/${n} ${c.label}` : `${modeLabel} · ${this.ctx.title || 'this lesson'}`;
    this.progress.style.width = this.chunks.length ? `${Math.round((100 * (this.status === 'idle' ? 0 : this.pos + 1)) / this.chunks.length)}%` : '0%';
  }

  // ---------------------------------------------------------------- playback
  async ensureChapters() {
    if (this.chaptersMode === this.mode && this.chapters.length) return true;
    this.chapters = await chaptersFor(this.mode, this.main, this.ctx.dir, this.ctx.id);
    this.chaptersMode = this.mode;
    if (this !== active) return false;
    if (!this.chapters.length) { this.message('No narration was found for this lesson.'); this.render(); return false; }
    return true;
  }

  /** Build the utterance list for chapter i and highlight it, without speaking. */
  async cue(i) {
    if (!(await this.ensureChapters())) return false;
    this.ch = Math.max(0, Math.min(i, this.chapters.length - 1));
    const segs = this.chapters[this.ch].segments();
    this.segEls = segs.map((s) => s.el);
    this.chunks = segs.flatMap((s, k) => chunk(s.text).map((text) => ({ text, seg: k })));
    this.pos = 0;
    this.highlightChapter();
    return true;
  }

  async startChapter(i) {
    if (!(await this.cue(i))) return;
    if (!this.chunks.length) { this.onChapterEnd(); return; }
    this.speakFrom(0);
  }

  speakFrom(pos) {
    if (!this.speaker) return;
    this.message('');
    this.status = 'playing';
    this.pos = pos;
    this.speaker.play(this.chunks.map((c) => c.text), pos, { voice: this.voice, rate: +prefs.rate });
    this.render();
  }

  play() {
    if (!this.speaker) return;
    if (this.status === 'paused' && this.chunks.length) this.speakFrom(this.pos);
    else this.startChapter(this.status === 'idle' ? 0 : this.ch);
  }

  pause() {
    if (this.status !== 'playing') return;
    this.speaker.stop();
    this.status = 'paused';
    this.render();
  }

  stop() {
    if (this.speaker) this.speaker.stop();
    this.status = 'idle'; this.pos = 0;
    this.clearHighlight();
    this.render();
  }

  async skip(d) {
    const target = this.ch + d;
    if (target < 0 || (this.chapters.length && target >= this.chapters.length)) return;
    if (this.status === 'playing') { this.startChapter(target); return; }
    // paused or idle: move the cue point and wait for play
    this.speaker.stop();
    if (await this.cue(target)) { this.status = 'paused'; this.scrollTo(this.chapters[this.ch].el, true); }
    this.render();
  }

  restartSentence() { if (this.status === 'playing') this.speakFrom(this.pos); }

  async setMode(m) {
    if (!this.available.includes(m)) return;
    const key = this.chapters[this.ch]?.key;
    const was = this.status;
    this.speaker.stop();
    this.mode = m; prefs.mode = m; savePrefs();
    this.chapters = []; this.chunks = []; this.pos = 0;
    this.clearHighlight();
    const ok = await this.ensureChapters();
    if (was === 'idle' || !ok) { this.status = 'idle'; this.render(); return; }
    const i = Math.max(0, this.chapters.findIndex((c) => c.key === key));
    if (was === 'playing') this.startChapter(i);
    else { await this.cue(i); this.status = 'paused'; this.render(); }
  }

  onChunk(i) {
    this.pos = i;
    const segEl = this.segEls[this.chunks[i].seg];
    if (segEl !== this.curSeg) {
      if (this.curSeg) this.curSeg.classList.remove('ll-current');
      this.curSeg = segEl;
      if (segEl && segEl !== this.chapters[this.ch].el) { segEl.classList.add('ll-current'); this.scrollTo(segEl); }
    }
    this.render();
  }

  onChapterEnd() {
    if (this !== active) return;
    const last = this.ch >= this.chapters.length - 1;
    if (!last && prefs.autoChapters) { this.startChapter(this.ch + 1); return; }
    if (last && prefs.autoLesson && this.ctx.next) { autoplayNext = true; location.hash = this.ctx.next; return; }
    this.stop();
    this.message(last ? 'End of the lesson.' : 'End of the chapter. Press play to continue, or turn on "Continue through chapters" in the settings.');
    if (!last) { this.cue(this.ch + 1).then((ok) => { if (ok) { this.status = 'paused'; this.render(); } }); }
  }

  // ---------------------------------------------------------------- highlighting
  highlightChapter() {
    this.clearHighlight();
    const c = this.chapters[this.ch];
    c.el.classList.add('ll-chapter');
    const idx = ARC.findIndex(([k]) => k === c.key);
    const btn = idx >= 0 ? this.nav.querySelectorAll('button:not(.ll-open)')[idx] : null;
    if (btn) { btn.setAttribute('aria-current', 'step'); btn.scrollIntoView({ block: 'nearest', inline: 'nearest' }); }
    if (this.mode !== 'read') this.scrollTo(c.el, true);
  }

  clearHighlight() {
    this.main.querySelectorAll('.ll-chapter, .ll-current').forEach((n) => n.classList.remove('ll-chapter', 'll-current'));
    this.nav.querySelectorAll('[aria-current="step"]').forEach((n) => n.removeAttribute('aria-current'));
    this.curSeg = null;
  }

  scrollTo(node, top = false) {
    if (!prefs.follow || !node || !node.isConnected) return;
    const r = node.getBoundingClientRect();
    const barH = this.bar.hidden ? 0 : this.bar.offsetHeight;
    const visTop = 120, visBottom = window.innerHeight - barH - 16;
    if (!top && r.top >= visTop && r.bottom <= visBottom) return;
    const y = window.scrollY + r.top - (top || r.height > visBottom - visTop ? visTop : (visTop + visBottom - r.height) / 2);
    window.scrollTo({ top: Math.max(0, y), behavior: 'smooth' });
  }

  destroy() {
    if (this.speaker) this.speaker.stop();
    if (this.onVoices) speechSynthesis.removeEventListener('voiceschanged', this.onVoices);
    this.bar.remove();
    this.openBtn.remove();
    document.body.classList.remove('ll-has-bar');
  }
}

/** Add the player to a rendered lesson. ctx = { dir, id, title, next } (next = hash of the following lesson, or null). */
export function mountListen(main, ctx) {
  unmountListen();
  if (!main.querySelector('.lesson-nav') || !main.querySelector('section.chapter')) { autoplayNext = false; return null; }
  active = new Player(main, ctx);
  return active;
}

/** Stop speech and remove the player. Called by the router before every route change. */
export function unmountListen() {
  if (active) { const p = active; active = null; p.destroy(); }
  else if (supported()) speechSynthesis.cancel();
}
