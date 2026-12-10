// Listen & Learn: the audio player shown on every lesson page.
// The router (js/app.js) calls mountListen() after a lesson renders and unmountListen() before the next route,
// so no lesson file contains any narration code. The player adds a "Listen" button to the lesson's chapter strip
// (js/lib/lesson.js lessonNav) and a bar fixed to the bottom of the window.
//
// Playback model: a lesson is one flat list of items. Each item belongs to a chapter and a highlighted element:
//   Read aloud / scripts without audio → sentence-sized utterances for the browser voice (speech.js Speaker),
//                                        with a pause before each new chapter;
//   recorded scripts                   → paragraphs with start / end times in one MP3 (speech.js AudioTrack),
//                                        whose chapter pauses are part of the recording.
// Position = item index; chapters are index ranges, so previous / next chapter is a jump to a range start.
import { el } from '../lib/ui.js';
import { ARC } from '../lib/lesson.js';
import { supported, loadVoices, pickVoice, Speaker, AudioTrack, chunk } from './speech.js';
import { MODES, chaptersFor, scriptedModes } from './modes.js';

const KEY = 'mlatlas-listen';
const RATES = [0.75, 1, 1.25, 1.5, 1.75, 2];
const CHAPTER_GAP_MS = 3000; // pause between chapters (the recorded audio has the same pause built in)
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
    this.available = ['read'];
    this.mode = 'read';
    this.status = 'idle'; // idle | playing | paused
    this.chapters = []; this.items = []; this.chStart = []; this.pos = 0; this.audioSrc = null; this.builtMode = null;
    this.voices = []; this.voice = null;
    const handlers = {
      onChunk: (i) => this.onChunk(i),
      proceed: (i) => prefs.autoChapters || this.items[i].ch === this.items[i - 1].ch,
      onHalt: (i) => this.onHalt(i),
      onDone: () => this.onDone(),
      onTime: (t) => this.onTime(t),
      onError: (m) => {
        this.status = 'idle';
        this.message(this.audioSrc || this.voices.length ? m : 'No text-to-speech voices are available in this browser. Install a system voice (on Linux: speech-dispatcher with espeak-ng), or use Chrome, Edge or Safari.');
        this.render();
      },
    };
    this.speaker = supported() ? new Speaker(handlers) : null;
    this.track = new AudioTrack(handlers);
    this.build();
    if (this.speaker) this.initVoices();
    const autoplay = autoplayNext; autoplayNext = false;
    if (prefs.open || autoplay) this.open(false);
    // which scripted modes this lesson has (narration/index.json), then restore the saved mode
    this.ready = scriptedModes(ctx.dir, ctx.id).then((modes) => {
      if (this !== active) return false;
      this.available = ['read', ...modes];
      [...this.modeSel.options].forEach((o) => {
        const ok = this.available.includes(o.value);
        o.disabled = !ok;
        o.textContent = MODES.find(([m]) => m === o.value)[1] + (ok ? '' : ' (not yet available)');
      });
      this.mode = this.available.includes(prefs.mode) ? prefs.mode : 'read';
      this.modeSel.value = this.mode;
      return this.prepare();
    }).then(() => {
      if (this !== active) return;
      this.render();
      if (autoplay) this.play();
    });
  }

  get canPlay() { return !!(this.speaker || this.audioSrc); }
  get engine() { return this.audioSrc ? this.track : this.speaker; }
  get ch() { return this.items.length ? this.items[Math.min(this.pos, this.items.length - 1)].ch : 0; }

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
      MODES.map(([m, label]) => el('option', { value: m, disabled: m !== 'read', selected: m === 'read' }, label)));
    this.modeSel.onchange = () => this.setMode(this.modeSel.value);

    this.voiceSel = el('select', { 'aria-label': 'Voice' }, el('option', { value: '' }, 'Loading voices…'));
    this.voiceSel.onchange = () => { prefs.voice = this.voiceSel.value; savePrefs(); this.voice = pickVoice(this.voices, prefs.voice); this.restartSentence(); };
    this.voiceNote = el('span', { class: 'll-note', hidden: true }, 'Recorded narration (natural voice)');
    this.rateSel = el('select', { 'aria-label': 'Speed' }, RATES.map((r) => el('option', { value: r, selected: r === +prefs.rate }, r + '×')));
    this.rateSel.onchange = () => {
      prefs.rate = +this.rateSel.value; savePrefs();
      if (this.audioSrc) this.track.setRate(prefs.rate); else this.restartSentence();
    };
    const check = (key, label) => {
      const c = el('input', { type: 'checkbox', checked: !!prefs[key] });
      c.onchange = () => { prefs[key] = c.checked; savePrefs(); };
      return el('label', { class: 'll-check' }, c, label);
    };
    this.voiceField = el('label', { class: 'll-field' }, 'Voice', this.voiceSel);
    this.settings = el('div', { class: 'll-settings', id: 'll-settings', hidden: true },
      this.voiceField, this.voiceNote,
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
    if (active && this !== active) return;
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
    const n = this.chapters.length, ch = this.ch;
    this.playBtn.disabled = !this.canPlay;
    this.prevBtn.disabled = !this.canPlay || !n || ch <= 0;
    this.nextBtn.disabled = !this.canPlay || !n || ch >= n - 1;
    this.stopBtn.disabled = this.status === 'idle';
    this.gearBtn.disabled = !this.canPlay;
    this.modeSel.disabled = !this.canPlay && this.available.length < 2;
    this.voiceField.hidden = !!this.audioSrc; this.voiceNote.hidden = !this.audioSrc;
    const c = this.chapters[ch];
    const modeLabel = MODES.find(([m]) => m === this.mode)[1] + (this.audioSrc ? ' (recorded)' : '');
    this.now.textContent = c ? `${modeLabel} · ${ch + 1}/${n} ${c.label}` : `${modeLabel} · ${this.ctx.title || 'this lesson'}`;
    if (!this.audioSrc || this.status === 'idle') this.setProgress(this.status === 'idle' ? 0 : this.itemFraction());
    if (!this.canPlay) this.message('Listening needs the Web Speech API, which this browser does not provide. Current versions of Chrome, Edge, Safari and Firefox support it.');
  }

  itemFraction() {
    const a = this.chStart[this.ch] || 0, b = this.chStart[this.ch + 1] ?? this.items.length;
    return b > a ? (this.pos - a + 1) / (b - a) : 0;
  }

  setProgress(f) { this.progress.style.width = `${Math.round(100 * Math.max(0, Math.min(1, f)))}%`; }

  // ---------------------------------------------------------------- building the item list
  /** (Re)build chapters and the flat item list for the current mode. Returns false if there is nothing to play. */
  async prepare() {
    const chs = await chaptersFor(this.mode, this.main, this.ctx.dir, this.ctx.id);
    if (this !== active) return false;
    this.chapters = chs; this.audioSrc = chs.audio || null; this.builtMode = this.mode;
    this.items = []; this.chStart = [];
    chs.forEach((c, ci) => {
      this.chStart[ci] = this.items.length;
      c.segments().forEach((s) => {
        if (this.audioSrc) { this.items.push({ ch: ci, el: s.el, text: s.text, t0: s.t0, t1: s.t1 }); return; }
        chunk(s.text).forEach((text) => this.items.push({ ch: ci, el: s.el, text, gapBefore: 0 }));
      });
      if (ci > 0 && this.items[this.chStart[ci]]) this.items[this.chStart[ci]].gapBefore = CHAPTER_GAP_MS;
    });
    this.pos = Math.min(this.pos, Math.max(0, this.items.length - 1));
    if (!this.items.length) this.message('No narration was found for this lesson.');
    return this.items.length > 0;
  }

  // ---------------------------------------------------------------- playback
  playFrom(pos) {
    if (!this.canPlay || !this.items.length) return;
    this.message('');
    this.status = 'playing';
    this.pos = pos;
    if (this.audioSrc) { this.track.play(this.items, pos, { rate: +prefs.rate }, this.audioSrc); this.mediaSession(); }
    else this.speaker.play(this.items, pos, { voice: this.voice, rate: +prefs.rate });
    this.render();
  }

  async play() {
    if (!this.canPlay) return;
    if (this.status === 'paused') { this.playFrom(this.pos); return; }
    // a fresh start re-reads the page, so captions changed by the interactive figures are read as shown
    if (this.mode === 'read' || this.builtMode !== this.mode || !this.items.length) { if (!(await this.prepare())) { this.render(); return; } }
    this.playFrom(0);
  }

  pause() {
    if (this.status !== 'playing') return;
    this.engine.stop();
    this.status = 'paused';
    this.render();
  }

  stop() {
    if (this.speaker) this.speaker.stop();
    this.track.stop();
    this.status = 'idle'; this.pos = 0;
    this.clearHighlight();
    this.render();
  }

  async skip(d) {
    if (!this.items.length && !(await this.prepare())) return;
    const target = this.ch + d;
    if (target < 0 || target >= this.chapters.length) return;
    const pos = this.chStart[target];
    if (this.status === 'playing') { this.playFrom(pos); return; }
    // paused or idle: move the cue point and wait for play
    if (this.engine) this.engine.stop();
    this.pos = pos; this.status = 'paused';
    this.highlight(pos, true);
    this.render();
  }

  restartSentence() { if (this.status === 'playing' && !this.audioSrc) this.playFrom(this.pos); }

  async setMode(m) {
    if (!this.available.includes(m)) return;
    const key = this.chapters[this.ch] && this.chapters[this.ch].key;
    const was = this.status;
    if (this.engine) this.engine.stop();
    this.mode = m; prefs.mode = m; savePrefs();
    this.clearHighlight();
    this.pos = 0;
    const ok = await this.prepare();
    if (!ok || was === 'idle') { this.status = 'idle'; this.render(); return; }
    const ci = Math.max(0, this.chapters.findIndex((c) => c.key === key));
    if (was === 'playing') this.playFrom(this.chStart[ci]);
    else { this.pos = this.chStart[ci]; this.status = 'paused'; this.highlight(this.pos, true); this.render(); }
  }

  onChunk(i) {
    this.pos = i;
    this.highlight(i);
    this.render();
  }

  onTime(t) {
    if (!this.audioSrc) return;
    const a = this.items[this.chStart[this.ch]], z = this.items[(this.chStart[this.ch + 1] ?? this.items.length) - 1];
    if (a && z) this.setProgress((t - a.t0) / Math.max(0.1, z.t1 - a.t0));
  }

  onHalt(i) {
    this.pos = i; this.status = 'paused';
    this.highlight(i, true);
    this.message('End of the chapter. Press play to continue, or turn on "Continue through chapters" in the settings.');
    this.render();
  }

  onDone() {
    if (this !== active) return;
    if (prefs.autoLesson && this.ctx.next) { autoplayNext = true; location.hash = this.ctx.next; return; }
    this.stop();
    this.message('End of the lesson.');
  }

  mediaSession() {
    if (!('mediaSession' in navigator)) return;
    try {
      const ms = navigator.mediaSession;
      if (window.MediaMetadata) ms.metadata = new MediaMetadata({ title: this.ctx.title || 'Lesson', artist: 'ML Visual Atlas', album: MODES.find(([m]) => m === this.mode)[1] });
      ms.setActionHandler('play', () => this.play());
      ms.setActionHandler('pause', () => this.pause());
      ms.setActionHandler('stop', () => this.stop());
      ms.setActionHandler('previoustrack', () => this.skip(-1));
      ms.setActionHandler('nexttrack', () => this.skip(1));
    } catch (e) { /* older browsers: some actions unsupported */ }
  }

  // ---------------------------------------------------------------- highlighting
  highlight(i, top = false) {
    const it = this.items[i];
    if (!it) return;
    if (it.ch !== this.hlCh) this.highlightChapter(it.ch);
    if (it.el !== this.curSeg) {
      if (this.curSeg) this.curSeg.classList.remove('ll-current');
      this.curSeg = it.el;
      const chEl = this.chapters[it.ch].el;
      if (it.el && it.el !== chEl) { it.el.classList.add('ll-current'); this.scrollTo(it.el); } else this.scrollTo(chEl, true);
    } else if (top) this.scrollTo(this.chapters[it.ch].el, true);
  }

  highlightChapter(ci) {
    this.main.querySelectorAll('.ll-chapter').forEach((n) => n.classList.remove('ll-chapter'));
    this.nav.querySelectorAll('[aria-current="step"]').forEach((n) => n.removeAttribute('aria-current'));
    this.hlCh = ci;
    const c = this.chapters[ci];
    if (!c) return;
    if (c.el !== this.main) c.el.classList.add('ll-chapter');
    const idx = ARC.findIndex(([k]) => k === c.key);
    const btn = idx >= 0 ? this.nav.querySelectorAll('button:not(.ll-open)')[idx] : null;
    if (btn) { btn.setAttribute('aria-current', 'step'); btn.scrollIntoView({ block: 'nearest', inline: 'nearest' }); }
  }

  clearHighlight() {
    this.main.querySelectorAll('.ll-chapter, .ll-current').forEach((n) => n.classList.remove('ll-chapter', 'll-current'));
    this.nav.querySelectorAll('[aria-current="step"]').forEach((n) => n.removeAttribute('aria-current'));
    this.curSeg = null; this.hlCh = null;
  }

  scrollTo(node, top = false) {
    if (!prefs.follow || !node || !node.isConnected) return;
    const r = node.getBoundingClientRect();
    const barH = this.bar.hidden ? 0 : this.bar.offsetHeight;
    const visTop = 120, visBottom = window.innerHeight - barH - 16;
    if (!top && r.top >= visTop && r.bottom <= visBottom) return;
    if (top && r.top >= visTop && r.top <= visBottom - 80) return;
    const y = window.scrollY + r.top - (top || r.height > visBottom - visTop ? visTop : (visTop + visBottom - r.height) / 2);
    window.scrollTo({ top: Math.max(0, y), behavior: 'smooth' });
  }

  destroy() {
    if (this.speaker) this.speaker.destroy();
    this.track.destroy();
    if (this.onVoices) speechSynthesis.removeEventListener('voiceschanged', this.onVoices);
    if ('mediaSession' in navigator) { try { ['play', 'pause', 'stop', 'previoustrack', 'nexttrack'].forEach((a) => navigator.mediaSession.setActionHandler(a, null)); navigator.mediaSession.metadata = null; } catch (e) { /* ignore */ } }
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

/** Stop narration and remove the player. Called by the router before every route change. */
export function unmountListen() {
  if (active) { const p = active; active = null; p.destroy(); }
  else if (supported()) speechSynthesis.cancel();
}
