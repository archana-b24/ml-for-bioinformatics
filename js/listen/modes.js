// Listen & Learn: the three narration modes. Each mode turns a rendered lesson into the same shape:
//   [{ key, label, el, segments() → [{ el, text }] }]   one entry per chapter of the lesson arc
// so the player (player.js) never needs to know where the words came from.
//
//   read      Read Aloud: walks the lesson's own DOM (works for every lesson, no extra files).
//   explain   Explain: a teaching script that follows the lesson arc, stored in narration/<dir>/<id>.json.
//   revision  Quick Revision: a condensed, high-yield summary, stored in the same file.
// Scripted modes may also have recorded audio (narration/<dir>/<id>.<mode>.mp3, made by scripts/build_narration_audio.py);
// narration/index.json lists which lessons have scripts, which have audio, and the paragraph timings in the audio.
import { speakable, sentence } from './speech.js';
import { ARC } from '../lib/lesson.js';

export const MODES = [
  ['read', 'Read aloud'],
  ['explain', 'Explain'],
  ['revision', 'Quick revision'],
];

// ---------------------------------------------------------------------------------------------------------------
// Read Aloud: lesson DOM → segments
// ---------------------------------------------------------------------------------------------------------------
// Never read: interactive widgets, charts, code, live number readouts, navigation, the player itself.
const SKIP = 'svg, canvas, script, style, button, input, select, textarea, label.control, .controls, .fig-body, .code-box, pre, '
  + '.legend, .stats, .lesson-nav, .pager, .tooltip, .ll-bar, [aria-hidden="true"], [hidden], .rung-n, .kicker';
const BLOCK = new Set(['P', 'DIV', 'SECTION', 'UL', 'OL', 'LI', 'TABLE', 'DETAILS', 'SUMMARY', 'H1', 'H2', 'H3', 'H4', 'H5',
  'FIGURE', 'FIGCAPTION', 'BLOCKQUOTE', 'NAV', 'DL', 'DT', 'DD', 'PRE', 'HR', 'TR', 'THEAD', 'TBODY']);
const MAX_TABLE_ROWS = 12;

/** Spoken text of an inline fragment: sub/superscript tags become words, skipped widgets are dropped. */
function textOf(node) {
  // preformatted blocks (worked calculations) keep one statement per line: read each line as a sentence, '·' as times
  const pre = node.nodeType === 1 && node.isConnected && /^pre/.test(getComputedStyle(node).whiteSpace);
  const c = node.cloneNode(true);
  if (c.querySelectorAll) {
    c.querySelectorAll(SKIP).forEach((n) => n.remove());
    c.querySelectorAll('sub').forEach((n) => n.replaceWith(' ' + n.textContent + ' '));
    c.querySelectorAll('sup').forEach((n) => {
      const t = n.textContent.trim();
      n.replaceWith(t === '2' ? ' squared ' : ` to the power ${t.replace(/^[−-]/, 'minus ')} `);
    });
    c.querySelectorAll('br, li').forEach((n) => n.after(' '));
  }
  const t = pre ? c.textContent.split(/\n+/).map((l) => sentence(l.trim())).join(' ') : c.textContent;
  return speakable(t, { math: pre });
}

const isBlock = (n) => n.nodeType === 1 && BLOCK.has(n.tagName);
const add = (out, el, text) => { const t = sentence((text || '').trim()); if (t && /\w/.test(t)) out.push({ el, text: t }); };

function readTable(table, out) {
  const heads = [...table.querySelectorAll('thead th')].map((th) => textOf(th));
  const rows = [...table.querySelectorAll('tbody tr')];
  // long or mostly-numeric data tables are not useful read cell by cell
  const cells = rows.flatMap((tr) => [...tr.children].map((td) => td.textContent.trim()));
  const numeric = cells.filter((c) => /^[−-]?[\d.,]+\s*%?$/.test(c)).length / Math.max(1, cells.length);
  if (rows.length > MAX_TABLE_ROWS || (rows.length > 6 && numeric > 0.4)) { add(out, table, `A table with ${rows.length} rows is shown on screen`); return; }
  if (heads.some(Boolean)) add(out, table, 'Table: ' + heads.filter(Boolean).join(', '));
  rows.forEach((tr) => {
    const cells = [...tr.children].map((td) => textOf(td));
    const parts = cells.map((c, i) => (i === 0 || !heads[i] ? c : `${heads[i]}: ${c}`)).filter((c) => c && !/:\s*$/.test(c));
    add(out, tr, parts.map((p) => p.replace(/[.;]$/, '')).join('; '));
  });
}

function collect(node, out) {
  if (node.nodeType !== 1 || node.matches(SKIP)) return;
  if (node.tagName === 'TABLE') { readTable(node, out); return; }
  if (node.classList.contains('ch-num')) { add(out, node, 'Section ' + textOf(node)); return; }
  if (node.matches('.rung-b > h3')) {
    const n = node.closest('.rung')?.querySelector('.rung-n')?.textContent.trim();
    add(out, node, (n ? `Step ${n}: ` : '') + textOf(node)); return;
  }
  if (node.matches('.figure > .fig-title')) { add(out, node, 'Figure: ' + textOf(node)); return; }
  if (node.matches('.callout > .lbl, .ex-tag, .w-k')) { add(out, node, textOf(node)); return; }
  if (node.tagName === 'DETAILS') {
    // a self-check question is read with its answer; other collapsed panels (data peeks) only by their title
    const sum = node.querySelector(':scope > summary');
    const quiz = node.classList.contains('quiz');
    if (sum) add(out, sum, quiz ? textOf(sum).replace(/^Check yourself\s*/i, 'Check yourself: ') : textOf(sum) + (node.open ? '' : '. Shown on screen'));
    const rest = [...node.children].filter((c) => c !== sum);
    if (rest.length && (quiz || node.open)) { if (quiz) add(out, node, 'Answer'); rest.forEach((c) => collect(c, out)); }
    return;
  }
  if (![...node.childNodes].some(isBlock)) { add(out, node, textOf(node)); return; }
  // mixed content: inline runs become their own segments, block children are walked
  let run = document.createElement('span');
  const flush = () => { if (run.childNodes.length) add(out, node, textOf(run)); run = document.createElement('span'); };
  [...node.childNodes].forEach((c) => {
    if (isBlock(c)) { flush(); collect(c, out); } else if (c.nodeType === 3 || (c.nodeType === 1 && !c.matches(SKIP))) run.append(c.cloneNode(true));
  });
  flush();
}

function readAloud(main) {
  const sections = [...main.querySelectorAll(':scope > section.chapter')];
  if (!sections.length) return [];
  // the title, lede and study card above chapter 1 are read as its introduction
  const intro = [];
  for (const n of main.children) { if (n === sections[0]) break; intro.push(n); }
  return sections.map((sec, i) => {
    const key = sec.id.replace(/^ch-/, '');
    const label = (sec.querySelector('.ch-num')?.textContent || '').replace(/^\s*\d+\s*·\s*/, '') || arcLabel(key);
    return {
      key, label, el: sec,
      segments: () => {
        const out = [];
        if (i === 0) intro.forEach((n) => collect(n, out));
        collect(sec, out);
        return out;
      },
    };
  });
}

// ---------------------------------------------------------------------------------------------------------------
// Explain / Quick Revision: scripted narration
// ---------------------------------------------------------------------------------------------------------------
const arcLabel = (key) => (ARC.find(([k]) => k === key) || [key, key])[1];

let indexP = null;
/** narration/index.json (one request per visit; a missing or broken file just means "no scripts"). */
export function narrationIndex() {
  if (!indexP) indexP = fetch('narration/index.json').then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
  return indexP;
}

/** Scripted modes available for a lesson: e.g. ['explain', 'revision']. */
export async function scriptedModes(dir, id) {
  const e = (await narrationIndex())[`${dir}/${id}`];
  return e ? Object.keys(e.modes || {}) : [];
}

const scripts = new Map();
const loadScript = (dir, id) => {
  const k = `${dir}/${id}`;
  if (!scripts.has(k)) scripts.set(k, fetch(`narration/${k}.json`).then((r) => (r.ok ? r.json() : null)).catch(() => null));
  return scripts.get(k);
};

/** "step 3" → the third rung of the chapter; anything else is a CSS selector inside the chapter. */
function resolveAt(sec, at) {
  if (!at || sec === document.querySelector('#main')) return null;
  const m = /^step\s+(\d+)$/i.exec(at);
  if (m) return sec.querySelectorAll('.rung')[+m[1] - 1] || null;
  try { return sec.querySelector(at); } catch (e) { return null; }
}

function scripted(main, script, audio) {
  // script = { what: [paragraph, …], why: […], … } in arc order; a paragraph is a string or { say, at }
  return Object.entries(script).map(([key, paras], ci) => {
    const sec = main.querySelector('#ch-' + key) || main;
    const list = Array.isArray(paras) ? paras : [paras];
    const times = audio && audio.chapters && audio.chapters[ci] && audio.chapters[ci].key === key ? audio.chapters[ci].paras : null;
    return {
      key, label: arcLabel(key), el: sec,
      segments: () => list.map((p, j) => {
        const say = typeof p === 'string' ? p : p.say;
        const seg = { el: resolveAt(sec, p && p.at) || sec, text: sentence(speakable(say)) };
        if (times && times[j]) [seg.t0, seg.t1] = times[j];
        return seg;
      }),
    };
  });
}

/** Chapters for a mode, or [] if this lesson has no narration for it. For recorded modes, the array carries
 *  `.audio` (the MP3 path) and each segment carries its start / end time in seconds. */
export async function chaptersFor(mode, main, dir, id) {
  if (mode === 'read') return readAloud(main);
  const entry = (await narrationIndex())[`${dir}/${id}`];
  const m = entry && entry.modes && entry.modes[mode];
  if (!m) return [];
  const s = await loadScript(dir, id);
  if (!s || !s[mode]) return [];
  const chs = scripted(main, s[mode], m.audio ? m : null);
  if (m.audio && chs.every((c) => c.segments().every((g) => g.t0 != null))) chs.audio = m.audio;
  return chs;
}
