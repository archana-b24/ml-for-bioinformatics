import { el } from './lib/ui.js';

const MODE_KEY = 'mlatlas-interview-mode';
const STATE_KEY = 'mlatlas-interview-state';

function readState() {
  try { return JSON.parse(localStorage.getItem(STATE_KEY) || '{}'); }
  catch (error) { return {}; }
}
function writeState(state) {
  try { localStorage.setItem(STATE_KEY, JSON.stringify(state)); }
  catch (error) { /* Browser storage can be disabled. */ }
}
export function interviewEnabled() {
  const query = new URLSearchParams(location.search).get('interview');
  if (query === '1') return true;
  if (query === '0') return false;
  try { return localStorage.getItem(MODE_KEY) === '1'; }
  catch (error) { return false; }
}
export function setInterviewEnabled(enabled) {
  try { localStorage.setItem(MODE_KEY, enabled ? '1' : '0'); }
  catch (error) { /* Browser storage can be disabled. */ }
}
export function reviewQueue(items) {
  const state = readState();
  const priority = (item) => {
    const review = state[item.id] || {};
    const incorrect = review.correct === false ? -20 : 0;
    return incorrect + (review.confidence || 0) * 2 + (review.reviewed || 0) / 1e12;
  };
  return [...items].sort((a, b) => priority(a) - priority(b));
}

export function mountInterview(main, item) {
  if (!interviewEnabled() || !item) return;
  const state = readState();
  const saved = state[item.id] || {};
  const panel = el('section', { class: 'interview-panel', 'aria-label': 'Interview mode' });
  const answer = el('textarea', { rows: '5', placeholder: 'Explain aloud first, then capture your answer here...', 'aria-label': 'Your interview answer' });
  const clock = el('b', {}, '15:00');
  const started = Date.now();
  answer.value = saved.answer || '';
  const tags = (item.section + ' ' + item.title).toLowerCase().split(/[^a-z]+/).filter((x) => x.length > 4).slice(0, 4);

  panel.append(
    el('div', { class: 'interview-head' }, el('span', { class: 'pill yes' }, 'Interview mode'), el('span', {}, 'Time remaining: '), clock),
    el('h2', {}, item.title),
    el('p', { class: 'interview-prompt' }, 'Define the method, derive its key calculation, state its assumptions, and explain how you would use it in a ctDNA diagnostic study. Then diagnose one realistic failure mode.'),
    el('div', { class: 'interview-tags' }, tags.map((tag) => el('span', { class: 'tag' }, tag))),
    answer,
  );
  panel.append(el('div', { class: 'interview-reveals' },
    el('details', {}, el('summary', {}, 'Hint'), el('p', {}, `Begin with the estimand and denominator. Page question: ${item.blurb}`)),
    el('details', {}, el('summary', {}, 'Formula / structure'), el('p', {}, 'Write the data-generating assumptions, hand-checkable calculation, and independent unit before choosing software.')),
    el('details', {}, el('summary', {}, 'Worked-answer checklist'), el('p', {}, 'Definition -> intended use -> arithmetic/model -> assumptions -> uncertainty -> validation decision -> correction.')),
    el('details', {}, el('summary', {}, 'Follow-ups'), el('p', {}, 'What changes at another site? Which evidence must remain untouched? What would make you stop or redesign?')),
  ));

  const confidence = el('select', { 'aria-label': 'Confidence' }, [1, 2, 3, 4, 5].map((x) => el('option', { value: String(x) }, String(x))));
  confidence.value = String(saved.confidence || 3);
  const correct = el('select', { 'aria-label': 'Correctness' },
    el('option', { value: 'unknown' }, 'Not scored'), el('option', { value: 'yes' }, 'Correct'), el('option', { value: 'no' }, 'Needs review'));
  correct.value = saved.correct === true ? 'yes' : (saved.correct === false ? 'no' : 'unknown');
  const save = el('button', { class: 'btn primary', type: 'button' }, 'Save review');
  save.onclick = () => {
    let scored = null;
    if (correct.value !== 'unknown') scored = correct.value === 'yes';
    state[item.id] = { answer: answer.value, confidence: Number(confidence.value), correct: scored, reviewed: Date.now() };
    writeState(state); save.textContent = 'Saved';
    setTimeout(() => { save.textContent = 'Save review'; }, 900);
  };
  panel.append(el('div', { class: 'interview-score' }, el('label', {}, 'Confidence 1-5 ', confidence), el('label', {}, 'Self-score ', correct), save));
  main.prepend(panel);

  const timer = setInterval(() => {
    if (!panel.isConnected) { clearInterval(timer); return; }
    const left = Math.max(0, 900 - Math.floor((Date.now() - started) / 1000));
    clock.textContent = `${Math.floor(left / 60)}:${String(left % 60).padStart(2, '0')}`;
    if (!left) clearInterval(timer);
  }, 1000);
}
