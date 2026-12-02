import { el, html, loadJSON } from '../lib/ui.js';

let cache;
export async function loadDiagnosticStudy() {
  if (!cache) cache = loadJSON('data/diagnostics/cohort.json');
  return cache;
}

export function diagnosticStudyCard(main, study, question) {
  const n = study.patients.length;
  const sites = new Set(study.patients.map((p) => p.site)).size;
  const card = el('div', { class: 'study-card' });
  card.append(
    el('div', { class: 'study-k' }, 'Shared synthetic diagnostic study'),
    html(`<b>${n} patients</b> across ${sites} sites · development, locked-validation and external cohorts · known truth with planted prevalence, age, input and site shifts`, 'div', 'study-v'),
    html(question, 'div', 'study-q'),
  );
  main.append(card);
  return card;
}

export const pct = (x, digits = 0) => `${(100 * x).toFixed(digits)}%`;
