import { header, figure, slider, stats, seeAlso, el } from '../lib/ui.js';
import { frame, cat, css, ink, ink2 } from '../lib/plot.js';
import { lessonNav, chapter, prose, rung, worked, quiz, cards, table, code, recap } from '../lib/lesson.js';
import { loadDiagnosticStudy, diagnosticStudyCard, pct } from './_shared.js';
const d3 = window.d3;

const posterior = (prev, sens, spec) => (sens * prev) / (sens * prev + (1 - spec) * (1 - prev));
const negativePredictiveValue = (prev, sens, spec) => (spec * (1 - prev)) / (spec * (1 - prev) + (1 - sens) * prev);
const fmtN = (x) => Math.round(x).toLocaleString();

export default async function render(main) {
  const study = await loadDiagnosticStudy();
  header(main, 'Conditional probability and Bayes',
    'A test result reverses the question being asked. <b>Sensitivity asks about results among people with disease; positive predictive value asks about disease among people with a positive result.</b> Bayes\' theorem connects the two through prevalence.');
  lessonNav(main);
  diagnosticStudyCard(main, study, '<b>Question for this page:</b> if a methylation-based ctDNA test is positive, what is the probability that the patient truly has cancer—and why does the answer change between populations?');

  let ch = chapter(main, 'what', 'What is conditional probability?', 'A probability restricted to cases where another fact is already known. Reversing the condition usually changes the answer.');
  prose(ch, `<p><b>P(A | B)</b> reads “the probability of A given B.” The vertical bar means that only cases satisfying B remain in the denominator.</p><p>For a diagnostic test, two similar-looking probabilities answer different questions:</p>`);
  table(ch, [
    { q: 'P(positive | cancer)', n: 'Among patients who truly have cancer, what fraction test positive?', name: '<b>Sensitivity</b>' },
    { q: 'P(cancer | positive)', n: 'Among patients whose test is positive, what fraction truly have cancer?', name: '<b>Positive predictive value (PPV)</b>' },
  ], [['q', 'Probability'], ['n', 'Question'], ['name', 'Name']]);
  worked(ch, 'The denominator changes the meaning', `<p>Suppose 100 of 1,000 patients have cancer. A 90%-sensitive test finds 90 of them. If 45 patients without cancer also test positive:</p><div class="calc">sensitivity = 90 / 100 = 90%<br>PPV = 90 / (90 + 45) = 66.7%</div><p>The same 90 true positives appear in both calculations, but the denominators are 100 and 135.</p>`);

  ch = chapter(main, 'why', 'Why do we need Bayes’ theorem?', 'Test performance measured in one direction does not directly answer the clinical question in the other direction.');
  prose(ch, `<p>Developers can measure sensitivity and specificity in a validation set. A clinician usually wants the probability that a patient has disease after seeing a result. That probability also depends on how common disease was <i>before</i> testing—the <b>pre-test probability</b> or prevalence.</p>`);
  const fWhy = figure(ch, 'The same test in two populations', 'Both populations use 90% sensitivity and 95% specificity. Only prevalence changes. Bars show positive results expected per 10,000 people.');
  const W = frame(fWhy.body, { width: 820, height: 330, x: [0, 2], y: [0, 2400], xLabel: '', yLabel: 'positive results per 10,000' });
  const pops = [{ label: 'Referral clinic', sub: '20% prevalence', prev: 0.20 }, { label: 'Screening population', sub: '1% prevalence', prev: 0.01 }];
  const stacks = [];
  pops.forEach((p, i) => {
    const tp = 10000 * p.prev * 0.90, fp = 10000 * (1 - p.prev) * 0.05;
    stacks.push({ i, y0: 0, y1: tp, c: cat(1) }, { i, y0: tp, y1: tp + fp, c: cat(3) });
  });
  W.layer('bars').selectAll('rect').data(stacks).join('rect')
    .attr('x', (d) => W.x(d.i + 0.25)).attr('width', W.x(0.75) - W.x(0.25))
    .attr('y', (d) => W.y(d.y1)).attr('height', (d) => W.y(d.y0) - W.y(d.y1))
    .attr('fill', (d) => d.c).attr('stroke', css('--surface'));
  const labels = W.layer('labels');
  pops.forEach((p, i) => {
    labels.append('text').attr('x', W.x(i + 0.5)).attr('y', W.h + 34).attr('text-anchor', 'middle').attr('fill', ink2()).attr('font-size', 12).text(p.label);
    labels.append('text').attr('x', W.x(i + 0.5)).attr('y', W.h + 50).attr('text-anchor', 'middle').attr('fill', ink2()).attr('font-size', 12).text(p.sub);
    const total = 10000 * (p.prev * 0.90 + (1 - p.prev) * 0.05);
    labels.append('text').attr('x', W.x(i + 0.5)).attr('y', W.y(total) - 10).attr('text-anchor', 'middle').attr('fill', ink()).attr('font-weight', 700).text(`PPV ${pct(posterior(p.prev, 0.90, 0.95), 1)}`);
  });
  fWhy.body.append(el('div', { class: 'legend' }, el('span', {}, el('i', { style: `background:${cat(1)}` }), ' true positives'), el('span', {}, el('i', { style: `background:${cat(3)}` }), ' false positives')));
  prose(ch, '<p>At 20% prevalence, most positive results are true positives. At 1% prevalence, the 5% false-positive rate is applied to a much larger group without cancer. The assay did not change; the population did.</p>');
  quiz(ch, 'If prevalence falls but sensitivity and specificity stay fixed, which metric must change?', '<p><b>PPV changes.</b> Sensitivity and specificity condition on disease state. PPV conditions on the observed result and therefore depends on the population mixture.</p>');

  ch = chapter(main, 'where', 'Where is it used?', 'Anywhere evidence updates an existing probability.');
  cards(ch, [
    { tag: 'Diagnostics', title: 'Predictive values', body: 'Translate sensitivity and specificity into the meaning of a result for the intended-use population.' },
    { tag: 'MRD', title: 'Risk after surgery', body: 'A positive ctDNA result updates recurrence risk. Pre-test risk differs by stage, treatment, timing and tumor type.' },
    { tag: 'Variant calling', title: 'Is the signal real?', body: 'Prior variant probability combines with depth, allele count, strand support and background error.' },
    { tag: 'Methylation', title: 'Which tissue produced it?', body: 'A methylation pattern updates prior probabilities over tissue sources; cohort composition affects the answer.' },
    { tag: 'Quality control', title: 'Is this a run failure?', body: 'Input mass, instrument history and observed QC evidence successively update failure probability.' },
    { tag: 'Validation', title: 'Will PPV transport?', body: 'A case-enriched cohort can estimate sensitivity and specificity, but its raw PPV may not represent clinical use.' },
  ]);

  ch = chapter(main, 'how', 'How it works', 'Four steps: define the condition, count natural frequencies, apply Bayes, then stress-test assumptions.');
  let rb = rung(ch, 1, 'Write the direction before calculating', `<p>Let C mean cancer and + mean a positive test.</p><div class="calc">sensitivity = P(+ | C)<br>specificity = P(− | not C)<br>PPV = P(C | +)<br>NPV = P(not C | −)</div><p>The event after the bar defines the denominator.</p>`);
  quiz(rb, 'What is the false-positive rate in probability notation?', '<p><b>P(+ | not C) = 1 − specificity.</b> It is not 1 − PPV.</p>');

  rb = rung(ch, 2, 'Turn probabilities into natural frequencies', '<p>Choose a population of 10,000. Natural frequencies make every denominator visible and are often safer than beginning with a memorized formula.</p>');
  const fLab = figure(rb, 'Diagnostic probability workbench', 'Move prevalence and test characteristics. Counts are expected natural frequencies per 10,000 people.');
  let prev = 0.08, sens = 0.90, spec = 0.95;
  slider(fLab.controls, { label: 'prevalence', min: 0.001, max: 0.50, step: 0.001, value: prev, fmt: (v) => pct(v, 1), onInput: (v) => { prev = v; paintLab(); } });
  slider(fLab.controls, { label: 'sensitivity', min: 0.50, max: 0.999, step: 0.001, value: sens, fmt: (v) => pct(v, 1), onInput: (v) => { sens = v; paintLab(); } });
  slider(fLab.controls, { label: 'specificity', min: 0.50, max: 0.999, step: 0.001, value: spec, fmt: (v) => pct(v, 1), onInput: (v) => { spec = v; paintLab(); } });
  const labStats = stats(fLab.root);
  const grid = el('div', { class: 'fig-row' }), pos = el('div', { class: 'card' }), neg = el('div', { class: 'card' });
  grid.append(pos, neg); fLab.body.append(grid);
  function paintLab() {
    const d = 10000 * prev, h = 10000 - d, tp = d * sens, fn = d - tp, tn = h * spec, fp = h - tn;
    pos.innerHTML = `<div class="ex-tag">Positive results</div><div class="ex-t">${fmtN(tp + fp)} total</div><div class="ex-b"><b>${fmtN(tp)}</b> true positives<br><b>${fmtN(fp)}</b> false positives<br><br>PPV = <b>${pct(tp / (tp + fp), 1)}</b></div>`;
    neg.innerHTML = `<div class="ex-tag">Negative results</div><div class="ex-t">${fmtN(tn + fn)} total</div><div class="ex-b"><b>${fmtN(tn)}</b> true negatives<br><b>${fmtN(fn)}</b> false negatives<br><br>NPV = <b>${pct(tn / (tn + fn), 1)}</b></div>`;
    labStats.set({ 'have cancer': fmtN(d), 'do not have cancer': fmtN(h), PPV: pct(tp / (tp + fp), 1), NPV: pct(tn / (tn + fn), 1) });
  }
  paintLab();
  table(rb, [
    { t: 'Lower prevalence', s: 'PPV falls; NPV rises', m: 'Fewer true positives compete with false positives' },
    { t: 'Higher sensitivity', s: 'More true positives, fewer false negatives', m: 'Usually raises both predictive values' },
    { t: 'Higher specificity', s: 'Fewer false positives', m: 'Often the strongest lever on PPV in rare disease' },
  ], [['t', 'Change'], ['s', 'What changes'], ['m', 'Why']]);

  rb = rung(ch, 3, 'Apply Bayes’ theorem', `<div class="calc">P(C | +) = P(+ | C) P(C) / P(+)<br><br>P(+) = P(+ | C)P(C) + P(+ | not C)P(not C)<br><br>PPV = sensitivity × prevalence / [sensitivity × prevalence + (1 − specificity) × (1 − prevalence)]</div>`);
  worked(rb, 'Use the external cohort’s intended prevalence', `<p>With prevalence 8%, sensitivity 90%, and specificity 95%:</p><div class="calc">PPV = (0.90 × 0.08) / [(0.90 × 0.08) + (0.05 × 0.92)]<br>= 0.072 / 0.118 = <b>${pct(posterior(0.08, 0.90, 0.95), 1)}</b></div><p>The corresponding NPV is <b>${pct(negativePredictiveValue(0.08, 0.90, 0.95), 1)}</b>.</p>`);

  rb = rung(ch, 4, 'Stress-test transportability', '<p>A posterior is only as transportable as its inputs. Change the population, threshold, specimen process or disease spectrum and at least one input may change.</p>');
  table(rb, [
    { a: 'Prevalence differs', c: 'Recalculate PPV/NPV for intended use and report a plausible range' },
    { a: 'Stage mix differs', c: 'Estimate sensitivity by stage and standardize to the target population' },
    { a: 'Threshold tuned on validation data', c: 'Evaluate the locked threshold on untouched data' },
    { a: 'Repeated samples per patient', c: 'Specify sample- and patient-level estimands; do not assume independence' },
    { a: 'Imperfect reference diagnosis', c: 'Use PPA/NPA language and sensitivity analyses' },
  ], [['a', 'Threat'], ['c', 'Required response']]);

  ch = chapter(main, 'pitfalls', 'Pitfalls', 'Most errors come from the denominator, target population, or an unstated independence assumption.');
  cards(ch, [
    { tag: 'Reversal', title: 'Sensitivity is not PPV', body: 'Write the notation and denominator first.' },
    { tag: 'Base rate', title: 'Ignoring prevalence', body: 'A highly specific test can still yield many false positives when disease is rare.' },
    { tag: 'Spectrum', title: 'Assuming sensitivity is fixed', body: 'Sensitivity may change with stage, tumor fraction, input mass and case mix.' },
    { tag: 'Selection', title: 'Using case–control PPV', body: 'Artificial case enrichment changes predictive value. Reweight to intended use.' },
    { tag: 'Dependence', title: 'Multiplying correlated evidence', body: 'Targets, visits and regions may share biology and technical noise.' },
    { tag: 'Uncertainty', title: 'Reporting only a point estimate', body: 'Uncertainty in prevalence and test performance should propagate to the posterior.' },
  ]);

  ch = chapter(main, 'recap', 'Recap', 'The reusable reasoning pattern for diagnostic-probability questions.');
  recap(ch, [
    '<b>Write the conditional direction.</b> Sensitivity is P(+ | disease); PPV is P(disease | +).',
    '<b>Choose the correct base rate.</b> Predictive values depend on intended use.',
    '<b>Use natural frequencies.</b> A 10,000-person table exposes the denominator.',
    '<b>Then use Bayes.</b> Posterior is proportional to likelihood times prior.',
    '<b>Stress-test transportability.</b> Stage, site, input, threshold and truth can change the inputs.',
  ]);
  code(ch, {
    Python: `def predictive_values(prevalence, sensitivity, specificity):\n    ppv = sensitivity * prevalence / (\n        sensitivity * prevalence + (1 - specificity) * (1 - prevalence)\n    )\n    npv = specificity * (1 - prevalence) / (\n        specificity * (1 - prevalence) + (1 - sensitivity) * prevalence\n    )\n    return ppv, npv\n\nprint(predictive_values(0.08, 0.90, 0.95))`,
    R: `predictive_values <- function(prevalence, sensitivity, specificity) {\n  ppv <- sensitivity * prevalence /\n    (sensitivity * prevalence + (1 - specificity) * (1 - prevalence))\n  npv <- specificity * (1 - prevalence) /\n    (specificity * (1 - prevalence) + (1 - sensitivity) * prevalence)\n  c(PPV = ppv, NPV = npv)\n}\n\npredictive_values(0.08, 0.90, 0.95)`,
  });
  seeAlso(ch, [['concepts', 'logistic-regression', 'Logistic regression'], ['concepts', 'metrics', 'Evaluating a classifier'], ['concepts', 'multiple-testing', 'Multiple testing and FDR']]);
}
