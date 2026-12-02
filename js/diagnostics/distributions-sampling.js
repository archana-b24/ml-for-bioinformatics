// Bespoke lesson: probability distributions and rare-molecule sampling.
import { header, figure, slider, select, stats, seeAlso, tip, untip } from '../lib/ui.js';
import { frame, cat, css, muted } from '../lib/plot.js';
import { rng } from '../lib/data.js';
import { lessonNav, chapter, prose, rung, worked, quiz, cards, table, code, recap } from '../lib/lesson.js';
import { loadDiagnosticStudy, diagnosticStudyCard, pct } from './_shared.js';
const d3 = window.d3;

const fact = (n) => { let z = 1; for (let i = 2; i <= n; i++) z *= i; return z; };
const choose = (n, k) => fact(n) / (fact(k) * fact(n - k));
const binom = (k, n, p) => choose(n, k) * p ** k * (1 - p) ** (n - k);
const poisson = (k, l) => Math.exp(-l) * l ** k / fact(k);
const geometric = (k, p) => (1 - p) ** (k - 1) * p;

export default async function render(main) {
  const study = await loadDiagnosticStudy();
  header(main, 'Distributions and sampling', 'A probability distribution is a <b>model of repeated outcomes</b>. Choosing one means stating what is random, what is fixed and whether trials are independent. In ctDNA, that separates target detection, molecule sampling and overdispersion.');
  lessonNav(main);
  diagnosticStudyCard(main, study, '<b>Question for this page:</b> which model describes molecules entering a tube, targets detected in a panel and the wait until a first event?');

  let ch = chapter(main, 'what', 'What is a probability distribution?', 'A rule assigning probability to every possible value of a random variable.');
  prose(ch, '<p>A <b>random variable</b> converts an uncertain outcome into a number. A distribution is chosen from the experiment—not from the visual shape of the data.</p>');
  table(ch, [
    { d:'Bernoulli', q:'one yes/no trial', e:'one target detected' },
    { d:'Binomial', q:'successes in fixed n independent trials', e:'targets detected among 16' },
    { d:'Geometric', q:'trials until the first success', e:'rolls until the first 3' },
    { d:'Poisson', q:'rare events in a fixed exposure', e:'tumor molecules in one aliquot' },
    { d:'Beta-binomial', q:'binomial p varies between units', e:'overdispersed target detection' },
  ], [['d','Distribution'],['q','Data-generating story'],['e','Diagnostic example']]);
  worked(ch, '“Detection” is not one random variable', '<p>One target is Bernoulli. The number detected among 16 may be binomial. The number of tumor molecules entering a tube may be Poisson. The observational unit determines the model.</p>');

  ch = chapter(main, 'why', 'Why do we need distributions?', 'They turn assumptions into expected variability, likelihoods, intervals, simulations and power calculations.');
  prose(ch, '<p>Two processes can both average four detected targets yet differ greatly in how often they produce zero. Those tails determine false negatives, LoD hit rates and replicate requirements.</p>');
  quiz(ch, 'A fair 12-sided die is rolled until the first 3. Which distribution and what expected wait?', '<p><b>Geometric with p=1/12.</b> Its expected wait is 1/p = <b>12 rolls</b>.</p>');

  ch = chapter(main, 'where', 'Where is it used?', 'The model changes as an assay moves from molecules to reads to patient calls.');
  cards(ch, [
    {tag:'Specimen',title:'Molecule sampling',body:'Poisson approximates how many rare tumor molecules enter an aliquot.'},
    {tag:'Panel',title:'Targets detected',body:'Binomial is a starting point; beta-binomial allows heterogeneous detection probability.'},
    {tag:'Sequencing',title:'Read counts',body:'Negative binomial handles variance beyond a Poisson mean.'},
    {tag:'Validation',title:'Replicate hit rates',body:'Binomial intervals quantify uncertainty at each dilution.'},
    {tag:'Waiting time',title:'First event',body:'Geometric models trials until the first success.'},
    {tag:'Simulation',title:'End-to-end sensitivity',body:'Layer molecule sampling, recovery, target detection and the patient-call rule.'},
  ]);

  ch = chapter(main, 'how', 'How it works', 'Start with one trial, build counts and then relax assumptions when variability is wider than expected.');
  let rb = rung(ch, 1, 'One trial and repeated trials', '<p>Bernoulli: P(X=1)=p. For n independent trials with common p, their sum is Binomial(n,p), with mean np and variance np(1−p).</p>');
  worked(rb, 'A 16-target panel', '<p>At target-level p=0.25, the expected detected count is 16×0.25=<b>4</b>. The variance is 16×0.25×0.75=<b>3</b>.</p>');

  rb = rung(ch, 2, 'Match the question to the count model', '<p>Binomial fixes trials; geometric fixes one success and lets trials vary; Poisson fixes exposure and counts events.</p>');
  const f1 = figure(rb, 'Distribution workbench', 'Switch the data-generating story. Bars are exact probability masses and the dashed line marks the mean.');
  let kind='binomial', p=0.25, n=16;
  select(f1.controls,{label:'Model',value:kind,options:[['binomial','Binomial'],['poisson','Poisson'],['geometric','Geometric']],onChange:(v)=>{kind=v;paint1();}});
  slider(f1.controls,{label:'p or rate scale',min:0.02,max:0.95,step:0.01,value:p,fmt:(v)=>v.toFixed(2),onInput:(v)=>{p=v;paint1();}});
  slider(f1.controls,{label:'n or exposure',min:2,max:30,step:1,value:n,onInput:(v)=>{n=v;paint1();}});
  const s1=stats(f1.root), F=frame(f1.body,{width:820,height:330,x:[-0.5,30.5],y:[0,1],xLabel:'count k',yLabel:'P(X = k)'}), bars=F.layer('bars'), mark=F.layer('mark');
  function dist(){ if(kind==='binomial') return {v:d3.range(n+1).map(k=>({k,q:binom(k,n,p)})),m:n*p,vr:n*p*(1-p)}; if(kind==='poisson'){const l=n*p;return {v:d3.range(31).map(k=>({k,q:poisson(k,l)})),m:l,vr:l};} return {v:d3.range(1,31).map(k=>({k,q:geometric(k,p)})),m:1/p,vr:(1-p)/p**2}; }
  function paint1(){const D=dist(),ym=d3.max(D.v,d=>d.q)*1.15;F.y.domain([0,ym]);F.g.select('.axis.y').call(d3.axisLeft(F.y).ticks(5));F.g.select('.gridline').call(d3.axisLeft(F.y).ticks(5).tickSize(-F.w).tickFormat(''));bars.selectAll('rect').data(D.v).join('rect').attr('x',d=>F.x(d.k-.38)).attr('width',Math.max(2,F.x(.38)-F.x(-.38))).attr('y',d=>F.y(d.q)).attr('height',d=>F.y(0)-F.y(d.q)).attr('fill',cat(0)).on('mousemove',(e,d)=>tip(e,`k=${d.k}<br>P=${d.q.toFixed(4)}`)).on('mouseleave',untip);mark.selectAll('line').data([D.m]).join('line').attr('x1',F.x(D.m)).attr('x2',F.x(D.m)).attr('y1',0).attr('y2',F.h).attr('stroke',cat(3)).attr('stroke-width',2).attr('stroke-dasharray','4 3');s1.set({model:kind,mean:D.m.toFixed(2),variance:D.vr.toFixed(2),'P(X=0)':(D.v.find(d=>d.k===0)?.q||0).toFixed(4)});} paint1();

  rb = rung(ch, 3, 'Poisson sampling creates a physical sensitivity ceiling', '<p>If expected recoverable tumor molecules are λ, P(no molecule)=e<sup>−λ</sup>, so P(at least one)=1−e<sup>−λ</sup>. No downstream algorithm detects a molecule absent from the tube.</p>');
  const f2 = figure(rb, 'From cfDNA input to a recoverable tumor molecule', 'Uses 3.3 pg per haploid genome equivalent. The point is a seeded 5,000-run simulation; the curve is the exact Poisson result.');
  let ng=10, tf=.0003, eff=.5;
  slider(f2.controls,{label:'cfDNA input',min:1,max:70,step:1,value:ng,fmt:v=>`${v} ng`,onInput:v=>{ng=v;paint2();}});
  slider(f2.controls,{label:'tumor fraction',min:.00005,max:.003,step:.00005,value:tf,fmt:v=>pct(v,3),onInput:v=>{tf=v;paint2();}});
  slider(f2.controls,{label:'recovery',min:.1,max:1,step:.05,value:eff,fmt:v=>pct(v),onInput:v=>{eff=v;paint2();}});
  const s2=stats(f2.root), G=frame(f2.body,{width:820,height:330,x:[0,70],y:[0,1],xLabel:'cfDNA input (ng)',yLabel:'P(at least one recoverable tumor molecule)'}), curve=G.layer('curve'), point=G.layer('point');
  const lam=x=>x*1000/3.3*tf*eff;
  function paint2(){const grid=d3.range(.5,70.1,.5).map(x=>[x,1-Math.exp(-lam(x))]);curve.selectAll('path').data([grid]).join('path').attr('fill','none').attr('stroke',cat(0)).attr('stroke-width',2.5).attr('d',d3.line().x(d=>G.x(d[0])).y(d=>G.y(d[1])));const r=rng(2400+Math.round(ng*10+tf*1e6+eff*100));let hit=0;for(let i=0;i<5000;i++)if(r.poisson(lam(ng))>0)hit++;const exact=1-Math.exp(-lam(ng));point.selectAll('circle').data([0]).join('circle').attr('cx',G.x(ng)).attr('cy',G.y(hit/5000)).attr('r',7).attr('fill',cat(3)).attr('stroke',css('--surface')).attr('stroke-width',2);s2.set({'genome equivalents':Math.round(ng*1000/3.3).toLocaleString(),'expected tumor molecules λ':lam(ng).toFixed(3),'exact P(≥1)':pct(exact,1),'simulated P(≥1)':pct(hit/5000,1)});} paint2();
  quiz(rb, 'If λ=0.2, is detection probability exactly 20%?', '<p>No. 1−e<sup>−0.2</sup>=<b>18.1%</b>. P≈λ only for very small λ.</p>');

  rb = rung(ch, 4, 'Diagnose overdispersion', '<p>Binomial variance is np(1−p), Poisson variance is λ. Wider observed variation signals heterogeneity or dependence. Beta-binomial and negative-binomial models represent that extra variation.</p>');
  worked(rb, 'Same mean, different false-negative tail', '<p>Two target-count models can both average four detections while one produces far more zero-detection panels. Patient sensitivity changes even though the mean does not.</p>');

  ch=chapter(main,'pitfalls','Pitfalls','Distribution choice is an assumption about the experiment, not a plotting preference.');
  cards(ch,[
    {tag:'Variance',title:'Poisson is too narrow',body:'<b>Cause:</b> heterogeneity or dependence. <b>Fix:</b> negative-binomial, mixtures or random effects.'},
    {tag:'Zeros',title:'Too many no-detection samples',body:'<b>Cause:</b> low input, subgroup mixture or a separate no-call process. Model it explicitly.'},
    {tag:'Panel',title:'Targets are correlated',body:'Shared molecule abundance and batch effects invalidate a naive binomial patient-call calculation.'},
    {tag:'Depth',title:'Reads stop adding information',body:'Unique molecules have saturated. Raw depth cannot replace starting molecules.'},
  ]);

  ch=chapter(main,'recap','Recap','Name the random variable and experiment before naming a distribution.');
  recap(ch,['<b>Bernoulli:</b> one yes/no outcome.','<b>Binomial:</b> successes in fixed independent trials.','<b>Geometric:</b> trials to first success; mean 1/p.','<b>Poisson:</b> rare-event counts; P(≥1)=1−e<sup>−λ</sup>.','<b>Overdispersion:</b> use a richer model when variance exceeds the simple expectation.','<b>ctDNA:</b> molecule sampling limits sensitivity before sequencing.']);
  code(ch,{Python:`import numpy as np\n\ndef p_detect(cfdna_ng, tumor_fraction, recovery=1):\n    lam = cfdna_ng * 1000 / 3.3 * tumor_fraction * recovery\n    return 1 - np.exp(-lam)\n\nrng = np.random.default_rng(2400)\nlam = 10 * 1000 / 3.3 * 0.0003 * 0.5\nprint(p_detect(10, 0.0003, 0.5), np.mean(rng.poisson(lam, 100000) >= 1))`,R:`p_detect <- function(ng, tf, recovery=1) {\n  lambda <- ng * 1000 / 3.3 * tf * recovery\n  1 - exp(-lambda)\n}\nset.seed(2400)\nlambda <- 10 * 1000 / 3.3 * 0.0003 * 0.5\nmean(rpois(100000, lambda) >= 1)`});
  seeAlso(ch,[['diagnostics','probability-bayes','Conditional probability and Bayes'],['diagnostics','expectation-estimation','Expectation and estimation'],['diagnostics','rare-molecule-detection','Rare-molecule detection'],['diagnostics','lob-lod-loq','LoB, LoD and LoQ']]);
}
