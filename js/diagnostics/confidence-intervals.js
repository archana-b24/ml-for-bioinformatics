// Bespoke lesson: frequentist confidence intervals and binomial coverage.
import { header, figure, slider, select, button, stats, seeAlso, tip, untip } from '../lib/ui.js';
import { frame, cat, css, ink, ink2, muted } from '../lib/plot.js';
import { rng } from '../lib/data.js';
import { lessonNav, chapter, prose, rung, worked, quiz, cards, table, code, recap } from '../lib/lesson.js';
import { loadDiagnosticStudy, diagnosticStudyCard, pct } from './_shared.js';
const d3=window.d3;

const Z={0.80:1.281552,0.90:1.644854,0.95:1.959964,0.99:2.575829};
function wald(x,n,z){const p=x/n,se=Math.sqrt(p*(1-p)/n);return [p-z*se,p+z*se];}
function wilson(x,n,z){const p=x/n,d=1+z*z/n,c=(p+z*z/(2*n))/d,h=z*Math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return [c-h,c+h];}
function agresti(x,n,z){const nt=n+z*z,pt=(x+z*z/2)/nt,se=Math.sqrt(pt*(1-pt)/nt);return [pt-z*se,pt+z*se];}
function interval(x,n,z,method){return method==='wald'?wald(x,n,z):method==='agresti'?agresti(x,n,z):wilson(x,n,z);}
const clamp=(x)=>Math.max(0,Math.min(1,x));

export default async function render(main){
  const study=await loadDiagnosticStudy();
  header(main,'Confidence intervals','A confidence interval is a <b>procedure with long-run coverage</b>: before data are collected, 95% of intervals constructed by a valid 95% procedure contain the fixed truth. It is not a 95% frequentist probability statement about one realized interval.');
  lessonNav(main);
  diagnosticStudyCard(main,study,'<b>Question for this page:</b> how uncertain are sensitivity, specificity and hit-rate estimates—especially near 0% or 100%?');

  let ch=chapter(main,'what','What is a confidence interval?','A range produced by a sampling procedure calibrated to cover the unknown parameter at a stated rate.');
  prose(ch,'<p>The parameter is fixed; the data and interval are random before sampling. After observing one dataset, the interval either covers truth or it does not. The 95% refers to the method across repeated studies under its assumptions.</p>');
  table(ch,[
    {t:'Standard error',m:'SD of an estimator across repeated samples',e:'uncertainty in sensitivity p̂'},
    {t:'Confidence level',m:'target long-run coverage',e:'95% of valid repeated intervals'},
    {t:'Margin of error',m:'distance from estimate to an interval endpoint',e:'approximately z×SE'},
    {t:'Coverage',m:'fraction of repeated intervals containing truth',e:'must be checked for small n/boundaries'},
    {t:'Width',m:'precision of the reported range',e:'narrows roughly with 1/√n'},
  ],[['t','Term'],['m','Meaning'],['e','Diagnostic example']]);
  worked(ch,'The statement that is wrong in interviews','<p>“There is a 95% probability that the true sensitivity lies in this interval” is not the frequentist interpretation. Correct: <b>the procedure used to generate the interval covers the true sensitivity in 95% of repeated studies</b>, if assumptions hold.</p>');

  ch=chapter(main,'why','Why do we need intervals?','Point estimates conceal how much information generated them.');
  prose(ch,'<p>99.5% accuracy could mean 199/200 or 99,500/100,000; the estimates match but their precision does not. In validation, decisions should use effect estimates and uncertainty—not p-values or point estimates alone.</p>');
  quiz(ch,'A study reports 0 false positives among 300 blanks. Has FPR=0 been proven?', '<p><b>No.</b> Zero observed events is compatible with a positive population rate. The one-sided 95% rule-of-three upper bound is about 3/300=<b>1%</b>.</p>');

  ch=chapter(main,'where','Where is it used?','Every reported diagnostic-performance estimate needs an uncertainty statement.');
  cards(ch,[
    {tag:'Performance',title:'Sensitivity and specificity',body:'Binomial intervals quantify uncertainty in proportions.'},
    {tag:'LoD',title:'Hit rate at a dilution',body:'An observed 19/20 hit rate has substantial uncertainty despite meeting 95% empirically.'},
    {tag:'Blank study',title:'False-positive rate',body:'Zero events still has a nonzero upper confidence bound.'},
    {tag:'Agreement',title:'PPA and NPA',body:'Intervals matter when the comparator is treated as the reference.'},
    {tag:'Subgroups',title:'Rare tumor type or stage',body:'Small denominators make subgroup estimates unstable.'},
    {tag:'Regression',title:'Coefficients and odds ratios',body:'Intervals communicate effect magnitude and sampling uncertainty.'},
  ]);

  ch=chapter(main,'how','How it works','Build from a sampling distribution, then choose an interval whose actual coverage matches its label.');
  let rb=rung(ch,1,'The standard error comes from repeated sampling','<p>For independent Bernoulli outcomes, Var(p̂)=p(1−p)/n. Because p is unknown, the simplest interval substitutes p̂ and uses p̂±z√[p̂(1−p̂)/n]. This is the Wald interval—and that substitution causes trouble near boundaries.</p>');
  worked(rb,'A conventional large-sample calculation','<p>90 detections in 100 trials: p̂=0.90, SE=√(0.9×0.1/100)=0.03. Wald 95% interval: 0.90±1.96×0.03=<b>0.841–0.959</b>. At x=0, the same formula gives SE=0 and interval 0–0, which is impossible evidence.</p>');

  rb=rung(ch,2,'Coverage is visible only across repeated studies','<p>Generate many studies from one fixed truth. Each study produces a different estimate and interval. Count the intervals crossing the truth.</p>');
  const f1=figure(rb,'Repeated-study coverage laboratory','Each row is one simulated study. Blue intervals cover the fixed true p; red intervals miss it. Change method, n and truth.');
  let truth=.1,n=20,level=.95,method='wilson',seed=31;
  select(f1.controls,{label:'Method',value:method,options:[['wilson','Wilson score'],['wald','Wald normal'],['agresti','Agresti–Coull']],onChange:v=>{method=v;paint1();}});
  select(f1.controls,{label:'Confidence',value:String(level),options:[['0.8','80%'],['0.9','90%'],['0.95','95%'],['0.99','99%']],onChange:v=>{level=+v;paint1();}});
  slider(f1.controls,{label:'true p',min:.01,max:.99,step:.01,value:truth,fmt:v=>v.toFixed(2),onInput:v=>{truth=v;paint1();}});
  slider(f1.controls,{label:'sample size n',min:5,max:300,step:1,value:n,onInput:v=>{n=v;paint1();}});
  button(f1.controls,'New repeated studies',()=>{seed++;paint1();},true);
  const s1=stats(f1.root),F=frame(f1.body,{width:820,height:450,x:[0,1],y:[0,50],xLabel:'candidate population proportion p',yLabel:'50 repeated studies'}),lines=F.layer('ints'),truthLine=F.layer('truth');
  function simulate(R=2000){const r=rng(seed),z=Z[level],out=[];for(let j=0;j<R;j++){let x=0;for(let i=0;i<n;i++)if(r()<truth)x++;const [lo,hi]=interval(x,n,z,method);out.push({x,lo,hi,hit:lo<=truth&&hi>=truth});}return out;}
  function paint1(){const all=simulate(),show=all.slice(0,50);truthLine.selectAll('line').data([0]).join('line').attr('x1',F.x(truth)).attr('x2',F.x(truth)).attr('y1',0).attr('y2',F.h).attr('stroke',ink()).attr('stroke-width',2).attr('stroke-dasharray','4 3');lines.selectAll('line').data(show).join('line').attr('x1',d=>F.x(clamp(d.lo))).attr('x2',d=>F.x(clamp(d.hi))).attr('y1',(d,i)=>F.y(i+.5)).attr('y2',(d,i)=>F.y(i+.5)).attr('stroke',d=>d.hit?cat(0):cat(3)).attr('stroke-width',3).on('mousemove',(e,d)=>tip(e,`x=${d.x}/${n}<br>${d.lo.toFixed(3)}–${d.hi.toFixed(3)}<br>${d.hit?'covers':'misses'} truth`)).on('mouseleave',untip);lines.selectAll('circle').data(show).join('circle').attr('cx',d=>F.x(d.x/n)).attr('cy',(d,i)=>F.y(i+.5)).attr('r',3.5).attr('fill',d=>d.hit?cat(0):cat(3));const cov=d3.mean(all,d=>d.hit),width=d3.mean(all,d=>d.hi-d.lo);s1.set({method,'target coverage':pct(level),'empirical coverage':pct(cov,1),'average width':width.toFixed(3),'misses among 2,000':all.filter(d=>!d.hit).length});} paint1();
  quiz(rb,'Set true p near 0 and n small. Why does Wald under-cover?', '<p>When x=0, Wald estimates SE=0 and returns a zero-width interval. More generally, its normal approximation is poor and symmetric intervals ignore the 0–1 boundary.</p>');

  rb=rung(ch,3,'Wilson repairs the boundary behavior','<p>The Wilson score interval inverts a hypothesis test rather than plugging p̂ into the variance as if it were truth. Its center is pulled away from 0/1 and its interval stays meaningful at x=0 or n.</p>');
  const f2=figure(rb,'One observed proportion: compare interval methods','Move observed successes and n. The plot shows Wald, Wilson and Agresti–Coull intervals for exactly the same data.');
  let x=0,n2=100,lev2=.95;
  slider(f2.controls,{label:'successes x',min:0,max:300,step:1,value:x,onInput:v=>{x=Math.min(v,n2);paint2();}});
  slider(f2.controls,{label:'trials n',min:5,max:300,step:1,value:n2,onInput:v=>{n2=v;x=Math.min(x,n2);paint2();}});
  select(f2.controls,{label:'Confidence',value:String(lev2),options:[['0.8','80%'],['0.9','90%'],['0.95','95%'],['0.99','99%']],onChange:v=>{lev2=+v;paint2();}});
  const s2=stats(f2.root),G=frame(f2.body,{width:820,height:260,x:[0,1],y:[0,3],xLabel:'population proportion p',yLabel:''}),gl=G.layer('ints');
  function paint2(){const z=Z[lev2],methods=['wald','wilson','agresti'],D=methods.map((m,i)=>{const [lo,hi]=interval(x,n2,z,m);return {m,i,lo,hi};});gl.selectAll('line').data(D).join('line').attr('x1',d=>G.x(clamp(d.lo))).attr('x2',d=>G.x(clamp(d.hi))).attr('y1',d=>G.y(d.i+.5)).attr('y2',d=>G.y(d.i+.5)).attr('stroke',(d,i)=>cat(i)).attr('stroke-width',5);gl.selectAll('text').data(D).join('text').attr('x',8).attr('y',d=>G.y(d.i+.5)-8).attr('fill',ink2()).attr('font-size',12).text(d=>`${d.m}: ${d.lo.toFixed(3)}–${d.hi.toFixed(3)}`);gl.selectAll('circle').data(D).join('circle').attr('cx',G.x(x/n2)).attr('cy',d=>G.y(d.i+.5)).attr('r',5).attr('fill',(d,i)=>cat(i)).attr('stroke',css('--surface'));const wi=wilson(x,n2,z);s2.set({'observed proportion':(x/n2).toFixed(3),'Wald width':(wald(x,n2,z)[1]-wald(x,n2,z)[0]).toFixed(3),'Wilson width':(wi[1]-wi[0]).toFixed(3),'rule-of-three upper (x=0, 95%)':x===0?(3/n2).toFixed(3):'applies only at x=0'});} paint2();

  rb=rung(ch,4,'Match the interval to the sampling unit','<p>Binomial intervals assume independent trials. Multiple aliquots from one patient, repeated timepoints or targets sharing the same molecules are clustered. Use a patient-level bootstrap, cluster-robust method, GEE or hierarchical model.</p>');
  worked(rb,'20 replicates are not necessarily 20 patients','<p>Twenty analytical replicates of one sample estimate repeatability for that material. They do not provide the population diversity of twenty independent patients and cannot support the same clinical-sensitivity interval.</p>');

  ch=chapter(main,'pitfalls','Pitfalls','Nominal “95%” is not a guarantee when the method or sampling assumptions are wrong.');
  cards(ch,[
    {tag:'Interpretation',title:'Probability assigned to fixed truth',body:'Frequentist confidence is long-run procedure coverage, not posterior probability.'},
    {tag:'Boundary',title:'Wald interval at 0 or 1',body:'Plug-in SE collapses. Use Wilson, exact or likelihood-based methods.'},
    {tag:'Clustering',title:'Replicates counted as independent',body:'Intervals become too narrow. Resample/model the independent unit.'},
    {tag:'Selection',title:'Only successful runs are analyzed',body:'Excluding no-calls changes the estimand and can inflate apparent performance.'},
    {tag:'Multiplicity',title:'Many subgroup intervals',body:'At least some miss by chance; distinguish exploratory from confirmatory analyses.'},
    {tag:'Precision',title:'Wide interval called “no effect”',body:'Absence of significance is not evidence of equivalence; define an equivalence margin.'},
  ]);

  ch=chapter(main,'recap','Recap','A confidence interval is a property of a repeated-sampling procedure.');
  recap(ch,['<b>Correct interpretation:</b> the method covers truth at its nominal long-run rate.','<b>Width:</b> depends on information and shrinks roughly as 1/√n.','<b>Boundaries:</b> Wald fails for small n or p near 0/1; Wilson is a strong default.','<b>Zero events:</b> does not prove zero population risk.','<b>Unit matters:</b> technical replicates, samples and patients answer different questions.','<b>Report:</b> estimate, interval, denominator, method and sampling unit.']);
  code(ch,{Python:`from statsmodels.stats.proportion import proportion_confint\nx,n=0,300\nfor method in ['normal','wilson','beta']:\n    lo,hi=proportion_confint(x,n,alpha=.05,method=method)\n    print(method,lo,hi)\n# Clustered data: resample patients, not rows.`,R:`x <- 0; n <- 300\nprop.test(x,n,correct=FALSE)$conf.int  # score/Wilson-style\nbinom.test(x,n)$conf.int              # exact Clopper-Pearson\n# Clustered data: bootstrap whole patients, not visits.`});
  seeAlso(ch,[['diagnostics','expectation-estimation','Expectation and estimation'],['diagnostics','testing-power','Hypothesis testing and power'],['diagnostics','diagnostic-performance','Diagnostic performance'],['diagnostics','hierarchical-repeated','Hierarchical models']]);
}
