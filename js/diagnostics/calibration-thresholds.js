// Bespoke lesson: probability calibration, threshold choice and decision utility.
import { header, figure, slider, select, checkbox, stats, seeAlso, tip, untip } from '../lib/ui.js';
import { frame, cat, css, ink, ink2, muted } from '../lib/plot.js';
import { rng, mean } from '../lib/data.js';
import { lessonNav, chapter, prose, rung, worked, quiz, cards, table, code, recap } from '../lib/lesson.js';
import { loadDiagnosticStudy, diagnosticStudyCard, pct } from './_shared.js';
const d3=window.d3;
const sigmoid=z=>1/(1+Math.exp(-z)), logit=p=>Math.log(p/(1-p)), clamp=p=>Math.max(1e-6,Math.min(1-1e-6,p));
function predictions(seed,n,calibration,prevalence=.25){const r=rng(seed),rows=[];for(let i=0;i<n;i++){const x=r.normal(logit(prevalence),1.55),truth=sigmoid(x),y=r()<truth?1:0;let p=truth;if(calibration==='over')p=sigmoid(1.8*logit(clamp(truth)));if(calibration==='under')p=sigmoid(.55*logit(clamp(truth)));if(calibration==='shift')p=sigmoid(logit(clamp(truth))+.85);rows.push({truth,y,p});}return rows;}
function bins(rows,k){const sorted=rows.slice().sort((a,b)=>a.p-b.p),out=[];for(let j=0;j<k;j++){const lo=Math.floor(j*sorted.length/k),hi=Math.floor((j+1)*sorted.length/k),x=sorted.slice(lo,hi);if(x.length)out.push({j,n:x.length,p:mean(x.map(d=>d.p)),y:mean(x.map(d=>d.y)),lo:d3.min(x,d=>d.p),hi:d3.max(x,d=>d.p)});}return out;}
function score(rows){const brier=mean(rows.map(d=>(d.p-d.y)**2)),logloss=-mean(rows.map(d=>d.y*Math.log(clamp(d.p))+(1-d.y)*Math.log(1-clamp(d.p)))),b=bins(rows,10),ece=b.reduce((a,x)=>a+x.n/rows.length*Math.abs(x.p-x.y),0);return{brier,logloss,ece};}
function confusion(rows,t){let tp=0,fp=0,tn=0,fn=0;for(const d of rows){const q=d.p>=t;if(q&&d.y)tp++;else if(q)fp++;else if(d.y)fn++;else tn++;}return{tp,fp,tn,fn};}

export default async function render(main){
  const study=await loadDiagnosticStudy();
  header(main,'Calibration and thresholds','Discrimination asks whether cases rank above controls. Calibration asks whether predicted probabilities match observed frequencies. Thresholding asks whether acting on those probabilities has value. A model can have the same AUC while being <b>dangerously overconfident</b> or operationally useless.');
  lessonNav(main);
  diagnosticStudyCard(main,study,'<b>Question for this page:</b> when can a score be interpreted as risk, how should miscalibration be repaired, and which threshold supports the intended decision?');

  let ch=chapter(main,'what','What are calibration and thresholding?','Probability quality and action rules are related, but they are not the same object.');
  table(ch,[
    {term:'Discrimination',question:'Do higher-risk patients tend to rank above lower-risk patients?',summary:'ROC AUC / PR curve'},
    {term:'Calibration-in-the-large',question:'Is average predicted risk equal to observed prevalence?',summary:'calibration intercept'},
    {term:'Calibration slope',question:'Are predictions too extreme or too compressed?',summary:'slope of outcome on predicted log-odds'},
    {term:'Calibration curve',question:'Among predictions near p, is outcome frequency near p?',summary:'reliability plot / smoother'},
    {term:'Proper score',question:'Are probabilities accurate and appropriately sharp?',summary:'log loss, Brier score'},
    {term:'Threshold utility',question:'Does acting above t improve decisions versus alternatives?',summary:'expected cost / net benefit'},
  ],[['term','Concept'],['question','Question'],['summary','Typical evidence']]);
  worked(ch,'Perfect ranking, wrong probabilities','<p>If every predicted probability is transformed monotonically from p to p², patient ranking—and therefore ROC AUC—can remain unchanged. But 0.8 becomes 0.64, changing counseling, expected counts and threshold decisions. Calibration must be evaluated separately.</p>');

  ch=chapter(main,'why','Why does calibration matter?','Probabilities are used as quantities, not merely ordering labels.');
  prose(ch,'<p>A calibrated 20% risk means that among comparable predictions near 0.20, about 20% experience the outcome. This supports resource forecasts and decisions with explicit trade-offs. A raw classifier score has no such interpretation unless calibration has been established in the target population.</p>');
  quiz(ch,'Can isotonic calibration improve calibration while leaving ranking essentially unchanged?','<p><b>Yes.</b> A monotone calibration map changes probability scale without reversing most ranks. AUC may stay the same while Brier score, log loss and reliability improve.</p>');

  ch=chapter(main,'where','Where are calibrated probabilities required?','Whenever the magnitude of risk drives action or communication.');
  cards(ch,[
    {tag:'Triage',title:'Choose confirmatory testing',body:'Risk thresholds allocate invasive or expensive follow-up.'},
    {tag:'Forecast',title:'Estimate expected positives',body:'Sum of calibrated probabilities estimates expected events in a cohort.'},
    {tag:'Monitoring',title:'Track longitudinal risk',body:'A probability change should mean more than a raw-score shift.'},
    {tag:'Sites',title:'Transport across prevalence',body:'Intercept/prior shift can break calibration even if ranking survives.'},
    {tag:'Subgroups',title:'Check calibration heterogeneity',body:'Global calibration can conceal systematic overprediction in a subgroup.'},
    {tag:'Workflow',title:'Create indeterminate zones',body:'Two thresholds can trigger negative, repeat/confirm, or positive actions.'},
  ]);

  ch=chapter(main,'how','How it works','Assess probability forecasts out of sample, recalibrate only on appropriate data, then connect thresholds to consequences.');
  let rb=rung(ch,1,'A reliability plot compares prediction with frequency','<p>Group out-of-sample predictions, plot mean predicted probability against observed event rate, and compare with y=x. Bins are descriptive and can hide structure; show counts/uncertainty and consider smooth calibration curves.</p>');
  const f1=figure(rb,'Calibration laboratory','All scenarios preserve the same underlying ranking signal. Change probability distortion, sample size and bin count; compare reliability and proper scoring rules.');
  let calibration='good',n=1000,k=10,seed=14,showTruth=false;
  select(f1.controls,{label:'Probability scale',value:calibration,options:[['good','Well calibrated'],['over','Overconfident'],['under','Underconfident'],['shift','Systematically high']],onChange:v=>{calibration=v;paint1();}});slider(f1.controls,{label:'validation n',min:100,max:5000,step:100,value:n,onInput:v=>{n=v;paint1();}});slider(f1.controls,{label:'equal-count bins',min:4,max:20,step:1,value:k,onInput:v=>{k=v;paint1();}});checkbox(f1.controls,{label:'show latent true curve',checked:showTruth,onChange:v=>{showTruth=v;paint1();}});
  const s1=stats(f1.root),F=frame(f1.body,{width:840,height:420,x:[0,1],y:[0,1],xLabel:'mean predicted probability',yLabel:'observed event rate'}),l1=F.layer('cal');
  function mapTruth(p){if(calibration==='good')return p;if(calibration==='over')return sigmoid(logit(clamp(p))/1.8);if(calibration==='under')return sigmoid(logit(clamp(p))/.55);return sigmoid(logit(clamp(p))-.85);}
  function paint1(){const rows=predictions(seed,n,calibration),b=bins(rows,k),sc=score(rows);l1.selectAll('line.diag').data([0]).join('line').attr('class','diag').attr('x1',F.x(0)).attr('x2',F.x(1)).attr('y1',F.y(0)).attr('y2',F.y(1)).attr('stroke',muted()).attr('stroke-width',2).attr('stroke-dasharray','5 4');l1.selectAll('path.emp').data([b]).join('path').attr('class','emp').attr('fill','none').attr('stroke',cat(0)).attr('stroke-width',3).attr('d',d3.line().x(d=>F.x(d.p)).y(d=>F.y(d.y)));l1.selectAll('circle').data(b).join('circle').attr('cx',d=>F.x(d.p)).attr('cy',d=>F.y(d.y)).attr('r',d=>4+Math.sqrt(d.n)/8).attr('fill',cat(0)).attr('stroke',css('--surface')).on('mousemove',(e,d)=>tip(e,`predicted ${pct(d.p,1)}<br>observed ${pct(d.y,1)}<br>n=${d.n}<br>range ${pct(d.lo,1)}–${pct(d.hi,1)}`)).on('mouseleave',untip);const xs=d3.range(.001,1,.01);l1.selectAll('path.truth').data(showTruth?[xs]:[]).join('path').attr('class','truth').attr('fill','none').attr('stroke',cat(3)).attr('stroke-width',2).attr('stroke-dasharray','4 3').attr('d',d3.line().x(p=>F.x(p)).y(p=>F.y(mapTruth(p))));s1.set({'observed prevalence':pct(mean(rows.map(d=>d.y)),1),'mean predicted risk':pct(mean(rows.map(d=>d.p)),1),'Brier score':sc.brier.toFixed(3),'log loss':sc.logloss.toFixed(3),'10-bin ECE':sc.ece.toFixed(3),'warning':n/k<50?'noisy bins':'adequate per-bin average'});}paint1();
  quiz(rb,'Why is ECE not enough by itself?','<p>It depends on binning, discards within-bin structure, lacks a universal scale and can reward uninformative prevalence-only predictions. Use a calibration plot, intercept/slope, proper scores and uncertainty.</p>');

  rb=rung(ch,2,'Proper scoring rules reward honesty and sharpness','<p>Brier score is mean (p−y)²; log loss is −[y log p+(1−y)log(1−p)]. Both are minimized in expectation by the true probability. Log loss penalizes confident mistakes more severely; Brier has a direct squared-error scale and decomposition.</p>');
  table(rb,[
    {forecast:'p=0.9, y=1',brier:'0.01',log:'0.105',meaning:'confident and correct'},
    {forecast:'p=0.6, y=1',brier:'0.16',log:'0.511',meaning:'uncertain but correct side'},
    {forecast:'p=0.1, y=1',brier:'0.81',log:'2.303',meaning:'confidently wrong'},
    {forecast:'p=0.001, y=1',brier:'0.998',log:'6.908',meaning:'log loss grows without bound'},
  ],[['forecast','Forecast'],['brier','Brier contribution'],['log','Log-loss contribution'],['meaning','Interpretation']]);

  rb=rung(ch,3,'Recalibration needs separate data','<p>Platt/logistic recalibration estimates intercept and slope on predicted log-odds. Isotonic regression learns a monotone step function and is more flexible but needs more data. Both overfit if evaluated on the same observations used to calibrate; use cross-fitting or a held-out calibration set, then test on locked external data.</p>');
  worked(rb,'Interpret calibration intercept and slope','<p>Fit logit P(Y=1)=α+β·logit(p̂). Ideally α=0 and β=1. α>0 indicates underprediction on average. β<1 often indicates predictions are too extreme (overfit); β>1 indicates they are too compressed. Interpret jointly and with a plot.</p>');

  rb=rung(ch,4,'A probability threshold encodes a harm ratio','<p>If action is warranted when expected harm of a missed event exceeds the cost of unnecessary action, threshold p<sub>t</sub> corresponds to cost(FP)/[cost(FP)+cost(FN)]. Decision-curve net benefit counts TP and penalizes FP by p<sub>t</sub>/(1−p<sub>t</sub>), comparing the model with act-all and act-none.</p>');
  const f2=figure(rb,'Threshold and decision-utility explorer','Change the action threshold and relative false-negative harm. The model is evaluated against act-all and act-none in a target population.');
  let targetPrev=.08,cFN=20,cFP=1,t=.05,seed2=33;
  slider(f2.controls,{label:'target prevalence',min:.005,max:.5,step:.005,value:targetPrev,fmt:v=>pct(v,1),onInput:v=>{targetPrev=v;paint2();}});slider(f2.controls,{label:'false-negative harm',min:1,max:100,step:1,value:cFN,onInput:v=>{cFN=v;paint2();}});slider(f2.controls,{label:'action threshold',min:.005,max:.5,step:.005,value:t,fmt:v=>pct(v,1),onInput:v=>{t=v;paint2();}});
  const s2=stats(f2.root),G=frame(f2.body,{width:840,height:370,x:[0,.5],y:[-.2,.5],xLabel:'risk threshold',yLabel:'net benefit'}),l2=G.layer('decision');
  function paint2(){const rows=predictions(seed2,3000,'good',targetPrev),xs=d3.range(.005,.501,.005),prev=mean(rows.map(d=>d.y)),nbModel=x=>{const c=confusion(rows,x);return c.tp/rows.length-c.fp/rows.length*x/(1-x);},nbAll=x=>prev-(1-prev)*x/(1-x),curves=[{name:'model',f:nbModel,c:cat(0)},{name:'act all',f:nbAll,c:cat(1)},{name:'act none',f:()=>0,c:muted()}];l2.selectAll('path.curve').data(curves).join('path').attr('class','curve').attr('fill','none').attr('stroke',d=>d.c).attr('stroke-width',(d,i)=>i===0?3:2).attr('d',d=>d3.line().x(x=>G.x(x)).y(x=>G.y(d.f(x)))(xs));l2.selectAll('line.at').data([t]).join('line').attr('class','at').attr('x1',G.x(t)).attr('x2',G.x(t)).attr('y1',0).attr('y2',G.h).attr('stroke',ink()).attr('stroke-dasharray','4 3');const c=confusion(rows,t),costModel=cFN*c.fn+cFP*c.fp,cNone=cFN*(c.tp+c.fn),implied=cFP/(cFP+cFN);s2.set({'TP / FP':`${c.tp} / ${c.fp}`,'FN / TN':`${c.fn} / ${c.tn}`,'model expected harm':costModel.toFixed(0),'act-none harm':cNone.toFixed(0),'cost-implied threshold':pct(implied,1),'model net benefit':nbModel(t).toFixed(3)});}paint2();
  quiz(rb,'Why can the chosen probability threshold differ from 0.5?','<p>0.5 silently assumes particular symmetric actions/costs and calibrated probabilities. Rare-disease triage often uses much lower thresholds because missing disease is more costly; confirmatory testing may use a different high-specificity threshold.</p>');

  rb=rung(ch,5,'Transport and monitoring require recalibration checks','<p>Prevalence/prior shift often changes calibration intercept; covariate and concept shifts can alter slope and ranking too. Recalibrate only when labels and governance permit, preserve locked evaluation, and monitor subgroup/site curves rather than a single global mean.</p>');

  ch=chapter(main,'pitfalls','Pitfalls','Calibration is an out-of-sample property of a model in a population.');
  cards(ch,[
    {tag:'Data',title:'Calibration measured on training predictions',body:'Optimism hides overconfidence. Use out-of-fold or held-out predictions.'},
    {tag:'Score',title:'Raw score labeled probability',body:'A monotone diagnostic score is not risk until calibrated and validated.'},
    {tag:'Bins',title:'Reliability bins overinterpreted',body:'Show counts/uncertainty and assess sensitivity to binning or smoothing.'},
    {tag:'Metric',title:'AUC treated as calibration',body:'Ranking can remain identical after severe probability distortion.'},
    {tag:'Repair',title:'Isotonic fit on tiny data',body:'Flexible calibration can overfit; prefer shrinkage/Platt or larger calibration data.'},
    {tag:'Threshold',title:'Youden J called optimal',body:'It assumes an abstract equal trade-off and ignores prevalence/workflow costs.'},
    {tag:'Utility',title:'Costs invented after results',body:'Define actions, harms and threshold range prospectively with stakeholders.'},
    {tag:'Transport',title:'One global recalibration assumed universal',body:'Subgroups and sites may differ; assess heterogeneity and sample size.'},
  ]);

  ch=chapter(main,'recap','Recap','Ranking, probability accuracy and decision value are three separate validation targets.');
  recap(ch,['<b>Discrimination:</b> ordering of cases and controls; monotone recalibration may leave AUC unchanged.','<b>Calibration:</b> predicted probabilities match observed frequencies in the target population.','<b>Evaluate:</b> reliability curve, intercept/slope, Brier/log loss and uncertainty on held-out predictions.','<b>Repair:</b> Platt/logistic or isotonic calibration inside a properly separated pipeline.','<b>Threshold:</b> lock from intended use, prevalence, actions and relative harms—not 0.5 by habit.','<b>Utility:</b> compare with act-all/act-none and monitor transport/subgroups.']);
  code(ch,{Python:`from sklearn.calibration import calibration_curve, CalibratedClassifierCV\nfrom sklearn.metrics import brier_score_loss, log_loss\nfrac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy='quantile')\nprint(brier_score_loss(y,p), log_loss(y,p))\n# Fit calibration only within training/cross-fitting; evaluate on locked data.\ncal = CalibratedClassifierCV(model, method='sigmoid', cv=5)`,R:`library(rms)\n# Out-of-sample predictions p\ncal <- glm(y ~ qlogis(p), family=binomial())\ncoef(cal)  # ideal intercept 0, slope 1\nmean((p-y)^2)\n# val.prob(p, y) provides calibration summaries/plot.`});
  seeAlso(ch,[['diagnostics','diagnostic-performance','Diagnostic performance'],['concepts','calibration','Model calibration'],['diagnostics','validation-leakage','Validation without leakage'],['diagnostics','confidence-intervals','Confidence intervals']]);
}
