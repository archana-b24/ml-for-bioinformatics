// Bespoke lesson: diagnostic performance, thresholds, ROC/PR and prevalence transport.
import { header, figure, slider, select, checkbox, stats, legend, seeAlso, tip, untip, el } from '../lib/ui.js';
import { frame, cat, css, ink, ink2, muted } from '../lib/plot.js';
import { lessonNav, chapter, prose, rung, worked, quiz, cards, table, code, recap } from '../lib/lesson.js';
import { loadDiagnosticStudy, diagnosticStudyCard, pct } from './_shared.js';
const d3=window.d3;
const div=(a,b)=>b?a/b:NaN, fmt=x=>Number.isFinite(x)?x.toFixed(3):'undefined';
function counts(rows,t){let tp=0,fp=0,tn=0,fn=0;for(const d of rows){const pred=d.score>=t;if(pred&&d.cancer)tp++;else if(pred)fp++;else if(d.cancer)fn++;else tn++;}return{tp,fp,tn,fn};}
function metrics(c){const sens=div(c.tp,c.tp+c.fn),spec=div(c.tn,c.tn+c.fp),ppv=div(c.tp,c.tp+c.fp),npv=div(c.tn,c.tn+c.fn),acc=div(c.tp+c.tn,c.tp+c.fp+c.tn+c.fn),bal=(sens+spec)/2,f1=div(2*c.tp,2*c.tp+c.fp+c.fn),lrp=div(sens,1-spec),lrn=div(1-sens,spec);return{sens,spec,ppv,npv,acc,bal,f1,lrp,lrn};}
function curve(rows){const thresholds=[Infinity,...rows.map(d=>d.score).sort((a,b)=>b-a),-Infinity];return thresholds.map(t=>{const c=counts(rows,t),m=metrics(c);return{t,c,...m,fpr:1-m.spec,recall:m.sens,precision:Number.isFinite(m.ppv)?m.ppv:1};});}
function auc(points,x,y){const s=points.slice().sort((a,b)=>a[x]-b[x]);let z=0;for(let i=1;i<s.length;i++)z+=(s[i][x]-s[i-1][x])*(s[i][y]+s[i-1][y])/2;return z;}

export default async function render(main){
  const study=await loadDiagnosticStudy(),all=study.patients,locked=all.filter(d=>d.cohort==='locked_validation'&&!d.no_call),dev=all.filter(d=>d.cohort==='development'&&!d.no_call),external=all.filter(d=>d.cohort==='external'&&!d.no_call),lo=d3.min(all,d=>d.score),hi=d3.max(all,d=>d.score);
  header(main,'Diagnostic performance','Diagnostic performance is not one number. It is a set of <b>conditional probabilities tied to a threshold, population, reference standard and handling of indeterminate results</b>. Sensitivity and specificity describe test behavior by disease status; predictive values describe what a result means in a population.');
  lessonNav(main);
  diagnosticStudyCard(main,study,'<b>Question for this page:</b> how does a locked score threshold trade missed cancers against false positives, and how do prevalence and no-calls change interpretation?');

  let ch=chapter(main,'what','What is diagnostic performance?','Count outcomes against an independently established target condition, then name every denominator.');
  table(ch,[
    {m:'Sensitivity / TPR',f:'TP/(TP+FN)',q:'Among diseased, how many test positive?',dep:'spectrum and threshold'},
    {m:'Specificity / TNR',f:'TN/(TN+FP)',q:'Among non-diseased, how many test negative?',dep:'spectrum and threshold'},
    {m:'PPV / precision',f:'TP/(TP+FP)',q:'Among positives, how many are diseased?',dep:'prevalence + sens/spec'},
    {m:'NPV',f:'TN/(TN+FN)',q:'Among negatives, how many are non-diseased?',dep:'prevalence + sens/spec'},
    {m:'FPR',f:'FP/(FP+TN)=1−specificity',q:'Among non-diseased, how many test positive?',dep:'threshold'},
    {m:'FNR',f:'FN/(FN+TP)=1−sensitivity',q:'Among diseased, how many test negative?',dep:'threshold'},
  ],[['m','Metric'],['f','Formula'],['q','Conditional question'],['dep','Depends on']]);
  worked(ch,'A 2×2 table with explicit denominators','<p>Among 100 cancers, 85 are detected: sensitivity=85/100=<b>85%</b>. Among 900 controls, 18 test positive: specificity=882/900=<b>98%</b>. PPV is 85/(85+18)=<b>82.5%</b> in this 10%-prevalence study. The same sensitivity/specificity in a 1%-prevalence setting yields far lower PPV.</p>');
  quiz(ch,'Is false-positive rate 18/103 because 103 people tested positive?','<p><b>No.</b> 18/103 is the false-discovery proportion, 1−PPV. False-positive rate conditions on non-disease: 18/900=2%.</p>');

  ch=chapter(main,'why','Why are several metrics necessary?','The same classifier can look excellent or poor depending on the decision and population.');
  prose(ch,'<p>Accuracy can be 99% for a useless always-negative classifier when prevalence is 1%. ROC AUC averages ranking across every threshold, including clinically irrelevant regions. PPV moves sharply with prevalence. A useful report therefore connects discrimination, an operating point, calibration, uncertainty and consequences.</p>');
  table(ch,[
    {metric:'Accuracy',good:'overall correctness when class mix reflects use',trap:'dominated by majority class'},
    {metric:'Balanced accuracy',good:'equal average of sensitivity/specificity',trap:'does not reflect actual predictive value'},
    {metric:'ROC AUC',good:'threshold-free ranking probability',trap:'can hide poor low-FPR behavior'},
    {metric:'PR AUC',good:'positive-class retrieval under imbalance',trap:'baseline equals prevalence; not transport-invariant'},
    {metric:'Likelihood ratios',good:'update pretest odds',trap:'vary with spectrum and threshold'},
  ],[['metric','Summary'],['good','Useful for'],['trap','Main trap']]);

  ch=chapter(main,'where','Where does performance enter the assay lifecycle?','Different phases need different denominators and claims.');
  cards(ch,[
    {tag:'Development',title:'Choose features and threshold',body:'Estimate optimistically unless selection is nested; use resampling and holdout design.'},
    {tag:'Locked validation',title:'Estimate prespecified performance',body:'Freeze pipeline, threshold, endpoints, exclusions and analysis before labels are opened.'},
    {tag:'External',title:'Test transportability',body:'New sites, stages, subtypes and workflows reveal spectrum and technical shifts.'},
    {tag:'Analytical',title:'LoD and interference',body:'Hit rates by concentration are not clinical sensitivity by patient.'},
    {tag:'Subgroups',title:'Stage and tumor type',body:'Report denominators and intervals; sparse strata produce unstable estimates.'},
    {tag:'Operations',title:'No-call and turnaround',body:'Clinical utility includes failures, repeats, sample sufficiency and actionability.'},
  ]);

  ch=chapter(main,'how','How it works','Move from one score threshold to curves and then transport the operating point to intended use.');
  let rb=rung(ch,1,'Build the confusion matrix at a locked threshold','<p>A continuous score becomes a call only after choosing threshold t. Raising t typically increases specificity and PPV while decreasing sensitivity; the best trade-off depends on harms, prevalence and downstream confirmation.</p>');
  const f1=figure(rb,'Locked-cohort operating-point explorer','Move the threshold on the synthetic locked-validation cohort. The score distributions, 2×2 counts and metrics update together.');
  let threshold=d3.quantile(dev.map(d=>d.score).sort(d3.ascending),.82),cohort='locked',includeNoCalls=false;
  slider(f1.controls,{label:'positive if score ≥',min:lo,max:hi,step:.02,value:threshold,fmt:v=>v.toFixed(2),onInput:v=>{threshold=v;paint1();}});
  select(f1.controls,{label:'Cohort',value:cohort,options:[['development','Development'],['locked','Locked validation'],['external','External']],onChange:v=>{cohort=v;paint1();}});
  checkbox(f1.controls,{label:'count no-calls as errors',checked:includeNoCalls,onChange:v=>{includeNoCalls=v;paint1();}});
  const s1=stats(f1.root),F=frame(f1.body,{width:840,height:340,x:[lo,hi],y:[0,1],xLabel:'diagnostic score',yLabel:'relative density'}),l1=F.layer('dist');
  function rows1(){const base=cohort==='development'?all.filter(d=>d.cohort==='development'):cohort==='external'?all.filter(d=>d.cohort==='external'):all.filter(d=>d.cohort==='locked_validation');return includeNoCalls?base:base.filter(d=>!d.no_call);}
  function paint1(){const rows=rows1(),callable=rows.filter(d=>!d.no_call),c=counts(callable,threshold);if(includeNoCalls)for(const d of rows.filter(d=>d.no_call)){if(d.cancer)c.fn++;else c.fp++;}const m=metrics(c),groups=[0,1].map(y=>({y,x:rows.filter(d=>d.cancer===y&&!d.no_call).map(d=>d.score)})),bin=d3.bin().domain([lo,hi]).thresholds(34),bd=groups.map(g=>({...g,b:bin(g.x)})),mx=d3.max(bd.flatMap(g=>g.b),b=>b.length)||1;l1.selectAll('g.hist').data(bd).join(enter=>enter.append('g').attr('class','hist')).each(function(g){d3.select(this).selectAll('rect').data(g.b).join('rect').attr('x',b=>F.x(b.x0)).attr('width',b=>Math.max(1,F.x(b.x1)-F.x(b.x0)-1)).attr('y',b=>F.y(b.length/mx)).attr('height',b=>F.h-F.y(b.length/mx)).attr('fill',cat(g.y)).attr('fill-opacity',.35);});l1.selectAll('line.threshold').data([threshold]).join('line').attr('class','threshold').attr('x1',F.x(threshold)).attr('x2',F.x(threshold)).attr('y1',0).attr('y2',F.h).attr('stroke',ink()).attr('stroke-width',3).attr('stroke-dasharray','5 3');s1.set({'TP / FN':`${c.tp} / ${c.fn}`,'FP / TN':`${c.fp} / ${c.tn}`,'sensitivity':pct(m.sens,1),'specificity':pct(m.spec,1),'PPV / NPV':`${pct(m.ppv,1)} / ${pct(m.npv,1)}`,'balanced accuracy':pct(m.bal,1),'no-calls':rows.filter(d=>d.no_call).length});}paint1();
  worked(rb,'No-call policy changes the claim','<p>A callable-only sensitivity excludes failed samples from its denominator. An intention-to-diagnose analysis may count non-evaluable cancers as false negatives and non-evaluable controls according to a prespecified conservative rule. Report both call rate and performance with an explicit disposition table.</p>');

  rb=rung(ch,2,'ROC and precision–recall summarize different conditionals','<p>ROC plots sensitivity versus FPR across thresholds; AUC is the probability a random case scores above a random control (with tie handling). PR plots PPV versus sensitivity and focuses on positive predictions, but its baseline and area depend on prevalence.</p>');
  const f2=figure(rb,'ROC and precision–recall threshold map','Left: ROC. Right: precision–recall. Both use the same locked cohort; the moving point is the threshold selected above.');
  const s2=stats(f2.root),row=el('div',{class:'fig-row'}),left=el('div'),right=el('div');row.append(left,right);f2.body.append(row);const R=frame(left,{width:470,height:350,x:[0,1],y:[0,1],xLabel:'false-positive rate',yLabel:'sensitivity'}),P=frame(right,{width:470,height:350,x:[0,1],y:[0,1],xLabel:'recall / sensitivity',yLabel:'precision / PPV'}),rl=R.layer('curve'),pl=P.layer('curve');
  function paint2(){const pts=curve(locked),m=metrics(counts(locked,threshold)),roc=pts.slice().sort((a,b)=>a.fpr-b.fpr),pr=pts.slice().sort((a,b)=>a.recall-b.recall);rl.selectAll('line.diag').data([0]).join('line').attr('class','diag').attr('x1',R.x(0)).attr('x2',R.x(1)).attr('y1',R.y(0)).attr('y2',R.y(1)).attr('stroke',muted()).attr('stroke-dasharray','4 3');rl.selectAll('path').data([roc]).join('path').attr('fill','none').attr('stroke',cat(0)).attr('stroke-width',3).attr('d',d3.line().x(d=>R.x(d.fpr)).y(d=>R.y(d.sens)));pl.selectAll('path').data([pr]).join('path').attr('fill','none').attr('stroke',cat(1)).attr('stroke-width',3).attr('d',d3.line().x(d=>P.x(d.recall)).y(d=>P.y(d.precision)));for(const [layer,fr,x,y] of [[rl,R,1-m.spec,m.sens],[pl,P,m.sens,m.ppv]])layer.selectAll('circle.op').data([0]).join('circle').attr('class','op').attr('cx',fr.x(x)).attr('cy',fr.y(y)).attr('r',7).attr('fill',cat(3)).attr('stroke',css('--surface')).attr('stroke-width',2);const prev=meanBool(locked,d=>d.cancer);pl.selectAll('line.base').data([prev]).join('line').attr('class','base').attr('x1',0).attr('x2',P.w).attr('y1',P.y(prev)).attr('y2',P.y(prev)).attr('stroke',muted()).attr('stroke-dasharray','4 3');s2.set({'ROC AUC':auc(roc,'fpr','sens').toFixed(3),'PR area (trapezoid)':auc(pr,'recall','precision').toFixed(3),'locked prevalence':pct(prev,1),'operating FPR':pct(1-m.spec,1),'operating sensitivity':pct(m.sens,1)});}paint2();
  function meanBool(rows,get){return rows.reduce((a,d)=>a+(get(d)?1:0),0)/rows.length;}

  rb=rung(ch,3,'Predictive values transport through Bayes’ rule','<p>At prevalence π, PPV=Se·π/[Se·π+(1−Sp)(1−π)] and NPV=Sp(1−π)/[(1−Se)π+Sp(1−π)]. Sensitivity/specificity may also shift with disease spectrum, but even if they remain fixed, PPV/NPV must change.</p>');
  const f3=figure(rb,'Prevalence transport calculator','Hold sensitivity and specificity at the current locked-cohort operating point, then change the intended-use prevalence. Counts are expected per 10,000 tested people.');
  let prevalence=.01,N=10000;
  slider(f3.controls,{label:'intended-use prevalence',min:.001,max:.5,step:.001,value:prevalence,fmt:v=>pct(v,1),onInput:v=>{prevalence=v;paint3();}});select(f3.controls,{label:'Population size',value:String(N),options:[['1000','1,000'],['10000','10,000'],['100000','100,000']],onChange:v=>{N=+v;paint3();}});
  const s3=stats(f3.root),H=frame(f3.body,{width:840,height:310,x:[0,.5],y:[0,1],xLabel:'population prevalence',yLabel:'predictive value'}),hl=H.layer('bayes');
  function paint3(){const m=metrics(counts(locked,threshold)),xs=d3.range(.001,.501,.002),ppv=p=>m.sens*p/(m.sens*p+(1-m.spec)*(1-p)),npv=p=>m.spec*(1-p)/((1-m.sens)*p+m.spec*(1-p));hl.selectAll('path').data([{f:ppv,c:cat(1)},{f:npv,c:cat(0)}]).join('path').attr('fill','none').attr('stroke',d=>d.c).attr('stroke-width',3).attr('d',d=>d3.line().x(x=>H.x(x)).y(x=>H.y(d.f(x)))(xs));hl.selectAll('circle').data([{y:ppv(prevalence),c:cat(1)},{y:npv(prevalence),c:cat(0)}]).join('circle').attr('cx',H.x(prevalence)).attr('cy',d=>H.y(d.y)).attr('r',6).attr('fill',d=>d.c).attr('stroke',css('--surface'));const cases=N*prevalence,controls=N-cases,tp=cases*m.sens,fp=controls*(1-m.spec);s3.set({'expected cancers':Math.round(cases),'true positives':Math.round(tp),'false positives':Math.round(fp),'PPV':pct(ppv(prevalence),1),'NPV':pct(npv(prevalence),1),'positives needing follow-up':Math.round(tp+fp)});}paint3();

  rb=rung(ch,4,'Thresholds belong to an intended-use decision','<p>Youden J=sensitivity+specificity−1 gives equal mathematical weight to errors, not necessarily equal clinical weight. Alternatives constrain minimum sensitivity/specificity, minimize expected harm, optimize net benefit, or reserve an indeterminate zone. Choose in development and lock before validation.</p>');
  worked(rb,'Low-prevalence screening','<p>When prevalence is low, even a small FPR creates many more false positives than true positives. Threshold design may prioritize very high specificity, use a confirmatory second stage, or target an enriched population. This is a workflow decision—not an AUC decision.</p>');

  rb=rung(ch,5,'Uncertainty and subgroup structure belong in the result','<p>Report binomial or cluster-aware intervals around the locked operating point. For paired tests, compare discordant patients. Subgroup estimates need denominators and multiplicity context; apparent stage or subtype differences may be noise or spectrum effects.</p>');
  quiz(rb,'An external cohort has the same sensitivity and specificity but lower prevalence. Which reported measures must change?','<p><b>PPV, NPV, positivity rate and accuracy can change.</b> Sensitivity and specificity are being held fixed in the question; predictive values condition on the result and therefore depend on the population mixture.</p>');

  ch=chapter(main,'pitfalls','Pitfalls','Performance inflates when labels, thresholds, exclusions or populations leak into evaluation.');
  cards(ch,[
    {tag:'Denominator',title:'FPR confused with 1−PPV',body:'FPR conditions on controls; false discovery conditions on positive calls.'},
    {tag:'Imbalance',title:'Accuracy reported alone',body:'An always-negative rule can look excellent for rare disease.'},
    {tag:'Threshold',title:'Operating point chosen on validation',body:'It converts validation into development and biases performance.'},
    {tag:'Prevalence',title:'Study PPV transported unchanged',body:'Recalculate predictive values for intended use and consider spectrum shifts.'},
    {tag:'Failures',title:'No-calls silently excluded',body:'Report call rate and prespecified disposition; failures may be informative.'},
    {tag:'Truth',title:'Imperfect reference treated as infallible',body:'Sensitivity/specificity are relative to the reference; discrepant resolution can bias.'},
    {tag:'Curves',title:'AUC substitutes for low-FPR performance',body:'Inspect the clinically relevant region and locked threshold.'},
    {tag:'Subgroups',title:'Tiny-stratum percentages',body:'Show counts and intervals; avoid ranking groups by unstable point estimates.'},
  ]);

  ch=chapter(main,'recap','Recap','Tie every metric to its conditioning event, threshold, cohort and denominator.');
  recap(ch,['<b>Sensitivity/specificity:</b> condition on disease status; PPV/NPV condition on test result.','<b>Threshold:</b> creates the confusion matrix and encodes an error trade-off.','<b>ROC:</b> ranking across thresholds; <b>PR:</b> positive retrieval and prevalence-dependent baseline.','<b>Transport:</b> predictive values change with prevalence; performance can also shift with spectrum/site.','<b>Failures:</b> no-calls and indeterminate results require a prespecified disposition and call-rate report.','<b>Validation:</b> freeze pipeline and threshold, report counts plus uncertainty, then examine external/subgroup behavior.']);
  code(ch,{Python:`from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score\ntn, fp, fn, tp = confusion_matrix(y, score >= threshold).ravel()\nsens = tp/(tp+fn); spec = tn/(tn+fp)\nppv = tp/(tp+fp); npv = tn/(tn+fn)\nprint(dict(tp=tp, fp=fp, tn=tn, fn=fn, sens=sens, spec=spec))\n# Keep threshold selection separate from locked validation.`,R:`call <- score >= threshold\ntab <- table(truth=factor(y, levels=c(0,1)), call=factor(call, levels=c(FALSE,TRUE)))\nsens <- tab[2,2] / sum(tab[2,])\nspec <- tab[1,1] / sum(tab[1,])\n# yardstick/pROC can compute curves; retain patient-level CIs and counts.`});
  seeAlso(ch,[['diagnostics','calibration-thresholds','Calibration and thresholds'],['diagnostics','confidence-intervals','Confidence intervals'],['diagnostics','agreement-truth','Agreement and imperfect truth'],['diagnostics','validation-leakage','Validation without leakage']]);
}
