// Bespoke lesson: expectation, variance, likelihood, MLE and shrinkage.
import { header, figure, slider, select, stats, seeAlso, tip, untip } from '../lib/ui.js';
import { frame, cat, css, ink, muted } from '../lib/plot.js';
import { rng, mean, sd } from '../lib/data.js';
import { lessonNav, chapter, prose, rung, worked, quiz, cards, table, code, recap } from '../lib/lesson.js';
import { loadDiagnosticStudy, diagnosticStudyCard, pct } from './_shared.js';
const d3 = window.d3;

const variance = (a, population=false) => { const m=mean(a); return d3.sum(a,x=>(x-m)**2)/(a.length-(population?0:1)); };
const covariance = (a,b) => { const ma=mean(a),mb=mean(b); return d3.sum(a,(x,i)=>(x-ma)*(b[i]-mb))/(a.length-1); };
const corr = (a,b) => covariance(a,b)/(sd(a)*sd(b));
const quantile = (a,q) => d3.quantileSorted(a.slice().sort(d3.ascending),q);
const logLik = (p,x,n) => x*Math.log(p)+(n-x)*Math.log(1-p);

export default async function render(main){
  const study=await loadDiagnosticStudy();
  header(main,'Expectation, variance and estimation','An estimator turns a sample into a claim about an unknown population quantity. Its quality is not described by bias alone: <b>error = systematic bias + sampling variance</b>, and a small amount of shrinkage can reduce total error.');
  lessonNav(main);
  diagnosticStudyCard(main,study,'<b>Question for this page:</b> how do transformations change summary statistics, and what makes an estimate of detection probability reliable?');

  let ch=chapter(main,'what','What are expectation and estimation?','Expectation describes a random variable; an estimator uses observed data to learn an unknown parameter.');
  prose(ch,'<p><b>Expectation E[X]</b> is a probability-weighted long-run average. <b>Variance Var(X)</b> is the expected squared distance from that average. An <b>estimator</b> is a rule such as the sample mean or x/n; its realized output is an estimate.</p>');
  table(ch,[
    {t:'Parameter',m:'fixed but unknown population quantity',e:'true detection probability p'},
    {t:'Estimator',m:'random rule applied to a sample',e:'p̂ = detected replicates / n'},
    {t:'Bias',m:'E[estimate] − truth',e:'systematic error across repeated studies'},
    {t:'Variance',m:'spread of the estimator across studies',e:'instability at small n'},
    {t:'MSE',m:'E[(estimate − truth)²] = variance + bias²',e:'total squared estimation error'},
    {t:'Consistency',m:'estimate converges to truth as n grows',e:'p̂ for independent Bernoulli trials'},
  ],[['t','Term'],['m','Meaning'],['e','Diagnostic example']]);
  worked(ch,'One study versus repeated studies','<p>With 18 detections among 20 replicates, p̂=0.90. Bias and variance are not properties visible from that one number; they describe how the <i>procedure</i> behaves over hypothetical repetitions.</p>');

  ch=chapter(main,'why','Why do we need estimator properties?','A correct calculation can be too unstable to support a product decision.');
  prose(ch,'<p>An unbiased estimate can have enormous variance. A slightly biased estimate can have lower MSE and better predictions. This is the logic behind ridge regression, empirical Bayes, regularized methylation models and partial pooling across sites or targets.</p>');
  quiz(ch,'Does “unbiased” mean an estimate is usually close to truth?', '<p><b>No.</b> Unbiased means its long-run average equals truth. Individual estimates can still be very dispersed. MSE combines variance and squared bias.</p>');

  ch=chapter(main,'where','Where is it used?','Every quantitative diagnostic result is an estimate with a sampling process.');
  cards(ch,[
    {tag:'Analytical validation',title:'Sensitivity and specificity',body:'Binomial proportions estimate performance; intervals describe sampling uncertainty.'},
    {tag:'Methylation',title:'Region methylation fraction',body:'Methylated/total molecules estimate a proportion with coverage-dependent variance.'},
    {tag:'LoD',title:'Hit-rate curve',body:'Regression estimates detection probability as concentration changes.'},
    {tag:'Reproducibility',title:'Variance components',body:'Estimate contributions from lot, operator, instrument, day and residual noise.'},
    {tag:'Machine learning',title:'Regularized coefficients',body:'Shrinkage accepts bias to reduce unstable high-dimensional estimates.'},
    {tag:'Longitudinal MRD',title:'Tumor fraction trajectory',body:'Serial estimates contain both biological change and measurement error.'},
  ]);

  ch=chapter(main,'how','How it works','First understand transformations, then likelihood, then repeated-sample performance.');
  let rb=rung(ch,1,'Expectation and variance obey different transformation rules','<p>For Y=a+bX: E[Y]=a+bE[X], Var(Y)=b²Var(X), and SD(Y)=|b|SD(X). Adding a constant moves location but not spread; multiplying changes both.</p>');
  const f1=figure(rb,'Shift, rescale and recompute','The original values mimic a QC metric. Apply an offset or unit conversion and see which summaries change. Correlation uses a second fixed metric.');
  const base=[4.2,5.1,5.5,6.0,6.2,7.4,7.8,8.1,8.6,9.1], other=[10,12,13,13,15,17,17,19,20,22]; let offset=0,scale=1;
  slider(f1.controls,{label:'add offset a',min:-10,max:10,step:.5,value:offset,onInput:v=>{offset=v;paint1();}});
  slider(f1.controls,{label:'multiply by b',min:-3,max:3,step:.1,value:scale,fmt:v=>v.toFixed(1),onInput:v=>{scale=v;paint1();}});
  const s1=stats(f1.root),F=frame(f1.body,{width:820,height:300,x:[-25,35],y:[0,2],xLabel:'transformed QC value',yLabel:''}),pts=F.layer('pts');
  function paint1(){const y=base.map(x=>offset+scale*x);pts.selectAll('circle').data(y).join('circle').attr('cx',d=>F.x(d)).attr('cy',(d,i)=>F.y(.65+(i%2)*.3)).attr('r',6).attr('fill',cat(0)).attr('stroke',css('--surface')).on('mousemove',(e,d)=>tip(e,d.toFixed(2))).on('mouseleave',untip);s1.set({mean:mean(y).toFixed(2),median:d3.median(y).toFixed(2),SD:sd(y).toFixed(2),variance:variance(y).toFixed(2),'correlation with second metric':Number.isFinite(corr(y,other))?corr(y,other).toFixed(3):'undefined'});} paint1();
  quiz(rb,'If every measurement is 5 units too high, which of mean, median, SD and correlation must change?', '<p><b>Mean and median change.</b> SD and correlation are invariant to adding a constant. A unit conversion by positive factor changes mean, median and SD but not correlation.</p>');

  rb=rung(ch,2,'Likelihood asks which parameter best explains fixed data','<p>For x detections among n independent replicates, L(p)=p<sup>x</sup>(1−p)<sup>n−x</sup>. The MLE p̂=x/n maximizes this function.</p>');
  const f2=figure(rb,'Binomial likelihood and estimator behavior','Left: likelihood for one observed study. Controls also drive 2,000 repeated studies used to compare raw MLE with a smoothed estimate (x+1)/(n+2).');
  let truth=.1,n=10,observed=1;
  slider(f2.controls,{label:'true p for simulation',min:.01,max:.99,step:.01,value:truth,fmt:v=>v.toFixed(2),onInput:v=>{truth=v;paint2();}});
  slider(f2.controls,{label:'replicates n',min:2,max:100,step:1,value:n,onInput:v=>{n=v;observed=Math.min(observed,n);paint2();}});
  slider(f2.controls,{label:'observed detections x',min:0,max:100,step:1,value:observed,onInput:v=>{observed=Math.min(v,n);paint2();}});
  const s2=stats(f2.root),row=document.createElement('div');row.className='fig-row';f2.body.append(row);const a=document.createElement('div'),b=document.createElement('div');row.append(a,b);
  const L=frame(a,{width:470,height:320,x:[0,1],y:[0,1],xLabel:'candidate p',yLabel:'relative likelihood'}),H=frame(b,{width:470,height:320,x:[0,1],y:[0,10],xLabel:'estimate across repeated studies',yLabel:'density'}); const lc=L.layer('curve'),lm=L.layer('marks'),hist=H.layer('hist'),hm=H.layer('marks');
  function paint2(){observed=Math.min(observed,n);const grid=d3.range(.002,.999,.003),logs=grid.map(p=>logLik(p,observed,n)),mx=d3.max(logs),lik=grid.map((p,i)=>[p,Math.exp(logs[i]-mx)]);lc.selectAll('path').data([lik]).join('path').attr('fill',cat(0)).attr('fill-opacity',.15).attr('stroke',cat(0)).attr('stroke-width',2).attr('d',d3.area().x(d=>L.x(d[0])).y0(L.y(0)).y1(d=>L.y(d[1])));const mle=observed/n,smooth=(observed+1)/(n+2);lm.selectAll('line').data([{x:mle,c:0},{x:smooth,c:3}]).join('line').attr('x1',d=>L.x(d.x)).attr('x2',d=>L.x(d.x)).attr('y1',0).attr('y2',L.h).attr('stroke',d=>cat(d.c)).attr('stroke-width',2).attr('stroke-dasharray','4 3');const r=rng(1701+Math.round(truth*1000)+n),raw=[],shr=[];for(let j=0;j<2000;j++){let x=0;for(let i=0;i<n;i++)if(r()<truth)x++;raw.push(x/n);shr.push((x+1)/(n+2));}const bins=d3.bin().domain([0,1]).thresholds(25)(raw),maxD=d3.max(bins,d=>d.length/(2000*(d.x1-d.x0)));H.y.domain([0,maxD*1.12]);H.g.select('.axis.y').call(d3.axisLeft(H.y).ticks(4));hist.selectAll('rect').data(bins).join('rect').attr('x',d=>H.x(d.x0)+1).attr('width',d=>Math.max(1,H.x(d.x1)-H.x(d.x0)-2)).attr('y',d=>H.y(d.length/(2000*(d.x1-d.x0)))).attr('height',d=>H.y(0)-H.y(d.length/(2000*(d.x1-d.x0)))).attr('fill',cat(0)).attr('fill-opacity',.65);hm.selectAll('line').data([{x:truth,c:2},{x:mean(raw),c:0},{x:mean(shr),c:3}]).join('line').attr('x1',d=>H.x(d.x)).attr('x2',d=>H.x(d.x)).attr('y1',0).attr('y2',H.h).attr('stroke',d=>cat(d.c)).attr('stroke-width',2);const mseRaw=mean(raw.map(v=>(v-truth)**2)),mseShr=mean(shr.map(v=>(v-truth)**2));s2.set({'observed MLE':mle.toFixed(3),'observed smoothed':smooth.toFixed(3),'MLE bias':(mean(raw)-truth).toFixed(4),'MLE variance':variance(raw,true).toFixed(4),'MLE MSE':mseRaw.toFixed(4),'smoothed MSE':mseShr.toFixed(4)});} paint2();
  worked(rb,'Why the MLE can be absurd at small n','<p>After 3 detections in 3 trials, p̂=1: the fitted model says failure is impossible. The smoothed estimate (3+1)/(3+2)=0.80 accepts bias to avoid the boundary.</p>');

  rb=rung(ch,3,'Separate bias, variance and total error','<p>Bias=E[p̂]−p. Variance=E[(p̂−E[p̂])²]. MSE=variance+bias². The raw binomial MLE is unbiased, but shrinkage can have lower MSE near boundaries or with small n.</p>');
  rb=rung(ch,4,'Ask whether the parameter is identifiable and transportable','<p>An estimator cannot recover information absent from the data. If tumor fraction and capture efficiency only appear as a product, they cannot be separately learned without calibration data or stronger assumptions.</p>');

  ch=chapter(main,'pitfalls','Pitfalls','Estimator quality is conditional on the model and sampling design.');
  cards(ch,[
    {tag:'Boundary',title:'p̂ is 0 or 1',body:'Small n produces extreme MLEs and zero plug-in variance. Use exact/Wilson intervals or principled shrinkage.'},
    {tag:'Bias',title:'Unbiased becomes the only goal',body:'A noisy unbiased estimator can predict worse than a stable slightly biased one. Compare MSE and calibration.'},
    {tag:'Dependence',title:'Replicates are treated as independent',body:'Technical replicates or repeated patients reduce effective sample size. Model clusters.'},
    {tag:'Identifiability',title:'Multiple mechanisms fit equally well',body:'External calibration, orthogonal measurement or constraints are needed.'},
  ]);

  ch=chapter(main,'recap','Recap','Judge an estimator over repeated samples, not by one convenient result.');
  recap(ch,['<b>Expectation</b> is a long-run probability-weighted mean.','<b>Shift:</b> changes location, not SD or correlation.','<b>Scale:</b> multiplies SD by |b| and variance by b².','<b>MLE:</b> maximizes the likelihood of observed data.','<b>MSE = variance + bias²:</b> shrinkage may improve total error.','<b>Identifiability:</b> no estimator recovers distinctions the data do not contain.']);
  code(ch,{Python:`import numpy as np\nrng=np.random.default_rng(1701)\np,n,R=.1,10,100000\nx=rng.binomial(n,p,R)\nmle=x/n\nsmoothed=(x+1)/(n+2)\nfor name,est in [('MLE',mle),('smoothed',smoothed)]:\n    bias=est.mean()-p\n    var=est.var()\n    mse=np.mean((est-p)**2)\n    print(name,bias,var,mse)`,R:`set.seed(1701)\np <- .1; n <- 10; R <- 100000\nx <- rbinom(R,n,p)\nmle <- x/n\nsmoothed <- (x+1)/(n+2)\nscore <- function(z)c(bias=mean(z)-p,variance=var(z),mse=mean((z-p)^2))\nrbind(MLE=score(mle),smoothed=score(smoothed))`});
  seeAlso(ch,[['diagnostics','distributions-sampling','Distributions and sampling'],['diagnostics','confidence-intervals','Confidence intervals'],['concepts','regularization','Regularisation'],['diagnostics','hierarchical-repeated','Hierarchical models']]);
}
