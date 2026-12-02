// Bespoke lesson: bootstrap uncertainty and randomization/permutation inference.
import { header, figure, slider, select, button, stats, seeAlso, tip, untip } from '../lib/ui.js';
import { frame, cat, css, ink, ink2, muted } from '../lib/plot.js';
import { rng, mean, sd } from '../lib/data.js';
import { lessonNav, chapter, prose, rung, worked, quiz, cards, table, code, recap } from '../lib/lesson.js';
import { loadDiagnosticStudy, diagnosticStudyCard, pct } from './_shared.js';
const d3=window.d3;
const fmt2=x=>x.toFixed(2), quantile=(a,q)=>d3.quantile(a.slice().sort(d3.ascending),q);
const fmtP=p=>p<.001?'< 0.001':p.toFixed(3);

function clusteredData(seed,patients=80,visits=3,icc=.65,effect=.35){
  const r=rng(seed),out=[];
  for(let i=0;i<patients;i++){
    const site=i%3,caseStatus=i%2;
    const patient=r.normal(0,Math.sqrt(icc));
    for(let v=0;v<visits;v++) out.push({patient:i,visit:v,site,y:effect*caseStatus+patient+r.normal(0,Math.sqrt(1-icc)),group:caseStatus});
  }
  return out;
}
function difference(rows){const a=rows.filter(x=>x.group===1).map(x=>x.y),b=rows.filter(x=>x.group===0).map(x=>x.y);return mean(a)-mean(b);}
function bootstrap(rows,B,unit,seed){
  const r=rng(seed),out=[],ids=[...new Set(rows.map(x=>x.patient))];
  for(let b=0;b<B;b++){
    let sample=[];
    if(unit==='row') for(let i=0;i<rows.length;i++) sample.push(rows[r.int(rows.length)]);
    else for(let i=0;i<ids.length;i++){const id=ids[r.int(ids.length)];sample.push(...rows.filter(x=>x.patient===id));}
    out.push(difference(sample));
  }
  return out.filter(Number.isFinite);
}
function shuffledDifference(rows,mode,r){
  const copy=rows.map(x=>({...x}));
  if(mode==='unrestricted'){
    const labels=r.shuffle(copy.map(x=>x.group));copy.forEach((x,i)=>x.group=labels[i]);
  }else{
    for(const site of [...new Set(copy.map(x=>x.site))]){const at=copy.map((x,i)=>x.site===site?i:-1).filter(i=>i>=0),labs=r.shuffle(at.map(i=>copy[i].group));at.forEach((i,j)=>copy[i].group=labs[j]);}
  }
  return difference(copy);
}

export default async function render(main){
  const study=await loadDiagnosticStudy();
  header(main,'Bootstrap and permutation tests','Resampling replaces difficult probability calculations with repeated, design-respecting transformations of the observed data. The bootstrap approximates <b>sampling uncertainty</b>; permutation approximates a <b>null distribution</b>. Their validity depends less on the number of repetitions than on resampling the right unit.');
  lessonNav(main);
  diagnosticStudyCard(main,study,'<b>Question for this page:</b> when patients contribute repeated specimens across sites, what may be resampled or relabeled without inventing independent information?');

  let ch=chapter(main,'what','What are resampling methods?','Use the empirical data as a stand-in for repeated sampling—but preserve the study design.');
  table(ch,[
    {m:'Nonparametric bootstrap',op:'sample observational units with replacement',target:'sampling distribution, SE, bias, CI'},
    {m:'Cluster bootstrap',op:'sample whole patients/sites with replacement',target:'uncertainty with dependent rows'},
    {m:'Stratified bootstrap',op:'resample within outcome/site strata',target:'preserve design composition'},
    {m:'Permutation test',op:'rearrange labels allowed to exchange under H₀',target:'null distribution and p-value'},
    {m:'Parametric bootstrap',op:'simulate from a fitted probability model',target:'model-based sampling behavior'},
  ],[['m','Method'],['op','Repeated operation'],['target','What it estimates']]);
  prose(ch,'<p>Bootstrap and permutation are not synonyms. A bootstrap replicate mimics a new sample from a population by sampling <b>with replacement</b>. A permutation replicate enforces a null hypothesis by relabeling observations <b>without replacement</b>, and is exact only when those labels are exchangeable under the null and design.</p>');
  worked(ch,'The interview distinction','<p><b>Bootstrap question:</b> “How variable would this estimator be across new samples?” <b>Permutation question:</b> “How extreme is this statistic compared with label arrangements allowed by H₀?” The bootstrap distribution is usually centered near the observed estimate; the permutation distribution is centered near the null.</p>');

  ch=chapter(main,'why','Why do we need resampling?','Many useful estimators have complicated, unstable or unknown analytic sampling distributions.');
  prose(ch,'<p>AUC differences, optimized thresholds, medians, multi-stage pipelines and patient-level longitudinal summaries may not have a trustworthy closed-form SE. Resampling can propagate the whole analysis—<b>including feature selection and tuning when appropriate</b>—provided the replicate represents how new data would actually arise.</p>');
  quiz(ch,'Does increasing from 1,000 to 100,000 bootstrap replicates fix a row-level bootstrap applied to repeated visits?','<p><b>No.</b> More replicates reduce Monte Carlo noise around the wrong answer. The unit must be the independent patient (or a higher cluster if that is how sampling occurred).</p>');

  ch=chapter(main,'where','Where is it used?','Resampling is most valuable where dependence or pipeline complexity makes textbook formulas fragile.');
  cards(ch,[
    {tag:'Performance',title:'AUC or sensitivity difference',body:'Paired patient bootstrap preserves the fact that two assays evaluated the same specimens.'},
    {tag:'Thresholds',title:'Uncertainty after threshold selection',body:'Repeat selection inside each development replicate; evaluate on untouched validation data.'},
    {tag:'Longitudinal',title:'Serial ctDNA summaries',body:'Resample patients with all timepoints together—not individual draws.'},
    {tag:'Sites',title:'Generalization across laboratories',body:'A site bootstrap targets a population of sites; a patient bootstrap conditional on observed sites answers a different question.'},
    {tag:'Small samples',title:'Exact randomization inference',body:'Enumerate allowed assignments when the original experiment randomized only a few units.'},
    {tag:'ML pipeline',title:'Optimism and stability',body:'Nested resampling estimates performance while keeping preprocessing, tuning and selection inside training folds.'},
  ]);

  ch=chapter(main,'how','How it works','Choose the target, statistic, independent unit and legal transformations before choosing B.');
  let rb=rung(ch,1,'The bootstrap approximates a sampling distribution','<p>Given n independent units, draw n units with replacement, calculate the statistic, and repeat B times. The replicate SD estimates the statistic’s SE; percentile or bias-corrected intervals use distribution quantiles. Roughly 63.2% of distinct units appear in one ordinary bootstrap sample because 1−(1−1/n)<sup>n</sup>≈0.632.</p>');
  worked(rb,'Patient bootstrap for a sensitivity interval','<p>For each replicate, sample patients with replacement, carry each selected patient’s specimens and truth label together, then recompute sensitivity. If one patient is selected twice, their entire record appears twice. The bootstrap is over patients—not detected molecules, targets or database rows.</p>');

  rb=rung(ch,2,'Dependence makes the resampling unit visible','<p>The lab creates 80 patients with three visits each. Measurements within a patient share a random effect. Compare a naive 240-row bootstrap with a cluster bootstrap of 80 whole patients.</p>');
  const f1=figure(rb,'Bootstrap unit laboratory','The same data are bootstrapped two ways. Histograms show distributions of the case–control mean difference; vertical lines mark 95% percentile intervals.');
  let icc=.65,B=1500,seed=42;
  slider(f1.controls,{label:'within-patient ICC',min:0,max:.95,step:.05,value:icc,fmt:v=>v.toFixed(2),onInput:v=>{icc=v;paint1();}});
  select(f1.controls,{label:'bootstrap replicates',value:String(B),options:[['300','300'],['1000','1,000'],['1500','1,500'],['5000','5,000']],onChange:v=>{B=+v;paint1();}});
  button(f1.controls,'New synthetic study',()=>{seed++;paint1();},true);
  const s1=stats(f1.root),F=frame(f1.body,{width:840,height:360,x:[-1,1.6],y:[0,1],xLabel:'bootstrapped mean difference',yLabel:'relative frequency'}),l1=F.layer('hist');
  function paint1(){const rows=clusteredData(seed,80,3,icc),row=bootstrap(rows,B,'row',seed+10),cluster=bootstrap(rows,B,'patient',seed+20),all=[...row,...cluster],extent=d3.extent(all),bins=x=>d3.bin().domain(extent).thresholds(32)(x),sets=[{name:'row bootstrap',x:row,c:cat(3)},{name:'patient bootstrap',x:cluster,c:cat(0)}],bd=sets.map(z=>({...z,b:bins(z.x)})),mx=d3.max(bd.flatMap(z=>z.b),x=>x.length);F.x.domain(extent);F.svg.select('.x-axis').call(d3.axisBottom(F.x));l1.selectAll('g.dist').data(bd).join(enter=>{const g=enter.append('g').attr('class','dist');g.append('g').attr('class','bars');g.append('g').attr('class','ci');return g;}).each(function(z,zi){const g=d3.select(this);g.select('.bars').selectAll('rect').data(z.b).join('rect').attr('x',b=>F.x(b.x0)).attr('width',b=>Math.max(1,F.x(b.x1)-F.x(b.x0)-1)).attr('y',b=>F.y((b.length/mx)*(zi?1:.92))).attr('height',b=>F.h-F.y((b.length/mx)*(zi?1:.92))).attr('fill',z.c).attr('fill-opacity',zi?.38:.28).on('mousemove',(e,b)=>tip(e,`${z.name}<br>${b.x0.toFixed(2)}–${b.x1.toFixed(2)}: ${b.length}`)).on('mouseleave',untip);const qs=[quantile(z.x,.025),quantile(z.x,.975)];g.select('.ci').selectAll('line').data(qs).join('line').attr('x1',x=>F.x(x)).attr('x2',x=>F.x(x)).attr('y1',zi?0:12).attr('y2',F.h).attr('stroke',z.c).attr('stroke-width',2).attr('stroke-dasharray','4 3');});const rowSE=sd(row),clSE=sd(cluster);s1.set({'observed difference':fmt2(difference(rows)),'row-bootstrap SE':fmt2(rowSE),'patient-bootstrap SE':fmt2(clSE),'naive / cluster SE':fmt2(rowSE/clSE),'patient 95% interval':`${fmt2(quantile(cluster,.025))} to ${fmt2(quantile(cluster,.975))}`});}paint1();
  quiz(rb,'What happens as ICC approaches zero?','<p>Rows within a patient become nearly independent, so the two SEs converge. With positive ICC, pretending visits are independent usually makes uncertainty too small.</p>');

  rb=rung(ch,3,'Permutation requires exchangeability','<p>Under a sharp null, labels may be permuted only among units whose joint distribution would be unchanged by the swap. Randomization supplies the strongest justification: reproduce the original assignment mechanism. In observational data, unrestricted label swapping is often invalid because sites, batches or covariates differ.</p>');
  const f2=figure(rb,'Exchangeability stress test','Sites have different baselines and different case prevalence, but no within-site case effect. Compare unrestricted label permutation with permutation constrained within site.');
  let imbalance=.75,B2=2000,seed2=17,mode='both';
  slider(f2.controls,{label:'site–outcome imbalance',min:.5,max:.95,step:.05,value:imbalance,fmt:v=>v.toFixed(2),onInput:v=>{imbalance=v;paint2();}});
  select(f2.controls,{label:'Show',value:mode,options:[['both','Both nulls'],['unrestricted','Unrestricted only'],['within','Within-site only']],onChange:v=>{mode=v;paint2();}});
  button(f2.controls,'New study',()=>{seed2++;paint2();},true);
  const s2=stats(f2.root),G=frame(f2.body,{width:840,height:340,x:[-2,2],y:[0,1],xLabel:'permuted case–control difference under H₀',yLabel:'relative frequency'}),l2=G.layer('perm');
  function confounded(seed){const r=rng(seed),out=[];for(let i=0;i<180;i++){const site=i<60?0:i<120?1:2,p=site===0?1-imbalance:site===2?imbalance:.5,group=r()<p?1:0,y=(site-1)*.9+r.normal(0,.75);out.push({patient:i,site,group,y});}return out;}
  function paint2(){const rows=confounded(seed2),obs=difference(rows),r=rng(seed2+100),u=[],w=[];for(let b=0;b<B2;b++){u.push(shuffledDifference(rows,'unrestricted',r));w.push(shuffledDifference(rows,'within',r));}const sets=[{id:'unrestricted',x:u,c:cat(3)},{id:'within site',x:w,c:cat(0)}].filter(z=>mode==='both'||(mode==='within'?z.id==='within site':z.id==='unrestricted')),all=sets.flatMap(z=>z.x),extent=d3.extent([...all,obs]),bin=d3.bin().domain(extent).thresholds(36),bd=sets.map(z=>({...z,b:bin(z.x)})),mx=d3.max(bd.flatMap(z=>z.b),x=>x.length);G.x.domain(extent);G.svg.select('.x-axis').call(d3.axisBottom(G.x));l2.selectAll('g.dist').data(bd,d=>d.id).join(enter=>enter.append('g').attr('class','dist'),update=>update,exit=>exit.remove()).each(function(z,zi){d3.select(this).selectAll('rect').data(z.b).join('rect').attr('x',b=>G.x(b.x0)).attr('width',b=>Math.max(1,G.x(b.x1)-G.x(b.x0)-1)).attr('y',b=>G.y(b.length/mx)).attr('height',b=>G.h-G.y(b.length/mx)).attr('fill',z.c).attr('fill-opacity',sets.length===1?.5:.32);});l2.selectAll('line.obs').data([obs]).join('line').attr('class','obs').attr('x1',G.x(obs)).attr('x2',G.x(obs)).attr('y1',0).attr('y2',G.h).attr('stroke',ink()).attr('stroke-width',2.5);const pu=(1+u.filter(x=>Math.abs(x)>=Math.abs(obs)).length)/(B2+1),pw=(1+w.filter(x=>Math.abs(x)>=Math.abs(obs)).length)/(B2+1);s2.set({'observed crude difference':fmt2(obs),'unrestricted p':fmtP(pu),'within-site p':fmtP(pw),'null is true within every site':'yes','permutations':B2.toLocaleString()});}paint2();

  rb=rung(ch,4,'Turn replicates into uncertainty or a p-value','<p>Bootstrap SE is the SD across replicate estimates. A percentile 95% interval takes the 2.5th and 97.5th percentiles; BCa adjusts for bias and skew. A permutation p-value is (1 + number of permuted statistics at least as extreme)/(B + 1), so it is never reported as zero.</p>');
  worked(rb,'Monte Carlo resolution','<p>With B=999 random permutations, the smallest possible corrected p-value is 1/1000=0.001. More permutations improve numerical resolution, but do not create more biological samples or validate exchangeability.</p>');

  rb=rung(ch,5,'Resample the whole analysis when estimating pipeline performance','<p>If normalization, feature selection, threshold optimization or hyperparameter tuning used all data before resampling, information has leaked. Every data-dependent step belongs inside each training replicate. A final locked cohort should remain untouched until the pipeline is frozen.</p>');

  ch=chapter(main,'pitfalls','Pitfalls','The most dangerous errors are design errors, not insufficient B.');
  cards(ch,[
    {tag:'Unit',title:'Rows bootstrapped as patients',body:'Repeated visits, aliquots and targets share variation. Resample the independent cluster.'},
    {tag:'Pairing',title:'Assays resampled separately',body:'When assays use the same patient, resample the paired record together.'},
    {tag:'Exchangeability',title:'Labels shuffled across sites',body:'Restricted permutations must reproduce blocking, matching or randomization.'},
    {tag:'Small n',title:'Empirical distribution lacks rare cases',body:'The bootstrap cannot invent unobserved heterogeneity; tail and subgroup estimates can fail.'},
    {tag:'Statistic',title:'Non-smooth estimator',body:'Maxima, hard threshold selection and boundary estimates may need specialized or parametric methods.'},
    {tag:'Leakage',title:'Selection performed once globally',body:'Repeat all learned preprocessing and selection inside the resampling loop.'},
    {tag:'Sites',title:'Wrong generalization target',body:'Patient bootstrap conditions on sites; site bootstrap targets new sites and needs enough sites.'},
    {tag:'Precision',title:'p = 0 from finite permutations',body:'Use the plus-one correction and report B; finite Monte Carlo has finite resolution.'},
  ]);

  ch=chapter(main,'recap','Recap','Resampling is a simulation of the design, not merely repeated random code.');
  recap(ch,['<b>Bootstrap:</b> sample units with replacement to approximate estimator variability.','<b>Permutation:</b> rearrange labels allowed under H₀ to approximate a null distribution.','<b>Unit:</b> patient, specimen, site or randomized cluster—match how independent information entered.','<b>Dependence:</b> preserve pairs, repeated visits, strata and blocks.','<b>Pipeline:</b> redo every learned step within each training replicate.','<b>B:</b> controls Monte Carlo error and p-value resolution; it cannot repair a bad design.']);
  code(ch,{Python:`import numpy as np\nrng = np.random.default_rng(7)\npatient_ids = df.patient_id.unique()\nboot = []\nfor _ in range(5000):\n    ids = rng.choice(patient_ids, len(patient_ids), replace=True)\n    b = pd.concat([df[df.patient_id.eq(i)] for i in ids],\n                  ignore_index=True)\n    boot.append(statistic(b))\nci = np.quantile(boot, [.025, .975])`,R:`set.seed(7)\nids <- unique(df$patient_id)\nboot <- replicate(5000, {\n  draw <- sample(ids, length(ids), replace=TRUE)\n  b <- do.call(rbind, lapply(draw, function(i) df[df$patient_id==i,]))\n  statistic(b)\n})\nquantile(boot, c(.025, .975))`});
  seeAlso(ch,[['diagnostics','testing-power','Hypothesis testing and power'],['diagnostics','confidence-intervals','Confidence intervals'],['diagnostics','hierarchical-repeated','Hierarchical models'],['diagnostics','validation-leakage','Validation without leakage']]);
}
