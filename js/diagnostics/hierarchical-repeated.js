// Bespoke lesson: multilevel structure, partial pooling and repeated measures.
import { header, figure, slider, select, checkbox, button, stats, seeAlso, tip, untip } from '../lib/ui.js';
import { frame, cat, css, ink, ink2, muted } from '../lib/plot.js';
import { rng, mean, sd } from '../lib/data.js';
import { lessonNav, chapter, prose, rung, worked, quiz, cards, table, code, recap } from '../lib/lesson.js';
import { loadDiagnosticStudy, diagnosticStudyCard, pct } from './_shared.js';
const d3=window.d3;
const fmt=x=>(Math.abs(x)<.005?'0.00':x.toFixed(2));

function siteData(seed,J,nbar,tau,sigma=1){const r=rng(seed),rows=[],sites=[];for(let j=0;j<J;j++){const nj=Math.max(3,Math.round(nbar*(.35+1.3*r()))),truth=r.normal(0,tau),ys=[];for(let i=0;i<nj;i++){const y=truth+r.normal(0,sigma);ys.push(y);rows.push({site:j,y,truth});}sites.push({site:j,n:nj,truth,raw:mean(ys),se:sigma/Math.sqrt(nj)});}return{rows,sites};}
function shrink(sites,tau,sigma=1){return sites.map(d=>{const w=tau*tau/(tau*tau+sigma*sigma/d.n);return{...d,w,partial:w*d.raw};});}
function trajectories(seed,N,T,icc,slopeSD=.18){const r=rng(seed),rows=[];for(let i=0;i<N;i++){const intercept=r.normal(0,Math.sqrt(icc)),slope=-.25+r.normal(0,slopeSD);for(let t=0;t<T;t++)rows.push({patient:i,t,y:intercept+slope*t+r.normal(0,Math.sqrt(1-icc))});}return rows;}

export default async function render(main){
  const study=await loadDiagnosticStudy();
  header(main,'Hierarchical and repeated-measures models','Hierarchical models represent variation at each level where data arise—molecules within libraries, visits within patients, patients within sites, and runs across lots. They provide valid dependence-aware uncertainty and <b>partial pooling</b>: small groups borrow strength without being forced identical.');
  lessonNav(main);
  diagnosticStudyCard(main,study,'<b>Question for this page:</b> how do we estimate patient trajectories and site performance when observations share patients, batches and laboratories?');

  let ch=chapter(main,'what','What is a hierarchical model?','A model with parameters or errors organized across nested or crossed levels.');
  prose(ch,'<p>A random-intercept model for measurement y<sub>ij</sub> at visit j from patient i is y<sub>ij</sub>=β₀+β₁t<sub>ij</sub>+b<sub>0i</sub>+ε<sub>ij</sub>, with patient deviations b<sub>0i</sub>∼N(0,τ²) and visit noise ε<sub>ij</sub>∼N(0,σ²). Shared b<sub>0i</sub> makes visits from one patient correlated.</p>');
  table(ch,[
    {term:'Fixed effect',meaning:'population-level parameter shared across units',example:'average log-burden change per month'},
    {term:'Random intercept',meaning:'unit-specific baseline drawn from a population',example:'patient or site baseline'},
    {term:'Random slope',meaning:'unit-specific change over a covariate/time',example:'patient-specific clearance rate'},
    {term:'Variance component',meaning:'variation assigned to a hierarchy level',example:'between-site τ² versus within-site σ²'},
    {term:'Partial pooling',meaning:'group estimate shrunk toward population estimate by its information',example:'stabilize a site with n=8'},
    {term:'ICC',meaning:'correlation for two observations sharing a cluster',example:'τ²/(τ²+σ²) in a random-intercept model'},
  ],[['term','Term'],['meaning','Meaning'],['example','Diagnostic example']]);
  worked(ch,'Three strategies for site means','<p><b>No pooling:</b> estimate every site separately—flexible but noisy for small sites. <b>Complete pooling:</b> one mean—stable but hides real differences. <b>Partial pooling:</b> estimate a population distribution and shrink each site according to its n and between-site variation.</p>');

  ch=chapter(main,'why','Why do we need multilevel models?','Rows that share a source do not contribute independent information.');
  prose(ch,'<p>Ignoring correlation usually underestimates SEs. Using one average per patient preserves independence but discards timing and unequal information. Adding every patient as a fixed indicator consumes parameters and does not estimate a population of patient effects. A multilevel model uses all observations while separating variance levels.</p>');
  table(ch,[
    {rho:'0',m:'1.00',design:'repeats behave independently'},
    {rho:'0.2',m:'1.80',design:'five repeats contain ≈2.78 independent-observation equivalents'},
    {rho:'0.5',m:'3.00',design:'five repeats contain ≈1.67 equivalents'},
    {rho:'0.8',m:'4.20',design:'five repeats contain ≈1.19 equivalents'},
  ],[['rho','ICC ρ'],['m','Design effect 1+(5−1)ρ'],['design','Consequence for five repeats']]);
  quiz(ch,'Do 10 technical replicates from one specimen provide the same population evidence as 10 patients?','<p><b>No.</b> They estimate within-specimen repeatability and reduce measurement error for that specimen. They do not sample patient-to-patient biological heterogeneity.</p>');

  ch=chapter(main,'where','Where is it used?','Identify every grouping variable that creates shared causes or shared noise.');
  cards(ch,[
    {tag:'Longitudinal',title:'Visits within patients',body:'Random intercepts/slopes model baseline burden and individual trajectories.'},
    {tag:'Multisite',title:'Patients within laboratories',body:'Site effects estimate heterogeneity and stabilize small-site summaries.'},
    {tag:'Analytical',title:'Replicates within lots and runs',body:'Variance components partition repeatability, intermediate precision and reproducibility.'},
    {tag:'Sequencing',title:'Targets within libraries',body:'Shared extraction, depth and background create library-level dependence.'},
    {tag:'Reader studies',title:'Cases crossed with readers',body:'Both reader and case random effects matter; these factors are crossed, not nested.'},
    {tag:'Rare subgroups',title:'Tumor types within cohorts',body:'Partial pooling reduces extreme estimates driven by tiny denominators.'},
  ]);

  ch=chapter(main,'how','How it works','Decompose variation, learn the group distribution, and shrink only as strongly as the data justify.');
  let rb=rung(ch,1,'Variance components create within-cluster correlation','<p>For y<sub>ij</sub>=μ+b<sub>i</sub>+ε<sub>ij</sub>, Var(y)=τ²+σ² and Cov(y<sub>ij</sub>,y<sub>ik</sub>)=τ². Therefore ICC=τ²/(τ²+σ²). High ICC means additional rows from the same cluster yield diminishing information about μ.</p>');
  worked(rb,'Design effect and effective sample size','<p>With m=4 visits and ICC=0.6, design effect=1+(4−1)×0.6=<b>2.8</b>. For a simple mean, 400 rows clustered this way have variance comparable to roughly 400/2.8=<b>143 independent rows</b>. Exact regression information also depends on covariates and cluster sizes.</p>');

  rb=rung(ch,2,'Partial pooling is adaptive shrinkage','<p>With known within-site variance σ² and between-site variance τ², a site mean is weighted by w=τ²/(τ²+σ²/n<sub>j</sub>). Its partially pooled estimate is w·ȳ<sub>j</sub>+(1−w)·μ. Large n or large real heterogeneity means less shrinkage.</p>');
  const f1=figure(rb,'Partial-pooling laboratory','Each row is a site. Grey marks its true effect, orange its noisy no-pooling mean, and blue its partially pooled estimate. Lines show shrinkage toward the population mean 0.');
  let tau=.55,nbar=20,J=14,seed=11;
  slider(f1.controls,{label:'between-site SD τ',min:.05,max:1.5,step:.05,value:tau,fmt:v=>v.toFixed(2),onInput:v=>{tau=v;paint1();}});slider(f1.controls,{label:'average patients/site',min:4,max:100,step:2,value:nbar,onInput:v=>{nbar=v;paint1();}});slider(f1.controls,{label:'number of sites',min:5,max:30,step:1,value:J,onInput:v=>{J=v;paint1();}});button(f1.controls,'New multisite study',()=>{seed++;paint1();},true);
  const s1=stats(f1.root),F=frame(f1.body,{width:840,height:430,x:[-3,3],y:[0,30],xLabel:'site effect',yLabel:'site'}),l1=F.layer('sites');
  function paint1(){const D=shrink(siteData(seed,J,nbar,tau).sites,tau),ext=d3.extent(D.flatMap(d=>[d.truth,d.raw,d.partial])),lim=Math.max(1,Math.max(Math.abs(ext[0]),Math.abs(ext[1]))*1.12);F.x.domain([-lim,lim]);F.y.domain([-.5,J-.5]);F.svg.select('.x-axis').call(d3.axisBottom(F.x));F.svg.select('.y-axis').call(d3.axisLeft(F.y).ticks(J).tickFormat(x=>Number.isInteger(x)?`S${x+1}`:''));l1.selectAll('line.zero').data([0]).join('line').attr('class','zero').attr('x1',F.x(0)).attr('x2',F.x(0)).attr('y1',0).attr('y2',F.h).attr('stroke',muted()).attr('stroke-dasharray','4 3');l1.selectAll('line.shrink').data(D).join('line').attr('class','shrink').attr('x1',d=>F.x(d.raw)).attr('x2',d=>F.x(d.partial)).attr('y1',d=>F.y(d.site)).attr('y2',d=>F.y(d.site)).attr('stroke',muted()).attr('stroke-width',2);for(const [key,color,shape] of [['truth',ink2(),d3.symbolDiamond],['raw',cat(1),d3.symbolCircle],['partial',cat(0),d3.symbolCircle]])l1.selectAll(`path.${key}`).data(D).join('path').attr('class',key).attr('d',d3.symbol(shape,key==='truth'?55:70)).attr('transform',d=>`translate(${F.x(d[key])},${F.y(d.site)})`).attr('fill',color).attr('stroke',css('--surface')).on('mousemove',(e,d)=>tip(e,`Site ${d.site+1} · n=${d.n}<br>true ${fmt(d.truth)}<br>raw ${fmt(d.raw)}<br>partial ${fmt(d.partial)}<br>weight ${fmt(d.w)}`)).on('mouseleave',untip);const mseRaw=mean(D.map(d=>(d.raw-d.truth)**2)),msePart=mean(D.map(d=>(d.partial-d.truth)**2));s1.set({'median site n':d3.median(D,d=>d.n).toFixed(0),'mean shrinkage weight':mean(D.map(d=>d.w)).toFixed(2),'raw-estimate MSE':mseRaw.toFixed(3),'partial-pooling MSE':msePart.toFixed(3),'MSE reduction':pct(1-msePart/mseRaw,1)});}paint1();
  quiz(rb,'Why can a small site be shrunk strongly without declaring it “bad”?','<p>Shrinkage reflects uncertainty, not quality. A small site’s extreme mean is more likely to contain sampling noise. If between-site heterogeneity is large or the site gathers more data, the model shrinks it less.</p>');

  rb=rung(ch,3,'Random slopes model heterogeneous trajectories','<p>A random-intercept-only model assumes every patient changes at the same rate. Adding b<sub>1i</sub>t allows patient slopes to vary and estimates intercept–slope covariance. Enough patients and time support are needed; a singular fit signals the data cannot identify the requested complexity.</p>');
  const f2=figure(rb,'Repeated-measures trajectory explorer','Lines are patients; the thick line is the population mean trajectory. Change ICC and timepoints to see which variation is between patients versus within patients.');
  let icc=.65,T=5,N=28,slopeSD=.18,seed2=29,showAll=true;
  slider(f2.controls,{label:'ICC at baseline',min:0,max:.95,step:.05,value:icc,fmt:v=>v.toFixed(2),onInput:v=>{icc=v;paint2();}});slider(f2.controls,{label:'visits per patient',min:2,max:12,step:1,value:T,onInput:v=>{T=v;paint2();}});slider(f2.controls,{label:'slope heterogeneity',min:0,max:.5,step:.02,value:slopeSD,fmt:v=>v.toFixed(2),onInput:v=>{slopeSD=v;paint2();}});checkbox(f2.controls,{label:'show patient trajectories',checked:showAll,onChange:v=>{showAll=v;paint2();}});
  const s2=stats(f2.root),G=frame(f2.body,{width:840,height:380,x:[0,11],y:[-5,4],xLabel:'visit / time',yLabel:'molecular burden (standardized)'}),l2=G.layer('traj');
  function paint2(){const rows=trajectories(seed2,N,T,icc,slopeSD),groups=d3.groups(rows,d=>d.patient).map(([id,x])=>({id,x})),av=d3.rollups(rows,v=>mean(v.map(x=>x.y)),d=>d.t).map(([t,y])=>({t,y}));G.x.domain([0,T-1]);const ey=d3.extent(rows,d=>d.y),pad=(ey[1]-ey[0])*.08;G.y.domain([ey[0]-pad,ey[1]+pad]);G.svg.select('.x-axis').call(d3.axisBottom(G.x).ticks(T).tickFormat(d3.format('d')));G.svg.select('.y-axis').call(d3.axisLeft(G.y));l2.selectAll('path.patient').data(showAll?groups:[],d=>d.id).join('path').attr('class','patient').attr('fill','none').attr('stroke',(d,i)=>cat(i%7)).attr('stroke-opacity',.25).attr('stroke-width',1.5).attr('d',d=>d3.line().x(x=>G.x(x.t)).y(x=>G.y(x.y))(d.x));l2.selectAll('path.mean').data([av]).join('path').attr('class','mean').attr('fill','none').attr('stroke',ink()).attr('stroke-width',4).attr('d',d3.line().x(x=>G.x(x.t)).y(x=>G.y(x.y)));const design=1+(T-1)*icc;s2.set({'patients':N,'total rows':N*T,'design effect (mean)':design.toFixed(2),'row-count / design effect':(N*T/design).toFixed(0),'population slope':fmt((av.at(-1).y-av[0].y)/(T-1)),'model need':slopeSD>.08?'random intercept + slope':'random intercept may suffice'});}paint2();

  rb=rung(ch,4,'Conditional and marginal effects are not always the same','<p>In linear identity-link models, subject-specific and population-average slopes often align. In logistic models, nonlinear averaging means a GLMM conditional odds ratio differs from a GEE population-average odds ratio. Choose based on the scientific estimand, not which software converges first.</p>');
  table(rb,[
    {model:'Mixed-effects model',target:'conditional on random effects',strength:'group predictions, variance components, partial pooling'},
    {model:'GEE',target:'population-average mean contrast',strength:'robust sandwich inference with enough clusters'},
    {model:'Cluster-robust regression',target:'same mean coefficients as working model',strength:'simple robust SE; needs adequate clusters'},
    {model:'Patient-level summary',target:'contrast of summaries',strength:'transparent; loses timing/detail'},
  ],[['model','Approach'],['target','Typical estimand'],['strength','Best use']]);

  rb=rung(ch,5,'Nested and crossed effects answer different designs','<p>Visits are nested in patients; patients may be nested in sites. But specimens processed across multiple lots or cases read by multiple readers create crossed factors. Include the levels that were sampled and across which you intend to generalize.</p>');
  worked(rb,'Site fixed or random?','<p>Use fixed site effects when inference is conditional on these named sites or there are too few sites to estimate a population distribution reliably. A random-site model targets a wider site population and enables partial pooling, but needs a defensible sampling/generalization story—not merely fewer coefficients.</p>');

  ch=chapter(main,'pitfalls','Pitfalls','Multilevel syntax does not automatically match the experimental hierarchy.');
  cards(ch,[
    {tag:'Unit',title:'Rows called independent',body:'Shared patient/run/site effects make conventional SEs too small.'},
    {tag:'Structure',title:'Random intercept when slopes vary',body:'Correlation pattern and uncertainty are wrong; inspect individual trajectories.'},
    {tag:'Complexity',title:'Maximal random effects with little data',body:'Singular fits and boundary variance estimates signal weak identification.'},
    {tag:'Clusters',title:'Robust SE with five sites',body:'Sandwich asymptotics need enough independent clusters; use small-sample methods/design caution.'},
    {tag:'Estimand',title:'GLMM OR interpreted as marginal',body:'Nonlinear links make conditional and population-average effects differ.'},
    {tag:'Pooling',title:'Shrinkage called bias toward average',body:'It is model-based uncertainty weighting; check exchangeability and subgroup structure.'},
    {tag:'Missingness',title:'Informative visit process ignored',body:'Patients measured because they worsen can bias trajectories; model observation/dropout mechanisms.'},
    {tag:'Generalization',title:'Random effect without sampled population',body:'State which sites/lots/readers are considered draws and where inference transports.'},
  ]);

  ch=chapter(main,'recap','Recap','Model the hierarchy that generated both signal and noise.');
  recap(ch,['<b>Levels:</b> identify molecules, replicates, visits, patients, lots and sites before modeling.','<b>ICC:</b> shared variance creates correlation and reduces effective information from repeats.','<b>Partial pooling:</b> small/noisy groups shrink more; large/informative groups shrink less.','<b>Trajectories:</b> random slopes represent heterogeneous change; singular fits warn against overcomplexity.','<b>Estimand:</b> distinguish mixed-model conditional effects from GEE marginal effects.','<b>Inference:</b> enough independent clusters and correct nesting/crossing matter more than row count.']);
  code(ch,{Python:`import statsmodels.formula.api as smf\n# random patient intercept and time slope\nm = smf.mixedlm('burden ~ time + treatment*time', df,\n                  groups=df['patient_id'], re_formula='~time')\nfit = m.fit()\nprint(fit.summary())\n# For population-average binary effects, consider GEE.`,R:`library(lme4)\nfit <- lmer(burden ~ time * treatment +\n              (1 + time | patient_id) + (1 | site), data=df)\nsummary(fit)\nisSingular(fit)\n# glmer for binary/count GLMMs; geepack::geeglm for marginal effects.`});
  seeAlso(ch,[['diagnostics','resampling','Bootstrap and permutation'],['diagnostics','precision-reproducibility','Precision and reproducibility'],['diagnostics','longitudinal-mrd','Longitudinal MRD and survival'],['diagnostics','confounding-design','Confounding and study design']]);
}
