// Bespoke lesson: causal estimands, DAGs, adjustment and study design.
import { header, figure, slider, select, checkbox, button, stats, seeAlso, tip, untip, el } from '../lib/ui.js';
import { frame, cat, css, ink, ink2, muted } from '../lib/plot.js';
import { rng, mean } from '../lib/data.js';
import { lessonNav, chapter, prose, rung, worked, quiz, cards, table, code, recap } from '../lib/lesson.js';
import { loadDiagnosticStudy, diagnosticStudyCard } from './_shared.js';
const d3=window.d3;
const fmt=x=>(Math.abs(x)<.005?'0.00':x.toFixed(2));

function solve(A,b){const n=b.length,M=A.map((r,i)=>[...r,b[i]]);for(let c=0;c<n;c++){let p=c;for(let r=c+1;r<n;r++)if(Math.abs(M[r][c])>Math.abs(M[p][c]))p=r;[M[c],M[p]]=[M[p],M[c]];const q=M[c][c]||1e-12;for(let k=c;k<=n;k++)M[c][k]/=q;for(let r=0;r<n;r++)if(r!==c){const z=M[r][c];for(let k=c;k<=n;k++)M[r][k]-=z*M[c][k];}}return M.map(r=>r[n]);}
function regress(rows,outcome,vars){const X=rows.map(d=>[1,...vars.map(v=>d[v])]),y=rows.map(d=>d[outcome]),p=X[0].length,A=Array.from({length:p},()=>Array(p).fill(0)),b=Array(p).fill(0);for(let i=0;i<X.length;i++)for(let j=0;j<p;j++){b[j]+=X[i][j]*y[i];for(let k=0;k<p;k++)A[j][k]+=X[i][j]*X[i][k];}return solve(A,b);}
function generate(seed,n,structure){const r=rng(seed),rows=[];for(let i=0;i<n;i++){const U=r.normal(),X=.9*U+r.normal(0,.7),M=.8*X+r.normal(0,.7),Y=structure==='confounder'?1.2*X+1.3*U+r.normal():structure==='mediator'?.35*X+1.1*M+r.normal():1.2*X+r.normal(),C=.9*X+.9*Y+r.normal(0,.7),proxy=U+r.normal(0,.8);rows.push({U,X,M,Y,C,proxy});}return rows;}
function arrow(svg,x1,y1,x2,y2,label,color){svg.append('line').attr('x1',x1).attr('y1',y1).attr('x2',x2).attr('y2',y2).attr('stroke',color).attr('stroke-width',2.3).attr('marker-end','url(#dag-arrow)');if(label)svg.append('text').attr('x',(x1+x2)/2).attr('y',(y1+y2)/2-7).attr('text-anchor','middle').attr('fill',color).attr('font-size',12).text(label);}

export default async function render(main){
  const study=await loadDiagnosticStudy();
  header(main,'Confounding, causality and study design','Regression can describe conditional associations, but a causal effect is identified by <b>design plus assumptions about the data-generating process</b>. Confounders, mediators, colliders and selection variables can look similar in a table while requiring opposite adjustment decisions.');
  lessonNav(main);
  diagnosticStudyCard(main,study,'<b>Question for this page:</b> if molecular score, cancer status, site and sample quality are associated, which variables should be adjusted for—and which adjustments create bias?');

  let ch=chapter(main,'what','What is confounding?','A noncausal open path makes an exposure and outcome associated even apart from the effect of interest.');
  prose(ch,'<p>For an exposure X and outcome Y, a <b>confounder</b> is a common cause that opens a backdoor path such as X ← U → Y. A valid adjustment set blocks all relevant backdoor paths without blocking the causal effect or opening a collider path. This is a property of the assumed causal structure—not a p-value, correlation threshold or automated feature-selection rule.</p>');
  table(ch,[
    {v:'Confounder',g:'X ← U → Y',role:'common cause',adjust:'usually block/adjust'},
    {v:'Mediator',g:'X → M → Y',role:'transmits part of effect',adjust:'not for total effect; yes for controlled/direct estimand with assumptions'},
    {v:'Collider',g:'X → C ← Y',role:'common effect',adjust:'do not condition; it opens bias'},
    {v:'Effect modifier',g:'effect of X differs by Z',role:'heterogeneous causal effect',adjust:'model interaction / stratify; not “removed”'},
    {v:'Proxy',g:'U → proxy',role:'noisy measure of confounder',adjust:'may reduce but not eliminate residual confounding'},
  ],[['v','Variable role'],['g','Graph motif'],['role','Meaning'],['adjust','Implication']]);
  worked(ch,'Why “adjust for everything” fails','<p>Adding a variable can reduce confounding, block part of the effect being estimated, open a collider path, amplify measurement error bias or destroy positivity. Covariates are chosen from temporal and causal knowledge, then checked against the target estimand.</p>');

  ch=chapter(main,'why','Why does study design come before modeling?','Randomization, sampling and measurement determine which contrasts have a causal interpretation.');
  prose(ch,'<p>A model cannot reconstruct a comparison that the data do not support. Randomization breaks baseline common-cause paths in expectation. Restriction, matching and stratification create comparable groups under measured variables. Prospective protocols prevent outcome-dependent sampling and analytic flexibility. Blinding reduces differential measurement and handling.</p>');
  table(ch,[
    {design:'Randomized experiment',strength:'known assignment mechanism; balances causes in expectation',limit:'nonadherence, missingness, transportability'},
    {design:'Prospective cohort',strength:'temporal ordering and incidence',limit:'confounding and loss to follow-up'},
    {design:'Case–control',strength:'efficient for rare outcomes',limit:'cannot estimate prevalence directly; selection/recall bias'},
    {design:'Cross-sectional',strength:'fast prevalence snapshot',limit:'temporality and reverse causation unclear'},
    {design:'Nested case–control',strength:'efficient biomarker assay within a cohort',limit:'requires design-aware weighting/sampling analysis'},
  ],[['design','Design'],['strength','What it buys'],['limit','Persistent limitation']]);
  quiz(ch,'If site is strongly associated with both cancer status and assay score, should site be adjusted for?','<p><b>Often, but not automatically.</b> If site causes both enrollment composition and measurement shifts, it is a confounder/technical cause to block. If site is selected as a consequence of outcome and another cause, conditioning may create selection bias. Draw the temporal mechanism first.</p>');

  ch=chapter(main,'where','Where does causal reasoning enter diagnostics?','Every sample, label and inclusion rule has causes.');
  cards(ch,[
    {tag:'Collection',title:'Cases and controls from different sites',body:'Site may encode processing, demographics and prevalence; a classifier can learn site instead of disease.'},
    {tag:'Spectrum',title:'Stage and subtype composition',body:'Sensitivity differs across disease spectrum; convenience sampling changes the target estimand.'},
    {tag:'Verification',title:'Only positives receive gold-standard workup',body:'Selection into reference verification depends on the index test and disease.'},
    {tag:'Batch',title:'Cases processed in one run',body:'Batch is perfectly entangled with outcome; adjustment cannot identify what has no overlap.'},
    {tag:'Treatment',title:'Post-treatment molecular burden',body:'Treatment is affected by prognosis; naive treated-versus-untreated comparisons are confounded by indication.'},
    {tag:'Missingness',title:'No-call samples excluded',body:'Conditioning on assay success can select on input, disease and technical quality.'},
  ]);

  ch=chapter(main,'how','How it works','Define the causal question, encode assumed structure, find valid contrasts, then estimate with design-aware diagnostics.');
  let rb=rung(ch,1,'Write the estimand before the formula','<p>Specify treatment/exposure, outcome, population, time horizon and contrast. Total effect E[Y(1)−Y(0)] differs from a controlled direct effect, association, prediction or diagnostic accuracy. Covariate rules follow from this choice.</p>');
  worked(rb,'Three questions using the same variables','<ul><li><b>Prediction:</b> Does score improve out-of-sample cancer classification?</li><li><b>Association:</b> What is the adjusted relationship between score and cancer status?</li><li><b>Causal:</b> How would an intervention that changes a biological process alter outcome?</li></ul><p>The first can use useful proxies; the third requires an intervention and identification assumptions.</p>');

  rb=rung(ch,2,'Use a DAG to distinguish confounders, mediators and colliders','<p>Arrows encode assumed direct causal relations, not coefficient size. A path is blocked by conditioning on a noncollider, but opened by conditioning on a collider or its descendant.</p>');
  const f1=figure(rb,'Adjustment-set simulator','Select the planted graph and choose covariates. The true total effect of X on Y is shown beside crude and adjusted regression estimates.');
  let structure='confounder',adjU=false,adjM=false,adjC=false,useProxy=false,seed=21,n=800;
  select(f1.controls,{label:'Causal structure',value:structure,options:[['confounder','Confounder: X ← U → Y'],['mediator','Mediator: X → M → Y'],['collider','Collider: X → C ← Y']],onChange:v=>{structure=v;paint1();}});
  checkbox(f1.controls,{label:'adjust U',checked:adjU,onChange:v=>{adjU=v;paint1();}});checkbox(f1.controls,{label:'adjust M',checked:adjM,onChange:v=>{adjM=v;paint1();}});checkbox(f1.controls,{label:'adjust C',checked:adjC,onChange:v=>{adjC=v;paint1();}});checkbox(f1.controls,{label:'use noisy proxy for U',checked:useProxy,onChange:v=>{useProxy=v;paint1();}});
  button(f1.controls,'New sample',()=>{seed++;paint1();},true);
  const s1=stats(f1.root),dag=el('div');f1.body.append(dag);
  function drawDag(){dag.innerHTML='';const svg=d3.select(dag).append('svg').attr('viewBox','0 0 820 250').attr('role','img').attr('aria-label','causal graph');const defs=svg.append('defs');defs.append('marker').attr('id','dag-arrow').attr('viewBox','0 -5 10 10').attr('refX',18).attr('refY',0).attr('markerWidth',6).attr('markerHeight',6).attr('orient','auto').append('path').attr('d','M0,-5L10,0L0,5').attr('fill',ink2());const pos={U:[170,55],X:[300,145],M:[480,55],Y:[650,145],C:[480,220]};if(structure==='confounder'){arrow(svg,180,65,290,135,'',ink2());arrow(svg,185,58,635,135,'backdoor',cat(3));arrow(svg,315,145,635,145,'causal effect',cat(0));}if(structure==='mediator'){arrow(svg,315,138,465,65,'',cat(0));arrow(svg,495,65,640,135,'',cat(0));arrow(svg,315,150,635,150,'direct',cat(1));}if(structure==='collider'){arrow(svg,315,150,635,150,'causal effect',cat(0));arrow(svg,315,155,465,210,'',ink2());arrow(svg,635,155,495,210,'',ink2());}const shown=structure==='confounder'?['U','X','Y']:structure==='mediator'?['X','M','Y']:['X','Y','C'];svg.selectAll('g.node').data(shown).join('g').attr('class','node').attr('transform',d=>`translate(${pos[d][0]},${pos[d][1]})`).call(g=>{g.append('circle').attr('r',24).attr('fill',css('--surface')).attr('stroke',d=>(d==='X'||d==='Y')?cat(0):ink2()).attr('stroke-width',2.5);g.append('text').attr('text-anchor','middle').attr('dy','.35em').attr('font-weight',700).attr('fill',ink()).text(d=>d);});}
  function paint1(){drawDag();const rows=generate(seed,n,structure),vars=['X'];if(adjU)vars.push('U');if(adjM)vars.push('M');if(adjC)vars.push('C');if(useProxy)vars.push('proxy');const crude=regress(rows,'Y',['X'])[1],adjusted=regress(rows,'Y',vars)[1],truth=structure==='confounder'?1.2:structure==='mediator'?1.23:1.2;const role=structure==='confounder'?(adjU?'backdoor blocked':useProxy?'residual confounding remains':'backdoor open'):structure==='mediator'?(adjM?'direct, not total effect':'total effect'):adjC?'collider path opened':'collider left closed';s1.set({'true total effect':fmt(truth),'crude X coefficient':fmt(crude),'adjusted X coefficient':fmt(adjusted),'adjustment set':vars.slice(1).join(', ')||'none','interpretation':role});}paint1();
  quiz(rb,'In the mediator graph, why does adjustment for M move the coefficient?','<p>It blocks X→M→Y, so the X coefficient targets a direct-effect quantity rather than the total effect. That is not “better control”; it is a different estimand and needs stronger assumptions.</p>');

  rb=rung(ch,3,'Positivity: every target stratum needs supported comparisons','<p>Positivity means each covariate pattern in the target population has a nonzero chance of each exposure/selection level being compared. If every case is processed at site A and every control at site B, disease and site effects are not separately identifiable from these data.</p>');
  const f2=figure(rb,'Overlap and extrapolation','Increase site separation. Points show the propensity of site A given a technical score; poor overlap produces extreme inverse-probability weights and unstable causal contrasts.');
  let separation=1.2,trim=.02,seed2=8;
  slider(f2.controls,{label:'site separation',min:0,max:3.5,step:.1,value:separation,fmt:v=>v.toFixed(1),onInput:v=>{separation=v;paint2();}});slider(f2.controls,{label:'weight trimming floor',min:.005,max:.2,step:.005,value:trim,fmt:v=>v.toFixed(3),onInput:v=>{trim=v;paint2();}});
  const s2=stats(f2.root),F=frame(f2.body,{width:840,height:350,x:[-5,5],y:[0,1],xLabel:'technical / enrollment score',yLabel:'estimated P(site A | score)'}),l2=F.layer('overlap');
  function paint2(){const r=rng(seed2),rows=[];for(let i=0;i<240;i++){const site=i%2,x=r.normal(site?separation/2:-separation/2,1);rows.push({site,x});}const xs=d3.range(-5,5.01,.05),p=x=>1/(1+Math.exp(-separation*x));l2.selectAll('circle').data(rows).join('circle').attr('cx',d=>F.x(d.x)).attr('cy',(d,i)=>F.y(d.site?1-.03-(i%7)*.008:.03+(i%7)*.008)).attr('r',3.3).attr('fill',d=>cat(d.site)).attr('fill-opacity',.52);l2.selectAll('path').data([0]).join('path').attr('fill','none').attr('stroke',cat(2)).attr('stroke-width',3).attr('d',d3.line().x(x=>F.x(x)).y(x=>F.y(p(x)))(xs));const ps=rows.map(d=>Math.max(trim,Math.min(1-trim,p(d.x)))),weights=rows.map((d,i)=>d.site?1/ps[i]:1/(1-ps[i])),ess=weights.reduce((a,x)=>a+x,0)**2/weights.reduce((a,x)=>a+x*x,0);s2.set({'propensity range':`${d3.min(ps).toFixed(3)} to ${d3.max(ps).toFixed(3)}`,'largest weight':d3.max(weights).toFixed(1),'nominal n':rows.length,'weighted effective n':ess.toFixed(0),'warning':ess<120?'weak overlap / extrapolation':'reasonable overlap'});}paint2();

  rb=rung(ch,4,'Selection and missingness can condition on a collider','<p>Restricting analysis to successful assays, verified patients, complete cases or a hospital cohort can open paths if inclusion is caused by both exposure and outcome-related factors. Model why a row is observed, not merely what columns it contains.</p>');
  worked(rb,'No-call exclusion','<p>Suppose low input increases no-calls, and advanced disease affects both input and signal. Complete-case analysis conditions on assay success, potentially changing disease–signal relationships. Report no-call rates, reasons and denominators; use sensitivity analyses or design changes rather than silently dropping rows.</p>');

  rb=rung(ch,5,'Estimate, diagnose balance, and stress-test assumptions','<p>Regression, matching, standardization and weighting can estimate the same causal contrast under compatible specifications. Check overlap and post-adjustment balance—not treatment-model AUC. Unmeasured confounding cannot be diagnosed away; use negative controls, quantitative bias analysis, triangulation or stronger design.</p>');

  ch=chapter(main,'pitfalls','Pitfalls','Association software cannot decide the causal graph.');
  cards(ch,[
    {tag:'Selection',title:'Covariates chosen by p-value',body:'Statistical association does not determine confounder, mediator or collider status.'},
    {tag:'Timing',title:'Post-exposure variables adjusted away',body:'They may mediate effects or induce collider bias.'},
    {tag:'Overlap',title:'Perfect batch–outcome confounding',body:'No model can separate effects without supported cross-batch comparisons.'},
    {tag:'Proxy',title:'Noisy confounder called sufficient',body:'Measurement error leaves residual confounding.'},
    {tag:'Selection',title:'Only complete or verified cases analyzed',body:'Inclusion may be a collider; characterize the missingness mechanism.'},
    {tag:'Prediction',title:'High AUC treated as causal evidence',body:'A proxy or shortcut can predict well without being a cause or transportable marker.'},
    {tag:'Adjustment',title:'Propensity score optimized for prediction',body:'Its goal is covariate balance and overlap, not maximum classification accuracy.'},
    {tag:'Language',title:'Observational coefficient called an effect',body:'State the estimand, identification assumptions and sensitivity to violations.'},
  ]);

  ch=chapter(main,'recap','Recap','Causal inference starts before the regression call.');
  recap(ch,['<b>Define:</b> exposure/intervention, outcome, population, time and causal contrast.','<b>Graph:</b> distinguish common causes, mediators, colliders, proxies and selection.','<b>Adjust:</b> block backdoor paths without blocking the target effect or opening colliders.','<b>Design:</b> randomization, temporal ordering, blinding and supported comparisons dominate model sophistication.','<b>Diagnose:</b> overlap, balance, missingness and measurement—not only regression residuals.','<b>Limit:</b> unmeasured confounding and selection require sensitivity analysis or stronger data/design.']);
  code(ch,{Python:`# DAG first; estimation second\nimport networkx as nx\n# Example standardization after a prespecified adjustment set\nm = smf.logit('outcome ~ exposure + age + C(site)', data=df).fit()\ng = df.copy(); g['exposure'] = 1; mu1 = m.predict(g).mean()\ng['exposure'] = 0; mu0 = m.predict(g).mean()\nprint(mu1 - mu0)  # marginal risk difference`,R:`# dagitty.net / dagitty package helps inspect adjustment sets\nlibrary(dagitty)\ng <- dagitty('dag { U -> X; U -> Y; X -> Y }')\nadjustmentSets(g, exposure='X', outcome='Y')\n# Then estimate the prespecified marginal contrast.`});
  seeAlso(ch,[['diagnostics','regression-inference','Regression assumptions'],['diagnostics','hierarchical-repeated','Hierarchical models'],['diagnostics','validation-leakage','Validation without leakage'],['concepts','feature-selection','Feature selection']]);
}
