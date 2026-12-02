// Bespoke lesson: regression estimands, assumptions, diagnostics and remedies.
import { header, figure, slider, select, checkbox, stats, seeAlso, tip, untip } from '../lib/ui.js';
import { frame, cat, css, ink, ink2, muted } from '../lib/plot.js';
import { rng, mean, sd } from '../lib/data.js';
import { lessonNav, chapter, prose, rung, worked, quiz, cards, table, code, recap } from '../lib/lesson.js';
import { loadDiagnosticStudy, diagnosticStudyCard, pct } from './_shared.js';
const d3=window.d3;
const sigmoid=z=>1/(1+Math.exp(-z));
const fmt=x=>(Math.abs(x)<.005?'0.00':x.toFixed(2));

function ols(rows,quadratic=false){
  const X=rows.map(d=>quadratic?[1,d.x,d.x*d.x]:[1,d.x]),y=rows.map(d=>d.y),p=X[0].length;
  const A=Array.from({length:p},()=>Array(p).fill(0)),b=Array(p).fill(0);
  for(let i=0;i<X.length;i++)for(let j=0;j<p;j++){b[j]+=X[i][j]*y[i];for(let k=0;k<p;k++)A[j][k]+=X[i][j]*X[i][k];}
  for(let c=0;c<p;c++){let best=c;for(let r=c+1;r<p;r++)if(Math.abs(A[r][c])>Math.abs(A[best][c]))best=r;[A[c],A[best]]=[A[best],A[c]];[b[c],b[best]]=[b[best],b[c]];const q=A[c][c]||1e-12;for(let k=c;k<p;k++)A[c][k]/=q;b[c]/=q;for(let r=0;r<p;r++)if(r!==c){const q2=A[r][c];for(let k=c;k<p;k++)A[r][k]-=q2*A[c][k];b[r]-=q2*b[c];}}
  const pred=x=>quadratic?b[0]+b[1]*x+b[2]*x*x:b[0]+b[1]*x;
  return {b,pred,resid:rows.map(d=>d.y-pred(d.x))};
}
function makeRegression(seed,n,shape,noise,outlier){
  const r=rng(seed),rows=[];
  for(let i=0;i<n;i++){const x=-2.7+5.4*r(),mu=shape==='curved'?.25+.55*x+.48*x*x:.25+.75*x,s=shape==='fan'?.18+.36*(x+2.7)/5.4:.48;rows.push({x,y:mu+r.normal(0,s),id:i});}
  if(outlier)rows.push({x:5.2,y:-3.3,id:'high-leverage'});
  return rows;
}
function logisticFit(rows,lambda=0,steps=5000){let a=0,b=0;const lr=.03/rows.length;for(let k=0;k<steps;k++){let ga=0,gb=0;for(const d of rows){const e=sigmoid(a+b*d.x)-d.y;ga+=e;gb+=e*d.x;}ga+=lambda*a;gb+=lambda*b;a-=lr*ga;b-=lr*gb;if(Math.abs(a)>80||Math.abs(b)>80)break;}return{a,b};}

export default async function render(main){
  const study=await loadDiagnosticStudy();
  header(main,'Regression and model assumptions','Regression is a statement about a <b>conditional outcome distribution given predictors</b>. Assumptions attach to the mean function, link, variance, dependence and sampling—not to whether every variable is normally distributed. Diagnostics ask which scientific conclusions survive when those statements are imperfect.');
  lessonNav(main);
  diagnosticStudyCard(main,study,'<b>Question for this page:</b> which assumptions support prediction, coefficient interpretation and valid uncertainty for continuous or binary assay outcomes?');

  let ch=chapter(main,'what','What is a regression model?','A conditional mean or probability plus an error/dependence model and an estimand.');
  table(ch,[
    {model:'Linear regression',out:'continuous',mean:'E(Y|X)=β₀+Xβ',fit:'least squares / likelihood',effect:'change in mean Y per unit X'},
    {model:'Logistic regression',out:'binary',mean:'logit P(Y=1|X)=β₀+Xβ',fit:'binomial likelihood',effect:'odds multiply by exp(β)'},
    {model:'Poisson / NB',out:'count or rate',mean:'log E(Y|X)=β₀+Xβ',fit:'count likelihood',effect:'rate ratio exp(β)'},
    {model:'Mixed model / GEE',out:'clustered/repeated',mean:'fixed effects + dependence structure',fit:'likelihood / estimating equations',effect:'conditional or population-average'},
  ],[['model','Model'],['out','Outcome'],['mean','Conditional model'],['fit','Fit'],['effect','Coefficient meaning']]);
  prose(ch,'<p>The first question is not “Are the data normal?” It is: <b>what quantity am I estimating?</b> A conditional association, a marginal contrast, a prediction, or a causal effect require different designs and sometimes different models.</p>');
  worked(ch,'The classic interview correction','<p>Linear regression does <b>not</b> require X or Y to be normally distributed. Exact small-sample t/F inference assumes errors are normal <i>conditional on X</i>. Consistency of ordinary least squares relies more centrally on a correctly specified conditional mean and E(ε|X)=0; robust SEs can relax constant variance.</p>');

  ch=chapter(main,'why','Why do assumptions matter?','Different failures damage different outputs.');
  table(ch,[
    {goal:'Predict mean outcome inside observed range',needs:'mean function captures signal; representative validation',failure:'biased predictions, poor calibration'},
    {goal:'Interpret β as adjusted association',needs:'correct link/functional form and covariate set',failure:'coefficient mixes misspecification and association'},
    {goal:'Use model-based SE/p-value',needs:'variance and dependence handled',failure:'intervals too narrow/wide'},
    {goal:'Interpret β causally',needs:'identification assumptions from design/DAG',failure:'confounding, selection, measurement bias'},
  ],[['goal','Goal'],['needs','Key requirements'],['failure','If violated']]);
  quiz(ch,'Residuals look normal. Does that prove the coefficient is causal?','<p><b>No.</b> Residual plots diagnose aspects of the statistical model. Causal interpretation additionally requires exchangeability/no unmeasured confounding, positivity, consistency and a defensible design.</p>');

  ch=chapter(main,'where','Where is it used?','Choose the outcome distribution, link and dependence structure from the data-generating process.');
  cards(ch,[
    {tag:'Analytical',title:'Molecule yield versus input',body:'Linear or nonlinear regression; inspect fan-shaped residual variance and lot effects.'},
    {tag:'Diagnostic',title:'Cancer probability from a score',body:'Logistic regression; inspect link shape, calibration, class imbalance and separation.'},
    {tag:'Counts',title:'UMI family or error counts',body:'Poisson can underfit overdispersion; negative-binomial or hierarchical models may be needed.'},
    {tag:'Longitudinal',title:'Serial molecular burden',body:'Mixed models or GEE represent within-patient correlation and irregular visits.'},
    {tag:'Sites',title:'External transportability',body:'Site interactions or hierarchical effects expose performance shifts hidden by one pooled coefficient.'},
    {tag:'Survival',title:'Time to recurrence',body:'Cox or parametric survival models account for censoring; ordinary binary regression discards timing.'},
  ]);

  ch=chapter(main,'how','How it works','State assumptions on the correct scale, diagnose their consequences, then use a remedy matched to the failure.');
  let rb=rung(ch,1,'Start with the estimand and conditional mean','<p>For linear regression, β minimizes expected squared prediction error for the chosen features. A coefficient is conditional on every other included feature and on how variables are encoded. Transformations, splines and interactions change the question—not just the fit.</p>');
  worked(rb,'Interaction changes the meaning of a main effect','<p>In Y=β₀+β₁·score+β₂·stage+β₃·score×stage, β₁ is the score slope when stage=0. At stage=1 the slope is β₁+β₃. Reporting β₁ as “the score effect” without the reference level is incomplete.</p>');

  rb=rung(ch,2,'Residual plots diagnose mean shape, variance and influential observations','<p>A residual is observed minus fitted. Residual-versus-fitted patterns reveal nonlinearity or changing variance; leverage measures unusual X; influence combines leverage with residual size. One plot is evidence, not a ritual pass/fail test.</p>');
  const f1=figure(rb,'Regression diagnostics workbench','Left: data and fitted mean. Right: residual versus fitted value. Switch the planted failure, add a leverage point and compare linear with quadratic mean structure.');
  let shape='linear',quad=false,outlier=false,noiseN=90,seed=13;
  select(f1.controls,{label:'Data-generating pattern',value:shape,options:[['linear','Linear, constant variance'],['curved','Curved mean'],['fan','Fan-shaped variance']],onChange:v=>{shape=v;paint1();}});
  checkbox(f1.controls,{label:'fit quadratic term',checked:quad,onChange:v=>{quad=v;paint1();}});
  checkbox(f1.controls,{label:'add high-leverage point',checked:outlier,onChange:v=>{outlier=v;paint1();}});
  slider(f1.controls,{label:'sample size',min:25,max:250,step:5,value:noiseN,onInput:v=>{noiseN=v;paint1();}});
  const s1=stats(f1.root),row=document.createElement('div');row.className='fig-row';f1.body.append(row);const a=document.createElement('div'),b=document.createElement('div');row.append(a,b);
  const F=frame(a,{width:480,height:340,x:[-3,5.5],y:[-4,6],xLabel:'predictor x',yLabel:'outcome y'}),G=frame(b,{width:480,height:340,x:[-4,6],y:[-4,4],xLabel:'fitted value',yLabel:'residual'}),fp=F.layer('data'),gp=G.layer('resid');
  function paint1(){const rows=makeRegression(seed,noiseN,shape,outlier),fit=ols(rows,quad),xs=d3.range(-3,5.31,.04),res=rows.map((d,i)=>({...d,fit:fit.pred(d.x),res:fit.resid[i]})),rmse=Math.sqrt(mean(fit.resid.map(x=>x*x))),corr=Math.abs(d3.correlation?d3.correlation(res.map(x=>x.fit),res.map(x=>Math.abs(x.res))):0);fp.selectAll('circle').data(rows).join('circle').attr('cx',d=>F.x(d.x)).attr('cy',d=>F.y(d.y)).attr('r',d=>d.id==='high-leverage'?7:4).attr('fill',d=>d.id==='high-leverage'?cat(3):cat(0)).attr('fill-opacity',.72).on('mousemove',(e,d)=>tip(e,`x=${fmt(d.x)}<br>y=${fmt(d.y)}${d.id==='high-leverage'?'<br>high leverage':''}`)).on('mouseleave',untip);fp.selectAll('path.fit').data([0]).join('path').attr('class','fit').attr('fill','none').attr('stroke',cat(1)).attr('stroke-width',3).attr('d',d3.line().x(x=>F.x(x)).y(x=>F.y(fit.pred(x)))(xs));gp.selectAll('line.zero').data([0]).join('line').attr('class','zero').attr('x1',0).attr('x2',G.w).attr('y1',G.y(0)).attr('y2',G.y(0)).attr('stroke',muted()).attr('stroke-dasharray','4 3');gp.selectAll('circle').data(res).join('circle').attr('cx',d=>G.x(d.fit)).attr('cy',d=>G.y(d.res)).attr('r',d=>d.id==='high-leverage'?7:4).attr('fill',d=>d.id==='high-leverage'?cat(3):cat(0)).attr('fill-opacity',.72);s1.set({'fitted equation':quad?`y = ${fmt(fit.b[0])} + ${fmt(fit.b[1])}x + ${fmt(fit.b[2])}x²`:`y = ${fmt(fit.b[0])} + ${fmt(fit.b[1])}x`,'RMSE':fmt(rmse),'largest |residual|':fmt(d3.max(fit.resid,Math.abs)),'pattern to inspect':shape==='curved'&&!quad?'curvature':shape==='fan'?'changing spread':outlier?'influence':'random scatter'});}paint1();
  quiz(rb,'A fan shape appears but the mean line is correct. What changes?','<p>OLS coefficients can remain unbiased under E(ε|X)=0, but conventional homoscedastic SEs are wrong and prediction uncertainty varies with X. Use heteroskedasticity-robust SEs, transform/model the variance, or choose a suitable outcome distribution.</p>');

  rb=rung(ch,3,'Logistic regression is linear on the log-odds scale','<p>The model assumes log[p/(1−p)]=β₀+Xβ, not that probability itself is linear. For a continuous predictor, check the link-scale functional form with splines or partial residuals. exp(β) is an odds ratio conditional on included variables.</p>');
  const f2=figure(rb,'Separation and regularization','Move class overlap toward zero. With perfect separation, unpenalized likelihood keeps improving as |β| grows; an L2 penalty gives a finite solution.');
  let overlap=.7,lambda=0,seed2=9;
  slider(f2.controls,{label:'class overlap',min:0,max:1.5,step:.05,value:overlap,fmt:v=>v.toFixed(2),onInput:v=>{overlap=v;paint2();}});
  select(f2.controls,{label:'L2 penalty λ',value:String(lambda),options:[['0','0 · none'],['0.1','0.1'],['1','1'],['10','10']],onChange:v=>{lambda=+v;paint2();}});
  const s2=stats(f2.root),H=frame(f2.body,{width:840,height:350,x:[-4,4],y:[-.08,1.08],xLabel:'biomarker score',yLabel:'P(outcome=1)'}),hp=H.layer('logistic');
  function paint2(){const r=rng(seed2),rows=[];for(let i=0;i<80;i++){const y=i%2,x=(y?1:-1)*(1.25-overlap)+r.normal(0,overlap+.02);rows.push({x,y});}const fit=logisticFit(rows,lambda),xs=d3.range(-4,4.01,.04);hp.selectAll('circle').data(rows).join('circle').attr('cx',d=>H.x(d.x)).attr('cy',(d,i)=>H.y(d.y+((i*37)%19-9)/180)).attr('r',4).attr('fill',d=>cat(d.y)).attr('fill-opacity',.72);hp.selectAll('path.fit').data([0]).join('path').attr('class','fit').attr('fill','none').attr('stroke',cat(2)).attr('stroke-width',3).attr('d',d3.line().x(x=>H.x(x)).y(x=>H.y(sigmoid(fit.a+fit.b*x)))(xs));const correctly=rows.filter(d=>(sigmoid(fit.a+fit.b*d.x)>=.5)==d.y).length/rows.length;s2.set({'intercept':fmt(fit.a),'slope β':fmt(fit.b),'odds ratio per unit':Math.exp(Math.min(20,fit.b)).toFixed(2),'training accuracy':pct(correctly),'warning':Math.abs(fit.b)>12?'quasi/perfect separation':'finite overlap'});}paint2();
  worked(rb,'What to do with separation','<p>Do not interpret a huge maximum-likelihood coefficient as an infinitely strong biological effect. Verify leakage and sparse categories; consider Firth bias reduction, Bayesian weakly informative priors, or penalized logistic regression. Validate predictions externally.</p>');

  rb=rung(ch,4,'Independence is about errors after conditioning','<p>Multiple rows from one patient, run, plate or site retain shared error. Ordinary regression treats conditional residuals as independent. Cluster-robust SEs, GEE, mixed models or cluster-level resampling address different estimands and dependence structures.</p>');
  worked(rb,'Why 600 rows may not mean n=600','<p>If 100 patients each contribute six timepoints, clinical-effect information is closer to 100 independent trajectories than 600 unrelated patients. The exact effective information depends on within-patient correlation, timing and model—not merely row count.</p>');

  rb=rung(ch,5,'Prediction, association and causality require different checks','<p>A model may predict well using site or batch while learning a non-biological shortcut. A coefficient can be adjusted yet confounded. Prediction needs representative locked validation and calibration; causal interpretation needs a defensible identification strategy in addition to regression diagnostics.</p>');

  ch=chapter(main,'pitfalls','Pitfalls','No checklist substitutes for knowing the data-generating and sampling process.');
  cards(ch,[
    {tag:'Normality',title:'Testing whether X or Y is normal',body:'Regression assumptions concern conditional errors/distributions, not marginal predictor shapes.'},
    {tag:'Linearity',title:'Checking probability rather than link scale',body:'Logistic regression is linear in log-odds; use splines/interactions when needed.'},
    {tag:'Variance',title:'Ignoring heteroskedasticity',body:'Conventional SEs and constant-width predictions fail; use robust inference or variance models.'},
    {tag:'Dependence',title:'Rows treated as independent',body:'Cluster by patient/site or model hierarchical dependence.'},
    {tag:'Influence',title:'One extreme sample drives β',body:'Inspect leverage and influence; verify data and report sensitivity analyses.'},
    {tag:'Separation',title:'Diverging logistic coefficients',body:'Use penalized/Firth/Bayesian methods and inspect sparse categories or leakage.'},
    {tag:'Extrapolation',title:'Line extended beyond support',body:'Functional form and biology may change outside observed inputs, stages or sites.'},
    {tag:'Causality',title:'Adjustment assumed to remove bias',body:'Covariate choice needs temporal/causal reasoning; controlling colliders can create bias.'},
  ]);

  ch=chapter(main,'recap','Recap','Match the model, diagnostic and remedy to the scientific claim.');
  recap(ch,['<b>Start:</b> define outcome, estimand, link/mean function, independent unit and target population.','<b>Linearity:</b> applies to the conditional mean or link scale, not arbitrary raw variables.','<b>Residuals:</b> inspect mean shape, variance, dependence, outliers, leverage and influence.','<b>Inference:</b> robust/clustered SEs repair some variance assumptions—not confounding or wrong mean structure.','<b>Logistic:</b> check link shape, calibration, sparse cells and separation.','<b>Claims:</b> predictive validity, adjusted association and causal effect require different evidence.']);
  code(ch,{Python:`import statsmodels.formula.api as smf\nm = smf.ols('yield ~ input_ng + I(input_ng**2) + C(site)', data=df).fit(\n    cov_type='cluster', cov_kwds={'groups': df.patient_id})\nprint(m.summary())\n# inspect residual-vs-fitted, influence, and out-of-site validation`,R:`m <- lm(yield ~ input_ng + I(input_ng^2) + site, data=df)\nplot(m, which=1)  # residuals vs fitted\nplot(m, which=4)  # Cook's distance\nlmtest::coeftest(m, vcov=sandwich::vcovCL(m, cluster=~patient_id))`});
  seeAlso(ch,[['concepts','logistic-regression','Logistic regression'],['diagnostics','confounding-design','Confounding and study design'],['diagnostics','hierarchical-repeated','Hierarchical models'],['diagnostics','calibration-thresholds','Calibration and thresholds']]);
}
