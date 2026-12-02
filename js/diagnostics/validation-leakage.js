// Bespoke lesson: leakage-proof validation, nested resampling and transport tests.
import { header, figure, slider, select, button, stats, seeAlso, tip, untip } from '../lib/ui.js';
import { frame, cat, css, ink, ink2, muted } from '../lib/plot.js';
import { rng, mean } from '../lib/data.js';
import { lessonNav, chapter, prose, rung, worked, quiz, cards, table, code, recap } from '../lib/lesson.js';
import { loadDiagnosticStudy, diagnosticStudyCard, pct } from './_shared.js';
const d3=window.d3;

function auc(scores,y){let wins=0,ties=0,np=0,nn=0;for(let i=0;i<y.length;i++)if(y[i])np++;else nn++;for(let i=0;i<y.length;i++)if(y[i])for(let j=0;j<y.length;j++)if(!y[j]){if(scores[i]>scores[j])wins++;else if(scores[i]===scores[j])ties++;}return(wins+.5*ties)/(np*nn);}
function corr(x,y,idx){const mx=mean(idx.map(i=>x[i])),my=mean(idx.map(i=>y[i]));let a=0,b=0,c=0;for(const i of idx){const u=x[i]-mx,v=y[i]-my;a+=u*v;b+=u*u;c+=v*v;}return a/Math.sqrt(b*c||1);}
function noiseStudy(seed,n,p){const r=rng(seed),y=Array.from({length:n},()=>r()<.5?1:0),X=Array.from({length:p},()=>Array.from({length:n},()=>r.normal()));return{X,y};}
function featureSelectionSim(seed,n,p,K){const {X,y}=noiseStudy(seed,n,p),all=d3.range(n),fold=all.map(i=>i%K),globalBest=d3.greatestIndex(X,x=>Math.abs(corr(x,y,all))),leaky=[],nested=[],truth=[];for(let k=0;k<K;k++){const te=all.filter(i=>fold[i]===k),tr=all.filter(i=>fold[i]!==k),local=d3.greatestIndex(X,x=>Math.abs(corr(x,y,tr))),signG=Math.sign(corr(X[globalBest],y,all)),signL=Math.sign(corr(X[local],y,tr));for(const i of te){leaky.push(signG*X[globalBest][i]);nested.push(signL*X[local][i]);truth.push(y[i]);}}return{leaky:auc(leaky,truth),nested:auc(nested,truth),globalBest};}
function patientStudy(seed,N,reps,fingerprint,signal){const r=rng(seed),rows=[];for(let i=0;i<N;i++){const y=r()<.5?1:0,idX=r.normal(0,fingerprint),idZ=r.normal(0,fingerprint),bio=(2*y-1)*signal;for(let j=0;j<reps;j++)rows.push({patient:i,y,x:bio+idX+r.normal(0,.16),z:idZ+r.normal(0,.16)});}return rows;}
function nearestAuc(rows,splitMode,seed){const r=rng(seed),patients=[...new Set(rows.map(d=>d.patient))],testPatients=new Set(r.shuffle(patients).slice(0,Math.floor(patients.length*.3))),test=[],train=[];if(splitMode==='patient'){for(const d of rows)(testPatients.has(d.patient)?test:train).push(d);}else{for(const d of rows)(r()<.3?test:train).push(d);}const scores=test.map(d=>{let best=null,dist=Infinity;for(const q of train){const z=(q.x-d.x)**2+(q.z-d.z)**2;if(z<dist){dist=z;best=q;}}return best?best.y:0;});return{auc:auc(scores,test.map(d=>d.y)),shared:new Set(test.filter(d=>train.some(q=>q.patient===d.patient)).map(d=>d.patient)).size,test:test.length};}

export default async function render(main){
  const study=await loadDiagnosticStudy();
  header(main,'Validation without leakage','Validation estimates performance for <b>future independent use</b>. Leakage occurs whenever information unavailable at prediction time—or information from the evaluation set—changes preprocessing, feature selection, tuning, thresholding or the fitted model. A random row split is not automatically independent.');
  lessonNav(main);
  diagnosticStudyCard(main,study,'<b>Question for this page:</b> how should patient, site and time splits be designed so reported performance represents a frozen assay on genuinely unseen samples?');

  let ch=chapter(main,'what','What is valid model evaluation?','Reproduce the entire future workflow while keeping the evaluation outcomes untouched.');
  table(ch,[
    {set:'Training',use:'fit model parameters and learned preprocessing',touch:'reused freely inside development'},
    {set:'Inner validation / CV',use:'select features, hyperparameters and sometimes threshold',touch:'inside training data only'},
    {set:'Outer validation / CV',use:'estimate tuned-pipeline performance during development',touch:'never used by inner selection'},
    {set:'Locked validation',use:'prespecified final performance and claims',touch:'opened once after freeze'},
    {set:'External validation',use:'transport to new sites/time/population/workflow',touch:'no local retuning unless reported as adaptation'},
  ],[['set','Data role'],['use','Permitted purpose'],['touch','Boundary']]);
  prose(ch,'<p>The object being validated is not only the final classifier. It is the complete algorithm: eligibility, QC, normalization, imputation, feature selection, batch handling, model fitting, calibration, threshold and no-call logic.</p>');
  worked(ch,'Leakage in one sentence','<p>If changing a validation label could change any fitted quantity or decision rule that is then evaluated on that same patient, information has flowed backward and the estimate is optimistic.</p>');

  ch=chapter(main,'why','Why is leakage especially dangerous in omics?','High dimensionality and repeated structure make accidental memorization easy.');
  prose(ch,'<p>With thousands of null features, some correlate with outcome by chance. Selecting them using the full dataset bakes validation noise into the model. Repeated aliquots, serial draws and shared batches provide near-duplicates; random row splits can place the same patient or technical signature on both sides.</p>');
  quiz(ch,'Can labels be hidden while leakage still occurs?','<p><b>Yes.</b> Global normalization, batch correction, imputation or feature filtering can use validation covariates/distributions. Whether that is leakage depends on whether the same information would be available when a future sample arrives and how the deployed transformation is defined.</p>');

  ch=chapter(main,'where','Where can information leak?','At every data-dependent step before the final metric.');
  cards(ch,[
    {tag:'Identity',title:'Same patient in train and test',body:'Serial draws or aliquots share biology and technical fingerprints.'},
    {tag:'Selection',title:'Features screened on all labels',body:'Validation outcomes select noise features before cross-validation.'},
    {tag:'Preprocess',title:'Scaler or imputer fit globally',body:'Validation distribution changes learned means, variances and replacements.'},
    {tag:'Batch',title:'Outcome and batch entangled',body:'Random splitting preserves a shortcut that fails in new batches/sites.'},
    {tag:'Threshold',title:'Cutoff tuned on validation',body:'The reported operating point is selected for favorable validation noise.'},
    {tag:'Time',title:'Future data inform past model',body:'Random splits ignore temporal drift and updated clinical workflows.'},
  ]);

  ch=chapter(main,'how','How it works','Choose the generalization unit first, then place every learned operation inside the appropriate training boundary.');
  let rb=rung(ch,1,'Define the prediction moment and independent unit','<p>Write what is known when the prediction is issued, who/what the result generalizes to, and which rows share a patient, family, specimen, run, lot or site. Grouped splitting keeps all dependent rows together.</p>');
  table(rb,[
    {goal:'New sample from known patient',split:'time-ordered within patient',stress:'future visit and temporal drift'},
    {goal:'New patient at known sites',split:'grouped by patient',stress:'biological generalization'},
    {goal:'New site/laboratory',split:'leave-site-out / external site',stress:'workflow and population shift'},
    {goal:'Future deployment',split:'temporal holdout',stress:'protocol, prevalence and instrument drift'},
    {goal:'New assay lot',split:'lot-blocked validation',stress:'manufacturing/analytical reproducibility'},
  ],[['goal','Deployment target'],['split','Minimum split'],['stress','What it tests']]);

  rb=rung(ch,2,'Feature selection must occur inside each training fold','<p>In nested CV, each outer fold is an unseen test set. The inner loop performs all feature selection and tuning. After choosing a configuration, refit on the outer-training data and predict the outer fold once.</p>');
  const f1=figure(rb,'High-dimensional leakage simulation','Every feature is pure noise. Compare selecting the most outcome-correlated feature once on all data versus selecting it independently inside each training fold.');
  let n=160,p=1000,K=5,repeats=80,seed=4;
  slider(f1.controls,{label:'samples n',min:60,max:500,step:20,value:n,onInput:v=>{n=v;paint1();}});slider(f1.controls,{label:'candidate features p',min:20,max:5000,step:20,value:p,onInput:v=>{p=v;paint1();}});select(f1.controls,{label:'outer folds',value:String(K),options:[['3','3'],['5','5'],['10','10']],onChange:v=>{K=+v;paint1();}});button(f1.controls,'New simulations',()=>{seed+=101;paint1();},true);
  const s1=stats(f1.root),F=frame(f1.body,{width:840,height:350,x:[.2,.9],y:[0,1],xLabel:'cross-validated AUC under no signal',yLabel:'relative frequency'}),l1=F.layer('hist');
  function paint1(){const sims=d3.range(repeats).map(i=>featureSelectionSim(seed+i,n,p,K)),sets=[{name:'selection before CV (leaky)',x:sims.map(d=>d.leaky),c:cat(3)},{name:'selection inside folds',x:sims.map(d=>d.nested),c:cat(0)}],ext=[.2,.9],bin=d3.bin().domain(ext).thresholds(28),bd=sets.map(z=>({...z,b:bin(z.x)})),mx=d3.max(bd.flatMap(z=>z.b),b=>b.length)||1;l1.selectAll('g.dist').data(bd).join(enter=>enter.append('g').attr('class','dist')).each(function(z,zi){d3.select(this).selectAll('rect').data(z.b).join('rect').attr('x',b=>F.x(b.x0)).attr('width',b=>Math.max(1,F.x(b.x1)-F.x(b.x0)-1)).attr('y',b=>F.y(b.length/mx)).attr('height',b=>F.h-F.y(b.length/mx)).attr('fill',z.c).attr('fill-opacity',zi?.35:.3);});l1.selectAll('line.chance').data([.5]).join('line').attr('class','chance').attr('x1',F.x(.5)).attr('x2',F.x(.5)).attr('y1',0).attr('y2',F.h).attr('stroke',ink()).attr('stroke-dasharray','4 3');const a=sets[0].x,b=sets[1].x;s1.set({'true signal':'none','mean leaky AUC':mean(a).toFixed(3),'mean nested AUC':mean(b).toFixed(3),'leaky AUC > 0.60':pct(mean(a.map(x=>x>.6)),1),'nested AUC > 0.60':pct(mean(b.map(x=>x>.6)),1),'simulations':repeats});}paint1();
  quiz(rb,'Why does inner-fold feature selection still vary across outer folds?','<p>Because selected features are part of the fitted pipeline and depend on training noise. That instability is real and must contribute to the outer performance estimate.</p>');

  rb=rung(ch,3,'Group splits prevent identity leakage','<p>When rows share a patient, a model can recognize stable patient-specific signatures instead of learning disease. Split groups first, then derive row indices. Stratification can be added at the group level.</p>');
  const f2=figure(rb,'Row split versus patient split','A nearest-neighbor classifier sees repeated measurements with a stable patient fingerprint. Compare random rows with all visits from a patient kept together.');
  let patients=100,reps=4,fingerprint=1.4,signal=.25,seed2=18;
  slider(f2.controls,{label:'patients',min:40,max:300,step:10,value:patients,onInput:v=>{patients=v;paint2();}});slider(f2.controls,{label:'visits / aliquots',min:2,max:10,step:1,value:reps,onInput:v=>{reps=v;paint2();}});slider(f2.controls,{label:'patient fingerprint',min:0,max:3,step:.1,value:fingerprint,fmt:v=>v.toFixed(1),onInput:v=>{fingerprint=v;paint2();}});slider(f2.controls,{label:'true disease signal',min:0,max:1.5,step:.05,value:signal,fmt:v=>v.toFixed(2),onInput:v=>{signal=v;paint2();}});
  const s2=stats(f2.root),G=frame(f2.body,{width:840,height:330,x:[0,1],y:[0,1],xLabel:'split strategy',yLabel:'AUC'}),l2=G.layer('bars');
  function paint2(){const R=40,vals=d3.range(R).map(i=>{const rows=patientStudy(seed2+i,patients,reps,fingerprint,signal);return{row:nearestAuc(rows,'row',seed2+i+999),patient:nearestAuc(rows,'patient',seed2+i+999)};}),D=[{name:'random row split',x:.3,v:mean(vals.map(d=>d.row.auc)),c:cat(3)},{name:'grouped patient split',x:.7,v:mean(vals.map(d=>d.patient.auc)),c:cat(0)}];l2.selectAll('rect').data(D).join('rect').attr('x',d=>G.x(d.x)-75).attr('width',150).attr('y',d=>G.y(d.v)).attr('height',d=>G.h-G.y(d.v)).attr('fill',d=>d.c).attr('fill-opacity',.55);l2.selectAll('text').data(D).join('text').attr('x',d=>G.x(d.x)).attr('y',d=>G.y(d.v)-10).attr('text-anchor','middle').attr('fill',ink()).attr('font-weight',700).text(d=>`${d.name}: ${d.v.toFixed(3)}`);s2.set({'mean row-split AUC':D[0].v.toFixed(3),'mean patient-split AUC':D[1].v.toFixed(3),'row split shared patients':mean(vals.map(d=>d.row.shared)).toFixed(0),'patient split shared patients':mean(vals.map(d=>d.patient.shared)).toFixed(0),'repeated simulations':R});}paint2();

  rb=rung(ch,4,'Fit preprocessing and tuning inside the same boundary','<p>Within each training fold: fit normalization/imputation/batch transformation, select features, tune hyperparameters, fit calibration and choose any threshold allowed by the protocol. Apply learned transformations unchanged to the fold. Use a pipeline object to make this mechanical.</p>');
  worked(rb,'A safe nested sequence','<ol><li>Hold out outer patients/sites.</li><li>Within outer training only, run grouped inner CV over the complete pipeline.</li><li>Select configuration and refit on all outer-training patients.</li><li>Predict outer patients once.</li><li>Aggregate outer predictions for performance and uncertainty.</li><li>After development, freeze one pipeline and evaluate the untouched locked cohort.</li></ol>');

  rb=rung(ch,5,'Internal validation is not external transport','<p>Random or grouped CV estimates reuse of the same data-generating environment. External sites and temporal cohorts test new workflows, prevalence, spectrum and measurement distributions. Report both; do not call a random holdout “external.”</p>');
  worked(rb,'When adaptation is legitimate','<p>If deployment permits unlabeled target normalization or labeled recalibration, specify it as part of the algorithm and validate that adaptation protocol prospectively. Quietly tuning on the external set converts it into development data.</p>');

  ch=chapter(main,'pitfalls','Pitfalls','Most leakage is procedural and survives a perfectly coded metric.');
  cards(ch,[
    {tag:'Identity',title:'Aliquots split independently',body:'Keep every row derived from one patient/specimen in one fold.'},
    {tag:'Selection',title:'Differential features chosen globally',body:'Outcome-guided screening belongs inside each training fold.'},
    {tag:'Preprocess',title:'Scaling/imputation before split',body:'Fit every learned transform on training data only.'},
    {tag:'Tuning',title:'Best outer fold model reported',body:'Outer folds estimate the selection procedure; they do not provide candidates to cherry-pick.'},
    {tag:'Threshold',title:'Cutoff optimized on locked labels',body:'Threshold is a fitted parameter and must be frozen or nested.'},
    {tag:'Duplicates',title:'Near-identical samples across sets',body:'Audit patient/specimen IDs, hashes, dates and lineage.'},
    {tag:'Site',title:'Random split hides batch shortcut',body:'Use site/batch/time holdouts aligned with deployment.'},
    {tag:'Iteration',title:'Repeated peeking at test results',body:'Human model selection overfits the test set; maintain a final untouched evaluation.'},
  ]);

  ch=chapter(main,'recap','Recap','Validation is a firewall around the future-use simulation.');
  recap(ch,['<b>Target:</b> define prediction time, future population and independent grouping unit.','<b>Pipeline:</b> include every data-dependent preprocessing, selection, tuning, calibration and threshold step.','<b>Nested CV:</b> inner loop selects; outer loop estimates the selected procedure.','<b>Groups:</b> keep patient/specimen/site dependencies together and audit duplicates.','<b>External:</b> new sites/times test transport beyond internal CV.','<b>Lock:</b> prespecify the final algorithm, exclusions and metrics before opening validation outcomes.']);
  code(ch,{Python:`from sklearn.pipeline import Pipeline\nfrom sklearn.model_selection import GroupKFold, GridSearchCV, cross_val_predict\npipe = Pipeline([('impute', SimpleImputer()),\n                 ('scale', StandardScaler()),\n                 ('select', SelectKBest()),\n                 ('model', LogisticRegression(max_iter=5000))])\ninner = GroupKFold(4); outer = GroupKFold(5)\nsearch = GridSearchCV(pipe, {'select__k':[20,100], 'model__C':[.1,1,10]}, cv=inner)\np = cross_val_predict(search, X, y, groups=patient_id, cv=outer, method='predict_proba')[:,1]`,R:`library(tidymodels)\n# Put normalization and feature selection in a recipe.\n# Use grouped/nested resamples; prep() occurs on each analysis fold only.\nouter <- group_vfold_cv(df, group=patient_id, v=5)\n# Tune within each outer analysis set, then assess once on its assessment set.`});
  seeAlso(ch,[['diagnostics','resampling','Bootstrap and permutation'],['concepts','cross-validation','Cross-validation'],['diagnostics','calibration-thresholds','Calibration and thresholds'],['diagnostics','diagnostic-performance','Diagnostic performance']]);
}
