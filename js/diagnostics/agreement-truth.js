// Bespoke lesson: qualitative/quantitative agreement and imperfect reference standards.
import { header, figure, slider, select, checkbox, button, stats, seeAlso, tip, untip } from '../lib/ui.js';
import { frame, cat, css, ink, ink2, muted } from '../lib/plot.js';
import { rng, mean, sd } from '../lib/data.js';
import { lessonNav, chapter, prose, rung, worked, quiz, cards, table, code, recap } from '../lib/lesson.js';
import { loadDiagnosticStudy, diagnosticStudyCard, pct } from './_shared.js';
const d3=window.d3;
const div=(a,b)=>b?a/b:NaN;
function agreement(a,b){let pp=0,pn=0,np=0,nn=0;for(let i=0;i<a.length;i++){if(a[i]&&b[i])pp++;else if(a[i])pn++;else if(b[i])np++;else nn++;}const n=a.length,po=(pp+nn)/n,pa=(pp+pn)/n,pb=(pp+np)/n,pe=pa*pb+(1-pa)*(1-pb),k=(po-pe)/(1-pe);return{pp,pn,np,nn,po,pe,k,ppa:div(pp,pp+np),npa:div(nn,nn+pn),posAgree:div(2*pp,2*pp+pn+np),negAgree:div(2*nn,2*nn+pn+np)};}
function binaryPair(seed,n,prev,seA,spA,seB,spB,corr=.2){const r=rng(seed),rows=[];for(let i=0;i<n;i++){const truth=r()<prev?1:0,shared=r()<corr,u=r();let A,B;if(truth){A=shared?u<Math.min(seA,seB):r()<seA;B=shared?u<Math.min(seA,seB):r()<seB;}else{A=shared?u>Math.max(spA,spB):r()>spA;B=shared?u>Math.max(spA,spB):r()>spB;}rows.push({truth,A:+A,B:+B});}return rows;}

export default async function render(main){
  const study=await loadDiagnosticStudy();
  header(main,'Agreement and imperfect truth','Agreement asks whether methods give the same result; accuracy asks whether a result matches the target condition. These are not interchangeable. When the comparator is imperfect, report <b>positive and negative percent agreement</b> and reason explicitly about correlated errors, verification and discrepant resolution.');
  lessonNav(main);
  diagnosticStudyCard(main,study,'<b>Question for this page:</b> how should two assays be compared when neither is an error-free gold standard, and when do high agreement numbers mislead?');

  let ch=chapter(main,'what','What is agreement?','A paired comparison of results on the same units, separated from claims about biological truth.');
  table(ch,[
    {m:'Overall percent agreement',f:'(both + + both −)/n',use:'simple concordance',limit:'dominated by common class'},
    {m:'Positive percent agreement',f:'both + / comparator +',use:'agreement conditional on comparator positive',limit:'not sensitivity unless comparator is truth'},
    {m:'Negative percent agreement',f:'both − / comparator −',use:'agreement conditional on comparator negative',limit:'not specificity unless comparator is truth'},
    {m:'Positive/negative agreement',f:'2a/(2a+b+c), 2d/(2d+b+c)',use:'symmetric descriptive agreement',limit:'different denominator from PPA/NPA'},
    {m:'Cohen κ',f:'(observed−chance)/(1−chance)',use:'chance-corrected nominal agreement',limit:'prevalence and marginal paradoxes'},
    {m:'McNemar test',f:'uses discordant b versus c',use:'paired difference in positive rates',limit:'not a measure of agreement magnitude'},
  ],[['m','Measure'],['f','Formula'],['use','Use'],['limit','Caution']]);
  worked(ch,'PPA is not automatically sensitivity','<p>If a new assay agrees with 95 of 100 comparator-positive samples, PPA=95%. Calling this sensitivity assumes every comparator-positive sample truly has the target condition and comparator-negative samples define non-disease. With an imperfect comparator, keep the agreement language.</p>');

  ch=chapter(main,'why','Why distinguish agreement from truth?','Two methods can agree because they share the same bias or disagree because one is better.');
  prose(ch,'<p>Agreement contains no privileged direction unless a reference is designated. A highly specific but insensitive comparator can make true new-assay positives appear false. Conversely, assays that share extraction, targets or calling logic can make the same errors and show impressive agreement without high truth accuracy.</p>');
  quiz(ch,'Two assays agree on 99% of samples in a 1%-positive population. Is that strong evidence they identify positives similarly?','<p><b>No.</b> Both can call nearly everything negative. Inspect the full paired table, positive agreement and positive counts; overall agreement is dominated by negatives.</p>');

  ch=chapter(main,'where','Where are agreement studies used?','The sampling unit and comparator role determine the analysis.');
  cards(ch,[
    {tag:'Method comparison',title:'New assay versus established assay',body:'Use paired specimens; report PPA/NPA if reference truth is not established.'},
    {tag:'Replicates',title:'Within-run qualitative repeatability',body:'Agreement across replicate calls describes repeatability, with cluster-aware uncertainty.'},
    {tag:'Sites',title:'Reproducibility across laboratories',body:'Compare the same panel across site/operator/lot combinations.'},
    {tag:'Quantitative',title:'Molecular burden measurements',body:'Use Bland–Altman or Deming regression; correlation alone misses bias.'},
    {tag:'Readers',title:'Pathologist or adjudicator agreement',body:'Multi-rater κ/ICC and design-aware models separate case and reader effects.'},
    {tag:'Truth',title:'Composite or latent reference',body:'Multiple imperfect sources may support adjudication or latent-class models with assumptions.'},
  ]);

  ch=chapter(main,'how','How it works','Start with paired raw counts, then choose measures that match the result scale and comparator status.');
  let rb=rung(ch,1,'Build the paired 2×2 table','<p>For methods A and B, discordant cells A+/B− and A−/B+ carry the information about directional differences. Always show counts before percentages and keep both results on the same patient/specimen.</p>');
  worked(rb,'Paired qualitative results','<p>If 80 are +/+; 10 A+/B−; 5 A−/B+; and 905 −/−, overall agreement is 98.5%. Taking B as comparator, PPA=80/(80+5)=94.1% and NPA=905/(905+10)=98.9%. McNemar compares 10 versus 5 discordances; it does not test whether agreement is “good.”</p>');

  rb=rung(ch,2,'κ removes expected chance agreement—but creates a prevalence paradox','<p>κ compares observed agreement with that expected from the two marginal positive rates. When almost every sample is negative, expected chance agreement is already high; κ may be modest despite very high raw agreement. Report κ with the table and prevalence, not as a universal quality grade.</p>');
  const f1=figure(rb,'Prevalence and κ explorer','Two methods have fixed sensitivity and specificity against a simulated truth. Change prevalence and observe overall agreement, positive agreement and κ.');
  let prev=.1,se=.9,sp=.98,n=2000,seed=12;
  slider(f1.controls,{label:'prevalence',min:.005,max:.8,step:.005,value:prev,fmt:v=>pct(v,1),onInput:v=>{prev=v;paint1();}});slider(f1.controls,{label:'each method sensitivity',min:.5,max:1,step:.01,value:se,fmt:v=>pct(v),onInput:v=>{se=v;paint1();}});slider(f1.controls,{label:'each method specificity',min:.5,max:1,step:.01,value:sp,fmt:v=>pct(v),onInput:v=>{sp=v;paint1();}});button(f1.controls,'New paired sample',()=>{seed++;paint1();},true);
  const s1=stats(f1.root),F=frame(f1.body,{width:840,height:350,x:[0,1],y:[0,1],xLabel:'population prevalence',yLabel:'agreement measure'}),l1=F.layer('curves');
  function at(p){const rows=binaryPair(seed,n,p,se,sp,se,sp,0),a=agreement(rows.map(d=>d.A),rows.map(d=>d.B));return{p,...a};}
  function paint1(){const xs=d3.range(.005,.801,.01).map(at),curves=[{key:'po',c:cat(0),name:'overall agreement'},{key:'posAgree',c:cat(1),name:'positive agreement'},{key:'k',c:cat(3),name:'κ'}];l1.selectAll('path').data(curves).join('path').attr('fill','none').attr('stroke',d=>d.c).attr('stroke-width',2.7).attr('d',d=>d3.line().x(x=>F.x(x.p)).y(x=>F.y(x[d.key]))(xs));const a=at(prev);l1.selectAll('circle').data(curves).join('circle').attr('cx',F.x(prev)).attr('cy',d=>F.y(a[d.key])).attr('r',6).attr('fill',d=>d.c).attr('stroke',css('--surface'));s1.set({'overall agreement':pct(a.po,1),'expected chance agreement':pct(a.pe,1),'Cohen κ':a.k.toFixed(3),'positive agreement':pct(a.posAgree,1),'negative agreement':pct(a.negAgree,1),'paired n':n});}paint1();

  rb=rung(ch,3,'An imperfect comparator distorts apparent performance','<p>When B is treated as reference, PPA/NPA describe agreement with B. Shared errors can inflate apparent agreement; a more sensitive A can appear to have false positives against an insensitive B.</p>');
  const f2=figure(rb,'Comparator imperfection simulator','Method A is the index assay and B the comparator. Compare A’s true sensitivity/specificity with its apparent PPA/NPA against B. Correlated errors mimic shared workflow or targets.');
  let seA=.92,spA=.985,seB=.78,spB=.995,corr=.3,prev2=.08,seed2=31;
  slider(f2.controls,{label:'index sensitivity',min:.5,max:1,step:.01,value:seA,fmt:v=>pct(v),onInput:v=>{seA=v;paint2();}});slider(f2.controls,{label:'comparator sensitivity',min:.5,max:1,step:.01,value:seB,fmt:v=>pct(v),onInput:v=>{seB=v;paint2();}});slider(f2.controls,{label:'shared-error tendency',min:0,max:.9,step:.05,value:corr,fmt:v=>v.toFixed(2),onInput:v=>{corr=v;paint2();}});slider(f2.controls,{label:'prevalence',min:.01,max:.5,step:.01,value:prev2,fmt:v=>pct(v),onInput:v=>{prev2=v;paint2();}});
  const s2=stats(f2.root),G=frame(f2.body,{width:840,height:340,x:[0,4],y:[0,1],xLabel:'quantity',yLabel:'proportion'}),l2=G.layer('bars');
  function paint2(){const rows=binaryPair(seed2,5000,prev2,seA,spA,seB,spB,corr),a=agreement(rows.map(d=>d.A),rows.map(d=>d.B)),truth=agreement(rows.map(d=>d.A),rows.map(d=>d.truth)),D=[{name:'true sensitivity',v:truth.ppa,c:cat(0)},{name:'apparent PPA vs B',v:a.ppa,c:cat(1)},{name:'true specificity',v:truth.npa,c:cat(0)},{name:'apparent NPA vs B',v:a.npa,c:cat(1)}];l2.selectAll('rect').data(D).join('rect').attr('x',(d,i)=>G.x(i+.2)).attr('width',G.x(.8)-G.x(.2)).attr('y',d=>G.y(d.v)).attr('height',d=>G.h-G.y(d.v)).attr('fill',d=>d.c).attr('fill-opacity',.58);l2.selectAll('text').data(D).join('text').attr('x',(d,i)=>G.x(i+.5)).attr('y',d=>G.y(d.v)-9).attr('text-anchor','middle').attr('fill',ink()).attr('font-size',12).text(d=>`${d.name}: ${pct(d.v,1)}`);s2.set({'index true sensitivity':pct(truth.ppa,1),'PPA against comparator':pct(a.ppa,1),'index true specificity':pct(truth.npa,1),'NPA against comparator':pct(a.npa,1),'overall A–B agreement':pct(a.po,1),'discordant pairs':a.pn+a.np});}paint2();
  quiz(rb,'Can higher PPA after increasing shared errors mean both assays became more accurate?','<p><b>No.</b> Correlated mistakes can raise agreement while truth accuracy stays the same or worsens. Independence assumptions are central to latent-class analyses too.</p>');

  rb=rung(ch,4,'Quantitative agreement requires differences, not correlation','<p>Correlation measures association, not interchangeability. Bland–Altman plots difference A−B versus pair mean, estimating mean bias and limits of agreement bias±1.96·SD(differences). Proportional bias, heteroskedasticity and repeated measures require extensions.</p>');
  worked(rb,'Why r=0.99 can coexist with poor agreement','<p>If B=2A exactly, correlation is 1 but values are not interchangeable. If B=A+10, correlation is also 1 with constant bias 10. Deming regression handles error in both methods; concordance correlation combines precision and accuracy; neither replaces a clinically defined agreement limit.</p>');

  rb=rung(ch,5,'Reference strategies trade assumptions','<p>An error-free reference is rare. Options include clinical adjudication blinded to index results, composite reference standards, longitudinal outcome, discrepant resolution, and latent-class models. Each defines or assumes truth differently.</p>');
  table(rb,[
    {strategy:'Blinded adjudication',strength:'integrates multiple records',risk:'subjective; incorporation if index included'},
    {strategy:'Composite reference',strength:'uses complementary evidence',risk:'AND/OR rule changes target condition'},
    {strategy:'Discrepant resolution',strength:'investigates discordances',risk:'selection and incorporation bias; cannot simply “correct” table'},
    {strategy:'Latent-class model',strength:'no designated gold standard',risk:'conditional independence/identifiability assumptions'},
    {strategy:'Clinical follow-up',strength:'clinically meaningful outcome',risk:'time, treatment and loss-to-follow-up effects'},
  ],[['strategy','Strategy'],['strength','Potential strength'],['risk','Key risk']]);

  ch=chapter(main,'pitfalls','Pitfalls','High agreement can be trivial, shared-error-driven or disconnected from intended use.');
  cards(ch,[
    {tag:'Language',title:'PPA called sensitivity',body:'Reserve accuracy terms for a defensible reference truth.'},
    {tag:'Prevalence',title:'Overall agreement reported alone',body:'Common negatives dominate; show paired table and class-specific agreement.'},
    {tag:'κ',title:'κ treated as absolute quality score',body:'Interpret with marginals, prevalence and consequences.'},
    {tag:'Pairing',title:'Independent tests used for paired methods',body:'Use discordant-pair methods and patient-level bootstrap.'},
    {tag:'Quantitative',title:'Correlation used as agreement',body:'Inspect bias and limits of agreement against acceptable differences.'},
    {tag:'Reference',title:'Comparator errors ignored',body:'Agreement with an imperfect method is not truth accuracy.'},
    {tag:'Resolution',title:'Only discordances retested',body:'Discrepant resolution creates differential verification/incorporation bias.'},
    {tag:'Replicates',title:'Repeated pairs treated independently',body:'Cluster by specimen/patient and model site/operator/lot factors.'},
  ]);

  ch=chapter(main,'recap','Recap','Show the paired evidence and match claims to the reference standard.');
  recap(ch,['<b>Agreement ≠ accuracy:</b> methods can agree in shared error or disagree because one improves detection.','<b>Counts first:</b> report the full paired table, prevalence and denominators.','<b>PPA/NPA:</b> directional agreement with a comparator, not automatically sensitivity/specificity.','<b>κ:</b> chance-corrected but prevalence/marginal dependent; interpret alongside raw agreement.','<b>Quantitative:</b> use difference-based analysis and prespecified acceptable limits, not correlation alone.','<b>Truth:</b> reference/adjudication/latent strategies require explicit assumptions and bias analysis.']);
  code(ch,{Python:`from statsmodels.stats.contingency_tables import mcnemar\n# paired table: rows index assay, columns comparator\ntable = [[both_neg, index_neg_comp_pos],\n         [index_pos_comp_neg, both_pos]]\nprint(mcnemar(table, exact=True))\n# Quantitative pairs\ndiff = index_value - comparator_value\nloa = (diff.mean()-1.96*diff.std(ddof=1), diff.mean()+1.96*diff.std(ddof=1))`,R:`tab <- table(index, comparator)\nprop.table(tab)\nmcnemar.test(tab)\npsych::cohen.kappa(tab)\n# BlandAltmanLeh::bland.altman.plot(index_value, comparator_value)`});
  seeAlso(ch,[['diagnostics','diagnostic-performance','Diagnostic performance'],['diagnostics','precision-reproducibility','Precision and reproducibility'],['diagnostics','confidence-intervals','Confidence intervals'],['diagnostics','hierarchical-repeated','Hierarchical models']]);
}
