// Bespoke lesson: hypothesis tests, errors, effect sizes and prospective power.
import { header, figure, slider, select, stats, seeAlso, tip, untip } from '../lib/ui.js';
import { frame, cat, ink, ink2, muted } from '../lib/plot.js';
import { lessonNav, chapter, prose, rung, worked, quiz, cards, table, code, recap } from '../lib/lesson.js';
import { loadDiagnosticStudy, diagnosticStudyCard, pct } from './_shared.js';
const d3=window.d3;
const erf=x=>{const s=x<0?-1:1,a=Math.abs(x),t=1/(1+.3275911*a);return s*(1-(((((1.061405429*t-1.453152027)*t+1.421413741)*t-.284496736)*t+.254829592)*t)*Math.exp(-a*a));};
const Phi=z=>.5*(1+erf(z/Math.SQRT2));
function qnorm(p){let lo=-8,hi=8;for(let i=0;i<70;i++){const m=(lo+hi)/2;if(Phi(m)<p)lo=m;else hi=m;}return(lo+hi)/2;}
const pdf=(x,mu=0)=>Math.exp(-.5*(x-mu)**2)/Math.sqrt(2*Math.PI);
const fmtP=p=>p<.001?'< 0.001':p.toFixed(3);
function zPower(d,n,a,sides){const shift=d*Math.sqrt(n/2),c=qnorm(1-a/(sides===2?2:1));return sides===1?1-Phi(c-shift):1-Phi(c-shift)+Phi(-c-shift);}

export default async function render(main){
  const study=await loadDiagnosticStudy();
  header(main,'Hypothesis testing and power','A hypothesis test asks whether an observed statistic is unusually incompatible with a prespecified null model. A <b>p-value is graded evidence under that model</b>—not the probability that the null is true, an effect size or a guarantee of replication.');
  lessonNav(main);
  diagnosticStudyCard(main,study,'<b>Question for this page:</b> how should we test a biomarker or assay difference, and how many independent samples are needed to detect a scientifically meaningful effect?');

  let ch=chapter(main,'what','What is a hypothesis test?','Specify a model, statistic and error rule before looking at the answer.');
  prose(ch,'<p>A test begins with a <b>null hypothesis H<sub>0</sub></b>, such as equal mean molecule yield between extraction methods. It chooses a statistic whose distribution under H<sub>0</sub> is known or simulated. The p-value is the probability, <i>assuming H<sub>0</sub> and the rest of the model are correct</i>, of a statistic at least as extreme as the observed one.</p>');
  table(ch,[
    {t:'Estimand',m:'Population quantity the study targets',e:'difference in mean recovered molecules'},
    {t:'Null H₀',m:'Precise reference claim',e:'difference = 0'},
    {t:'Alternative H₁',m:'Values the design is intended to detect',e:'difference ≠ 0'},
    {t:'Test statistic',m:'Signal scaled by its uncertainty',e:'difference / standard error'},
    {t:'p-value',m:'Tail probability under H₀',e:'P(|Z| ≥ |z observed| | H₀)'},
    {t:'α',m:'False-positive rate when H₀ is true',e:'chosen in advance, often 0.05'},
    {t:'Power',m:'P(reject H₀ | a specified alternative)',e:'commonly planned for 80% or 90%'},
  ],[['t','Component'],['m','Meaning'],['e','Example']]);
  worked(ch,'What p = 0.03 actually says','<p>If the null model and assumptions held, results at least this incompatible with H₀ would occur about <b>3% of the time</b>. It does not say H₀ has 3% probability, replication has 97% probability or the effect is clinically important.</p>');

  ch=chapter(main,'why','Why do we need testing and power?','Testing controls a decision error; power makes a negative result interpretable.');
  prose(ch,'<p>Biological measurements vary across molecules, libraries, runs, sites and patients. A test calibrates how much random variation is required before a prespecified claim is made. Prospective power forces the team to name the <b>smallest effect worth detecting</b>, expected variability, independent unit, α and analysis before data arrive.</p>');
  table(ch,[{truth:'H₀ true',no:'Correct non-rejection (1−α)',yes:'Type I error (α): false positive'},{truth:'H₁ true at planned effect',no:'Type II error (β): false negative',yes:'Detection; power = 1−β'}],[['truth','Reality'],['no','Do not reject H₀'],['yes','Reject H₀']]);
  quiz(ch,'A comparison gives p = 0.18. Does that establish that the methods are equivalent?','<p><b>No.</b> Failure to reject equality can reflect little data or high noise. Equivalence requires a prespecified acceptable margin and a confidence interval contained inside that margin.</p>');

  ch=chapter(main,'where','Where is it used?','The test must follow the scientific question and sampling structure.');
  cards(ch,[
    {tag:'Analytical',title:'Compare extraction methods',body:'A paired analysis is efficient when both methods are run on aliquots from the same specimen.'},
    {tag:'Clinical',title:'Compare sensitivity',body:'Use independent or paired-proportion methods depending on whether assays see different or the same patients.'},
    {tag:'Biomarkers',title:'Test a regression coefficient',body:'Wald, score or likelihood-ratio tests ask whether an adjusted association differs from zero.'},
    {tag:'High-dimensional',title:'Screen loci or variants',body:'Thousands of hypotheses require family-wise or false-discovery-rate control.'},
    {tag:'Validation',title:'Meet a performance claim',body:'One-sided tests or confidence bounds may target a prespecified minimum—not merely difference from zero.'},
    {tag:'Longitudinal',title:'Detect change after treatment',body:'Repeated measures require patient-level pairing or a mixed model; visits are not independent patients.'},
  ]);

  ch=chapter(main,'how','How it works','Build from one observed statistic to a study designed for a meaningful alternative.');
  let rb=rung(ch,1,'Turn an estimate into a standardized statistic','<p>For two independent groups with common SD σ and n observations per group, SE(ȳ₁−ȳ₀)=σ√(2/n). The z statistic is the observed difference divided by this SE. Under H₀ and the assumptions, Z is approximately N(0,1).</p>');
  worked(rb,'Observed extraction-method comparison','<p>Mean recovery differs by 12 molecules, σ≈20 and n=40 independent samples per method. SE=20√(2/40)=4.47, so z=12/4.47=<b>2.68</b> and two-sided p≈<b>0.007</b>. Standardized d=12/20=<b>0.60</b>; report the raw difference and interval too.</p>');

  rb=rung(ch,2,'A p-value is tail area under the null—not the alternative','<p>The rejection boundary comes from the null distribution. Power is the area beyond that same boundary when the statistic follows its distribution under a specified true effect.</p>');
  const f1=figure(rb,'Null tails, observed evidence and power','Blue is the z statistic under H₀; orange is its distribution under a chosen effect. Null tail area totals α; alternative tail area is power.');
  let d=.5,n=40,alpha=.05,sides=2,obs=2.2;
  slider(f1.controls,{label:'standardized effect d',min:0,max:1.5,step:.05,value:d,fmt:v=>v.toFixed(2),onInput:v=>{d=v;paint1();}});
  slider(f1.controls,{label:'independent n per group',min:5,max:300,step:1,value:n,onInput:v=>{n=v;paint1();}});
  select(f1.controls,{label:'Alternative',value:String(sides),options:[['2','Two-sided'],['1','One-sided, positive']],onChange:v=>{sides=+v;paint1();}});
  select(f1.controls,{label:'α',value:String(alpha),options:[['0.1','0.10'],['0.05','0.05'],['0.01','0.01'],['0.001','0.001']],onChange:v=>{alpha=+v;paint1();}});
  slider(f1.controls,{label:'observed z',min:-5,max:5,step:.1,value:obs,fmt:v=>v.toFixed(1),onInput:v=>{obs=v;paint1();}});
  const s1=stats(f1.root),F=frame(f1.body,{width:840,height:360,x:[-5,7],y:[0,.43],xLabel:'z statistic',yLabel:'density'}),l1=F.layer('curves');
  function area(xs,mu,reject){const keep=xs.filter(reject);if(!keep.length)return'';return`M${F.x(keep[0])},${F.y(0)}L${keep.map(x=>`${F.x(x)},${F.y(pdf(x,mu))}`).join('L')}L${F.x(keep.at(-1))},${F.y(0)}Z`;}
  function paint1(){const xs=d3.range(-5,7.01,.03),shift=d*Math.sqrt(n/2),crit=qnorm(1-alpha/(sides===2?2:1)),reject=x=>sides===2?Math.abs(x)>=crit:x>=crit,curves=[{mu:0,c:cat(0)},{mu:shift,c:cat(1)}];l1.selectAll('path.curve').data(curves).join('path').attr('class','curve').attr('fill','none').attr('stroke',x=>x.c).attr('stroke-width',2.5).attr('d',x=>d3.line().x(v=>F.x(v)).y(v=>F.y(pdf(v,x.mu)))(xs));l1.selectAll('path.area').data(curves).join('path').attr('class','area').attr('d',x=>area(xs,x.mu,reject)).attr('fill',x=>x.c).attr('fill-opacity',(x,i)=>i?.28:.18);l1.selectAll('line.bound').data(sides===2?[-crit,crit]:[crit]).join('line').attr('class','bound').attr('x1',x=>F.x(x)).attr('x2',x=>F.x(x)).attr('y1',F.y(0)).attr('y2',F.y(.4)).attr('stroke',ink2()).attr('stroke-dasharray','4 3');l1.selectAll('line.obs').data([obs]).join('line').attr('class','obs').attr('x1',F.x(obs)).attr('x2',F.x(obs)).attr('y1',F.y(0)).attr('y2',F.y(.41)).attr('stroke',cat(3)).attr('stroke-width',2);const p=sides===2?2*(1-Phi(Math.abs(obs))):1-Phi(obs);s1.set({'critical z':crit.toFixed(2),'observed p':fmtP(Math.max(0,Math.min(1,p))),'reject?':p<=alpha?'yes':'no','power':pct(zPower(d,n,alpha,sides),1),'alternative mean z':shift.toFixed(2)});}paint1();

  rb=rung(ch,3,'Power belongs to a specific alternative','<p>There is no single “power of a study.” Power changes with the true effect. Plan around the smallest meaningful effect—not an optimistic pilot estimate or the effect observed after the study.</p>');
  const f2=figure(rb,'Prospective power and sample-size explorer','Curves show power across independent samples per group. The vertical marker is the first n meeting the selected target.');
  let d2=.4,a2=.05,target=.8,sides2=2;
  slider(f2.controls,{label:'minimum effect d',min:.05,max:1.2,step:.05,value:d2,fmt:v=>v.toFixed(2),onInput:v=>{d2=v;paint2();}});
  select(f2.controls,{label:'α',value:String(a2),options:[['0.1','0.10'],['0.05','0.05'],['0.01','0.01'],['0.001','0.001']],onChange:v=>{a2=+v;paint2();}});
  select(f2.controls,{label:'Alternative',value:String(sides2),options:[['2','Two-sided'],['1','One-sided, positive']],onChange:v=>{sides2=+v;paint2();}});
  slider(f2.controls,{label:'target power',min:.6,max:.99,step:.01,value:target,fmt:v=>pct(v),onInput:v=>{target=v;paint2();}});
  const s2=stats(f2.root),G=frame(f2.body,{width:840,height:350,x:[5,500],y:[0,1],xLabel:'independent samples per group',yLabel:'power'}),l2=G.layer('power');
  function paint2(){const ns=d3.range(5,501),effects=[d2,Math.max(.05,d2*.75),d2*1.25],D=effects.map((e,i)=>({e,i,pts:ns.map(n=>[n,zPower(e,n,a2,sides2)])}));l2.selectAll('path.curve').data(D).join('path').attr('class','curve').attr('fill','none').attr('stroke',x=>cat(x.i)).attr('stroke-width',(x,i)=>i?1.7:3).attr('d',x=>d3.line().x(v=>G.x(v[0])).y(v=>G.y(v[1]))(x.pts)).on('mousemove',(ev,x)=>tip(ev,`effect d=${x.e.toFixed(2)}`)).on('mouseleave',untip);const need=ns.find(n=>zPower(d2,n,a2,sides2)>=target)||'>500';l2.selectAll('line.target').data([target]).join('line').attr('class','target').attr('x1',0).attr('x2',G.w).attr('y1',G.y(target)).attr('y2',G.y(target)).attr('stroke',muted()).attr('stroke-dasharray','5 4');l2.selectAll('line.need').data(typeof need==='number'?[need]:[]).join('line').attr('class','need').attr('x1',x=>G.x(x)).attr('x2',x=>G.x(x)).attr('y1',G.y(0)).attr('y2',G.y(target)).attr('stroke',ink()).attr('stroke-width',2);s2.set({'minimum effect d':d2.toFixed(2),'target power':pct(target),'required n per group':need,'total samples':typeof need==='number'?2*need:'> 1,000','power at n=50':pct(zPower(d2,50,a2,sides2),1)});}paint2();
  quiz(rb,'Why is observed post-hoc power usually unhelpful?','<p>It substitutes the noisy observed effect into the formula, making it essentially a transformation of the p-value. Report estimate and interval; use prospective power for design.</p>');

  rb=rung(ch,4,'Design determines the effective n','<p>Power formulas count independent experimental units. Ten aliquots from one patient are useful for repeatability but are not ten patients. Pairing can increase power by removing between-patient variation; clustering decreases effective information.</p>');
  worked(rb,'Paired versus unpaired assay comparison','<p>If two assays are run on the same 80 patients, analyze within-patient differences or discordant calls. Treating 160 results as independent discards pairing and estimates the wrong variance. For multiple draws per patient, the patient—not the tube—is usually the independent unit.</p>');
  rb=rung(ch,5,'Multiplicity changes the rejection rule','<p>At α=0.05, testing 1,000 true nulls yields about 50 false positives on average. Bonferroni controls the chance of any false positive using α/m; Benjamini–Hochberg controls the expected false-discovery proportion among discoveries under its assumptions.</p>');
  worked(rb,'One marker versus a panel search','<p>A prespecified primary marker tested once may use α=0.05. Screening 10,000 loci at that same threshold is a different problem. Separate discovery from locked validation, report the hypothesis family and apply the planned correction.</p>');

  ch=chapter(main,'pitfalls','Pitfalls','A small p-value cannot rescue a badly posed question or dependent data.');
  cards(ch,[
    {tag:'Meaning',title:'p interpreted as P(H₀ | data)',body:'A p-value is calculated under H₀; it does not assign posterior probability to hypotheses.'},
    {tag:'Magnitude',title:'Significance mistaken for importance',body:'Large n makes tiny effects significant. Report effect size, interval and decision threshold.'},
    {tag:'Design',title:'Technical replicates inflate n',body:'Pseudoreplication makes SE too small. Identify patient, specimen, run and molecule levels.'},
    {tag:'Direction',title:'One-sided test chosen after seeing data',body:'Direction must be prespecified; one-sided tests ignore harm in the opposite direction.'},
    {tag:'Multiplicity',title:'Repeated looks and endpoints',body:'Unplanned selection inflates Type I error. Use a hierarchy, correction or valid sequential design.'},
    {tag:'Negative result',title:'Non-significance called equivalence',body:'Equivalence and non-inferiority need meaningful margins and confidence intervals.'},
    {tag:'Assumptions',title:'Wrong null distribution',body:'Skew, heteroskedasticity or small counts may require robust, exact, permutation or model-based tests.'},
    {tag:'Planning',title:'Pilot effect treated as truth',body:'Winner’s curse causes underpowered studies. Plan across plausible effects/SDs and allow for exclusions.'},
  ]);
  ch=chapter(main,'recap','Recap','Testing is a calibrated decision procedure; estimation supplies scientific meaning.');
  recap(ch,['<b>p-value:</b> tail probability under a prespecified null model—not P(H₀ | data).','<b>α:</b> Type I error; <b>β:</b> Type II error; <b>power:</b> 1−β at a named alternative.','<b>Plan:</b> estimand, meaningful effect, variability, α, power, sidedness and independent unit.','<b>Report:</b> raw effect, interval, p-value and denominators.','<b>Multiplicity:</b> define the family of claims and control its error rate.','<b>Negative evidence:</b> p>0.05 is not proof of sameness.']);
  code(ch,{Python:`from statsmodels.stats.power import TTestIndPower\nn = TTestIndPower().solve_power(\n    effect_size=0.4, alpha=0.05, power=0.90,\n    alternative='two-sided')\nprint(n)  # independent samples per group`,R:`power.t.test(delta=8, sd=20, sig.level=.05,\n             power=.90, type="two.sample",\n             alternative="two.sided")\n# Paired design: use type="paired" and SD of differences.`});
  seeAlso(ch,[['diagnostics','confidence-intervals','Confidence intervals'],['diagnostics','resampling','Resampling and permutation'],['fundamentals','multiple-testing','Multiple testing and FDR'],['diagnostics','hierarchical-repeated','Hierarchical models']]);
}
