// Narration scripts for "What is machine learning?" (js/topics/what-is-ml.js). Proof of concept for Listen & Learn.
// Written to be heard, not read: short sentences, no tables, symbols spelled out, no study numbers
// (the lesson computes those from data/study/cohort.json at render time, so typed-in numbers could go stale).
// Keys are the lesson's chapter keys (js/lib/lesson.js ARC); each value is a list of paragraphs.
// Format and conventions: docs/LISTEN.md.

export default {
  // ---------------------------------------------------------------------------------------------------------------
  // Explain: a conversational walk through the lesson, as a tutor would talk it through
  // ---------------------------------------------------------------------------------------------------------------
  explain: {
    what: [
      'Start with the simplest definition. Machine learning means learning a rule from examples, instead of writing that rule by hand.',
      'Picture the lung cancer cohort used throughout this site. Each patient had a tumour biopsy, and each was treated with an anti PD-1 antibody. For every patient we know a handful of measurements, such as the interferon gamma score and the tumour mutational burden, and we know whether they responded.',
      'In classical programming, a person would look at that and write a rule, for example: respond if PD-L1 is at least fifty percent. In machine learning, the person only chooses a family of possible rules, say, respond if interferon gamma is above some cut-off. The algorithm then tries cut-offs and keeps the one that fits the examples best.',
      'The most important point is this: the rule is not judged on the examples it was fitted to. It is judged on new patients it has never seen. Examples in, rule out, rule judged on new examples. Every lesson on this site is a variation of that loop.',
      'There are three broad kinds of learning, and they differ in what the examples contain, not in the mathematics. Supervised learning has a known answer for each example, like response. Unsupervised learning has measurements only, and looks for structure such as groups of similar patients. Self-supervised learning hides part of each example and learns to predict the hidden part, which is the idea behind foundation models.',
    ],
    why: [
      'Why learn a rule rather than write one? Because the biology that decides response is not known in advance, and it usually involves several measurements at once. A hand-written rule encodes a guess. A learned rule is fitted to data, and it can be checked on new patients.',
      'On the page, a table compares a hand-written PD-L1 rule with learned rules and with the true rule of the simulation. The learned rules come close to the true rule. Notice that even the true rule makes mistakes. Two patients with identical biopsies can still have different outcomes. That is called irreducible error, and no model can get below it.',
      'This chapter also separates machine learning from classical statistics. They often fit exactly the same model. The difference is the question. Statistics asks: is there an effect, how large is it, and how sure are we? That is inference. Machine learning asks: what will happen for this new patient? That is prediction.',
      'A single logistic regression can answer both. Read one way, its coefficient states how much a doubling of mutational burden changes the odds of response, with a confidence interval. Read the other way, it ranks new patients, and that ranking is checked directly on a held-out hospital. Many real analyses need both views.',
    ],
    where: [
      'Machine learning appears at many steps of a bioinformatics analysis.',
      'Supervised learning predicts treatment response, labels cell types in new single-cell data using classifiers trained on reference atlases, estimates biological age from DNA methylation, and ranks genetic variants by how likely they are to be harmful.',
      'Unsupervised learning finds molecular subtypes of tumours, finds clusters of cells in every single-cell workflow, and gives the first quality check of any dataset: a PCA plot coloured by batch.',
      'Self-supervised learning powers single-cell foundation models and protein language models. They are trained by hiding part of each cell or sequence and predicting it.',
      'It is equally important to know when not to use it. If the question is about an effect rather than a prediction, use a pre-specified statistical model. With tens of samples and thousands of features, there may not be enough data to both fit and test a rule. And a model fitted to observational data does not, on its own, show what would happen under a different treatment.',
    ],
    how: [
      'How does learning work? The page builds it up in six steps, all on the same cohort.',
      'Step one is the examples. The patients from two hospitals are used to learn. Patients from a third hospital are kept aside, purely to check the rules. Splitting by hospital is stricter than a random split, because a new hospital has a different mix of patients, just as it would in practice.',
      'Step two is learning as search. Take the simplest rule family, one cut-off on one measurement. Learning means trying every cut-off and keeping the one that classifies the most training patients correctly. Every learning method has the same three ingredients, all visible here: a model family, a loss that scores each candidate, and an optimiser that searches for the lowest loss. Larger models have more parameters and a more elaborate search.',
      'Step three checks the rules on new patients. A rule always looks somewhat better on its own training data, because the search also fits the noise. Measurements with no real effect, such as proliferation or age, still find a cut-off that looks useful in training, and then fall back to the baseline on the new hospital. Every result should be compared with the baseline of predicting no response for everyone.',
      'Step four is a lab on how much data learning needs. A model is trained on a small number of patients and tested on the held-out hospital. With few patients the results are poor and vary a lot from draw to draw. As the sample grows, performance rises and steadies, approaching the ceiling set by irreducible error.',
      'Step five learns without labels. K-means clustering sees only two immune scores, never the outcome, and still recovers the three hidden immune phenotypes quite well. But k is a choice, and k-means returns k groups whether or not k real groups exist. Treat clusters as hypotheses.',
      'Step six creates labels from the data itself. Hide one measurement and predict it from the others. The immune measurements predict each other well, because they share one cause, while mutational burden cannot be recovered. That is self-supervision, and foundation models do the same thing at enormous scale.',
    ],
    pitfalls: [
      'Several pitfalls are common.',
      'Judging a model on its own training data makes it look better than it is. Always judge on held-out data. Reporting performance without a baseline hides whether the model learned anything at all. Choosing the best of many models on the same data used to report it also inflates the result.',
      'Prediction is not mechanism. PD-L1 tracks response because it is induced by the same immune activity, not because it causes response. A model can use it well and still reveal nothing about biology.',
      'Watch for distribution shift, where a new hospital or assay differs from the training data, and for leakage, where information from test patients sneaks into training, for example by normalising or selecting genes on all samples before splitting. The remedy: split first, then fit every data-driven step on the training part only.',
    ],
    recap: [
      'In summary. Machine learning learns a rule from examples and judges it on new examples. Supervised, unsupervised and self-supervised learning differ in what the examples contain. Every method combines a model family, a loss, and an optimiser. Statistics and machine learning often share models but ask different questions: inference versus prediction. And no model beats the irreducible noise in the outcome.',
      'The next lesson, on train and test splits and overfitting, takes the idea of judging on new data and makes it precise.',
    ],
  },

  // ---------------------------------------------------------------------------------------------------------------
  // Quick revision: the high-yield points only, for a second or third pass
  // ---------------------------------------------------------------------------------------------------------------
  revision: {
    what: [
      'Quick revision: what is machine learning. Machine learning learns a rule from examples instead of writing it by hand. The loop is: examples in, rule out, rule judged on new examples.',
      'Three kinds. Supervised: each example has a known label. Unsupervised: measurements only; find structure. Self-supervised: hide part of the data and predict it.',
    ],
    why: [
      'Use it when the rule is unknown and depends on several measurements. Irreducible error means even the true rule makes mistakes.',
      'Statistics asks about effects and their uncertainty: inference. Machine learning asks about new samples: prediction. One model can serve both.',
    ],
    where: [
      'Supervised: response prediction, cell-type annotation, epigenetic clocks, variant scores. Unsupervised: subtypes, cell clusters, batch checks. Self-supervised: foundation models and protein language models.',
      'Do not use it for effect estimates, for tiny labelled datasets, or for causal claims.',
    ],
    how: [
      'Every method has a model family, a loss, and an optimiser. Training performance is optimistic; judge on held-out data and compare with a baseline. More data helps, up to the irreducible error. Clusters are hypotheses. Self-supervision learns structure without outcomes.',
    ],
    pitfalls: [
      'Pitfalls: judging on training data, no baseline, selecting on the same data used to report it, reading prediction as mechanism, distribution shift, and leakage. Split first, then fit everything on the training part only.',
    ],
  },
};
