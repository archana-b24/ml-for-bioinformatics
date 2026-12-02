# Statistics & ctDNA research notes

This track teaches statistical reasoning with deterministic synthetic data. It makes no clinical-performance claim and uses no public product number.

## Shared study

`scripts/build_diagnostics_study.py` creates `data/diagnostics/cohort.json` with seed 2400. Linked tables are `patients`, `samples`, `regions`, `observations` and `results`. Planted mechanisms include development, locked-validation and external cohorts; repeated visits; age/prevalence differences; low-input no-calls; Poisson unique-molecule sampling; correlated regional methylation; an external-site shift; imperfect comparators; and recurrence/censoring fields.

The JSON `truth` object records planted shifts. Results are for teaching and regression checks only.

## Statistical conventions

- The patient is the independent unit for clinical performance unless a lesson demonstrates a wrong analysis.
- Raw reads are never treated as independent starting molecules.
- Development, threshold locking and external validation are separate phases.
- Proportions retain numerator and denominator.
- Resampling carries all observations from a patient together.
- Longitudinal examples preserve chronology.
- Methylation examples retain coverage and show overdispersion and cell-mixture sensitivity.

## Reproducibility

The generator uses only the Python standard library. Two runs must produce byte-identical JSON. `scripts/check_diagnostics.py` validates schema, keys, invariants, routes, independent modules and required anatomy. Browser checks load diagnostics routes in light and dark themes, fail on console/render errors, exercise interview mode and can save screenshots.
