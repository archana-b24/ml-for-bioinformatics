# Statistics & ctDNA lesson standard

Reference implementation: `js/topics/logistic-regression.js`.

A diagnostics lesson is bespoke only when it meets all of these requirements:

1. It is an individually authored module, not a wrapper around a generic content specification.
2. It follows the six-chapter lesson arc: what, why, where, how, pitfalls, recap.
3. Its opening defines the method in plain language before notation.
4. It contains at least two topic-specific interactive figures. A generic “more information reduces error” slider does not count.
5. The how chapter builds the method from hand-checkable arithmetic to the full model in numbered rungs.
6. It includes at least two fully computed worked examples and two self-check questions.
7. It uses the shared synthetic diagnostic study where patient or assay data are relevant.
8. Every displayed number is computed from the data or controls rather than copied into prose when practical.
9. It connects assumptions to a concrete ctDNA, methylation, NGS or diagnostic-validation decision.
10. Pitfalls use a symptom → cause → consequence → correction structure.
11. It ends with executable Python and R examples and links to adjacent lessons.
12. It passes syntax, light-theme and dark-theme browser review; a render check alone is insufficient.

The shared `_structured.js` and `_specs.js` files are temporary scaffolding. They must be deleted after every registered diagnostics page has an independent implementation.
