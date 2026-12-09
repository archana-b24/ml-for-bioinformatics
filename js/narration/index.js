// Listen & Learn: which lessons have scripted narration, and in which modes.
// Key = '<dir>/<id>' (the lesson module path under js/), value = modes present in js/narration/<dir>/<id>.js.
// Read Aloud needs no entry: it works on every lesson from the page itself.
// Listing a lesson here is what makes its Explain / Quick revision options selectable (no 404 probing).
// How to add one: docs/LISTEN.md.

export const NARRATION = {
  'topics/what-is-ml': ['explain', 'revision'],
};
