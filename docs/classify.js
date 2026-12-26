// The same steps scikit-learn runs: split into words, drop filler words,
// add two-word phrases, weigh by TF-IDF, normalise, then logistic regression.
function classify(text, model) {
  const stop = classify.stop || (classify.stop = new Set(model.stop));
  if (model.hide) text = text.replace(new RegExp(model.hide, 'gi'), ' ');
  const words = (text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || []).filter(w => !stop.has(w));
  const found = new Map();
  const add = (term, at) => {
    if (!Object.hasOwn(model.terms, term)) return;
    const seen = found.get(term);
    if (seen) seen.count++; else found.set(term, { term, at, count: 1 });
  };
  words.forEach((w, i) => { add(w, i); if (i + 1 < words.length) add(w + ' ' + words[i + 1], i + 0.5); });
  const parts = [...found.values()];
  parts.forEach(p => { p.value = p.count * model.terms[p.term][0]; });
  const norm = Math.hypot(...parts.map(p => p.value)) || 1;
  let sum = model.intercept;
  parts.forEach(p => { p.push = p.value / norm * model.terms[p.term][1]; sum += p.push; });
  return { score: 1 / (1 + Math.exp(-sum)), parts: parts.sort((a, b) => a.at - b.at) };
}
if (typeof module !== 'undefined') module.exports = classify;
