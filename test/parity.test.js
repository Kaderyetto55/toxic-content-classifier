// Proves the browser version gives the same score as Python on every comment.
const test = require('node:test'), assert = require('node:assert'), fs = require('node:fs'), path = require('node:path');
const classify = require('../docs/classify.js'), model = require('../docs/model.js');
const expected = require('./expected.json');

function firstColumn(csv) {
  const rows = []; let field = '', col = 0, quoted = false, text = '';
  for (let i = 0; i < csv.length; i++) {
    const c = csv[i];
    if (quoted) { if (c === '"') { if (csv[i + 1] === '"') { field += '"'; i++; } else quoted = false; } else field += c; }
    else if (c === '"') quoted = true;
    else if (c === ',') { if (col === 0) text = field; field = ''; col++; }
    else if (c === '\n') { rows.push(text); field = ''; col = 0; text = ''; }
    else if (c !== '\r') field += c;
  }
  if (col) rows.push(text);
  return rows.slice(1);
}

const versions = { original: model, ...model.fixes };
for (const name of Object.keys(versions)) test(`browser scores match scikit-learn on all 1,000 comments: ${name}`, () => {
  const texts = firstColumn(fs.readFileSync(path.join(__dirname, '../data/toxicity_en.csv'), 'utf8'));
  assert.equal(texts.length, expected[name].length);
  texts.forEach((t, i) => assert.ok(Math.abs(classify(t, versions[name]).score - expected[name][i]) < 0.001, `row ${i}`));
});
test('text with no known words does not crash', () => {
  assert.ok(Math.abs(classify('', model).score - 0.484) < 0.001);
  assert.ok(classify('constructor toString', model).score < 1);
});
