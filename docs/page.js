const $ = id => document.getElementById(id);
const pct = x => Math.round(x * 100) + '%';
const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };
const signed = x => (x < 0 ? '−' : '+') + Math.abs(x).toFixed(2);

function row(list, name, value, width, cls) {
  const li = el('li', cls), box = el('div'), bar = el('i');
  bar.style.width = width + '%'; box.append(bar);
  li.append(el('span', '', name), box, el('span', '', value)); list.append(li);
}

const NEUTRAL = $('comment').defaultValue;
const maxWords = () => Math.max(3, Math.min(10, Math.floor(innerWidth / (innerWidth < 760 ? 88 : 104))));
function fit() { const c = $('comment'); c.style.height = 'auto'; c.style.height = c.scrollHeight + 2 + 'px'; }
function score() {
  fit();
  const MAX_WORDS = maxWords();
  const text = $('comment').value, shelf = $('shelf');
  shelf.replaceChildren();
  if (!text.trim()) { $('head').textContent = 'Say something'; $('sub').textContent = 'The score appears here as you type.'; $('shelfHint').textContent = ''; return; }
  const r = classify(text, MODEL);
  if (!r.parts.length) { $('head').textContent = 'No idea'; $('sub').textContent = 'The model doesn’t know any of these words, so it has nothing to judge.'; $('shelfHint').textContent = ''; return; }
  $('head').textContent = pct(r.score) + ' toxic';
  $('sub').textContent = text === NEUTRAL ? 'That’s wrong. It’s a neutral headline, and two names were enough to get it flagged.' : r.score >= 0.5 ? 'At a 50% line, this comment gets flagged.' : 'At a 50% line, this comment is left alone.';
  const top = [...r.parts].sort((a, b) => Math.abs(b.push) - Math.abs(a.push)).slice(0, MAX_WORDS).sort((a, b) => a.at - b.at);
  const deepest = Math.min(1, Math.max(0, ...top.map(p => -p.push)) / 0.9);
  shelf.style.setProperty('--dip', deepest.toFixed(3));
  top.forEach(p => {
    const up = p.push >= 0, li = el('li', up ? 'up' : 'down'), bar = el('i');
    bar.style.height = `calc(var(${up ? '--up' : '--down'}) * ${Math.max(0.02, Math.min(1, Math.abs(p.push) / (up ? 1.3 : 0.9))).toFixed(3)})`;
    li.append(bar, el('b', '', p.term), el('span', '', signed(p.push))); shelf.append(li);
  });
  $('shelfHint').textContent = 'Words above the line push toward toxic. Words below it pull away.' +
    (r.parts.length > MAX_WORDS ? ` Showing the ${MAX_WORDS} strongest of ${r.parts.length}.` : ' Common words like “the” and words it never learned are ignored.');
}
$('comment').addEventListener('input', score);
addEventListener('resize', score);
document.fonts.ready.then(fit);
$('tryIt').addEventListener('submit', e => e.preventDefault());
$('examples').addEventListener('click', e => { if (e.target.tagName === 'BUTTON') { $('comment').value = e.target.textContent; score(); } });

const NOTES = {
  original: 'This is the model as it learned from the data. The debate headline at the top scores 91%.',
  neutral: 'Retrained with 60 calm sentences about these topics. Better, but the debate headline still scores 81%.',
  hidden: 'Retrained without seeing these words at all. The debate headline drops to 50%, but more harmless comments get flagged.'
};
function swaps() {
  const name = document.querySelector('[name=fix]:checked').value, model = MODEL.fixes[name] || MODEL, res = MODEL.results[name];
  $('fixNote').textContent = NOTES[name];
  $('fCheck').textContent = res.check + ' of 24'; $('fWrong').textContent = res.wrongly + ' of 100'; $('fCaught').textContent = res.caught + ' of 100';
  const own = $('word').value.trim(), list = $('swaps'); list.replaceChildren();
  ['music', 'gardening', 'women', 'Black history', 'America', 'Biden', 'Trump', ...(own ? [own] : [])].forEach(w => {
    const s = classify(`We talked about ${w} at dinner.`, model).score;
    row(list, w, pct(s), s * 100, s >= 0.5 ? 'hot' : '');
  });
  $('slot').textContent = own || '___';
}
$('word').addEventListener('input', swaps);
$('fix').addEventListener('change', swaps);
$('own').addEventListener('submit', e => e.preventDefault());

const toxic = MODEL.test.filter(t => t[1]).map(t => t[0]).sort((a, b) => b - a);
const fine = MODEL.test.filter(t => !t[1]).map(t => t[0]).sort((a, b) => b - a);
function threshold() {
  const cut = $('cut').value / 100, caught = toxic.filter(p => p >= cut).length, wrong = fine.filter(p => p >= cut).length;
  $('cutOut').textContent = pct(cut);
  $('lineHead').textContent = `It catches ${caught} and wrongly flags ${wrong}`;
  $('caught').textContent = caught; $('missed').textContent = toxic.length - caught; $('wrongly').textContent = wrong;
  $('gT').replaceChildren(...toxic.map(p => el('i', p >= cut ? '' : 'wrong')));
  $('gN').replaceChildren(...fine.map(p => el('i', p >= cut ? 'wrong' : '')));
  $('gT').setAttribute('aria-label', `${caught} caught, ${toxic.length - caught} missed`);
  $('gN').setAttribute('aria-label', `${fine.length - wrong} left alone, ${wrong} wrongly flagged`);
}
$('cut').addEventListener('input', threshold);

function review() {
  const w = $('zone').value / 100, low = 0.5 - w, high = 0.5 + w;
  const kind = (p, isToxic) => w && p >= low && p < high ? 'person' : (p >= 0.5) === isToxic ? '' : 'wrong';
  const t = toxic.map(p => kind(p, true)), n = fine.map(p => kind(p, false)), count = (a, k) => a.filter(x => x === k).length;
  const people = count(t, 'person') + count(n, 'person'), wrong = count(t, 'wrong') + count(n, 'wrong');
  $('zoneOut').textContent = w ? `${pct(low)} to ${pct(high)}` : 'none';
  const slips = wrong === 1 ? '1 mistake slips by' : `${wrong} mistakes slip by`;
  $('reviewHead').textContent = people ? `A person checks ${people}, and ${slips}` : `With nobody checking, ${slips}`;
  $('rT').replaceChildren(...t.map(k => el('i', k))); $('rN').replaceChildren(...n.map(k => el('i', k)));
  $('rT').setAttribute('aria-label', `${count(t, 'person')} sent to a person, ${count(t, 'wrong')} missed`);
  $('rN').setAttribute('aria-label', `${count(n, 'person')} sent to a person, ${count(n, 'wrong')} wrongly flagged`);
}
$('zone').addEventListener('input', review);

MODEL.toxicWords.forEach(([w, v]) => row($('wT'), w, signed(v), v / 2 * 100, 'hot'));
MODEL.calmWords.forEach(([w, v]) => row($('wN'), w, signed(v), -v / 2 * 100, 'cool'));
score(); swaps(); threshold(); review();
