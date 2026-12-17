// The browser only draws. Every result it shows was computed by the Python engine.
const $ = id => document.getElementById(id), SIDES = ['a', 'b'], LETTER = { a: 'A', b: 'B' }, COLOR = { a: '#c47d00', b: '#e0559f' };
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e };
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v)), STAY = 8, WORDS = ['east', 'north-east', 'north', 'north-west', 'west', 'south-west', 'south', 'south-east'];
const m = v => `${+v.toFixed(1)} m`, pct = v => v >= .99 ? (Math.floor(v * 1000 + 1e-6) / 10) + '%' : Math.floor(v * 100 + 1e-6) + '%', rule = l => +(l * 100).toFixed(1) + '%';
const DEFAULT = { room: 20, sigma: 8, strength: 100, light: [16, 4], start: [3, 16], seed: 9046, a: 'greedy', b: 'info_gain' };
let options, setup = structuredClone(DEFAULT), run = null, race = null, level = .99, time = 0, playing = false, reachNow = null;

async function api(path, method = 'GET', body) {
  let r, data;
  try {
    r = await fetch(path, { method, body: body && JSON.stringify(body), headers: body ? { 'Content-Type': 'application/json' } : {} });
    data = await r.json();
  } catch { throw new Error('The simulation server is not answering. Start it again with: python -m sandbox') }
  if (!r.ok) throw new Error(data.error || 'Something went wrong.');
  return data;
}

// ---------- setting up the room ----------
const physics = s => ({ room: s.room, sigma: s.sigma, strength: s.strength, light: s.light, start: s.start, seed: s.seed });
const same = () => run && JSON.stringify(physics(setup)) === JSON.stringify(run.setup) && SIDES.every(s => setup[s] === run[s].planner);
function surface(canvas) {
  const box = canvas.getBoundingClientRect(), d = devicePixelRatio || 1, w = Math.round(box.width * d), h = Math.round(box.height * d);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h }
  const x = canvas.getContext('2d'); x.setTransform(d, 0, 0, d, 0, 0); x.clearRect(0, 0, box.width, box.height);
  return [x, box.width, box.height];
}
function drawPlan() {
  const [x, S] = surface($('plan')), k = S / setup.room, shown = $('truth').checked;
  if (!S) return;
  x.strokeStyle = '#1d222b'; x.lineWidth = 1; x.beginPath();
  for (let v = 5; v < setup.room; v += 5) { x.moveTo(v * k, 0); x.lineTo(v * k, S); x.moveTo(0, S - v * k); x.lineTo(S, S - v * k) }
  x.stroke();
  if (shown) { // the glow is decoration, the dashed ring comes from the engine
    const lx = setup.light[0] * k, ly = S - setup.light[1] * k, g = x.createRadialGradient(lx, ly, 0, lx, ly, S * .3);
    g.addColorStop(0, 'rgba(255,246,214,.75)'); g.addColorStop(.18, 'rgba(255,226,150,.28)'); g.addColorStop(1, 'rgba(255,220,140,0)');
    x.fillStyle = g; x.fillRect(0, 0, S, S);
    if (reachNow) { x.strokeStyle = 'rgba(255,255,255,.6)'; x.setLineDash([4, 5]); x.beginPath(); x.arc(lx, ly, reachNow * k, 0, 7); x.stroke(); x.setLineDash([]) }
  }
  for (const name of ['light', 'start']) { const [px, py] = setup[name]; $(name).style.left = px / setup.room * 100 + '%'; $(name).style.top = 100 - py / setup.room * 100 + '%' }
  $('light').hidden = !shown;
}
function showSetup() {
  const at = p => `${p[0].toFixed(1)}, ${p[1].toFixed(1)}`, apart = Math.hypot(setup.light[0] - setup.start[0], setup.light[1] - setup.start[1]);
  $('where').textContent = $('truth').checked ? `Light at ${at(setup.light)}. Robot at ${at(setup.start)}. ${m(apart)} apart.` : `The light is hidden. Robot at ${at(setup.start)}.`;
  $('light').setAttribute('aria-label', `Light, ${at(setup.light)} metres`); $('start').setAttribute('aria-label', `Robot start, ${at(setup.start)} metres`);
  for (const [id, key, unit] of [['sigma', 'sigma', ''], ['size', 'room', ' m'], ['strength', 'strength', '']]) { $(id).value = setup[key]; $(id + 'out').textContent = setup[key] + unit }
  for (const s of SIDES) { $(s).value = setup[s]; $('about' + s).textContent = options.strategies.find(o => o.name === setup[s]).about }
  $('stale').hidden = !run || same();
  drawPlan(); askReach();
  try { localStorage.setItem('signal-seeker', JSON.stringify(setup)) } catch { }
}
let reachKey = '', reachTimer;
function askReach() {
  const key = setup.sigma + '/' + setup.strength;
  if (key === reachKey) return;
  reachKey = key; clearTimeout(reachTimer);
  reachTimer = setTimeout(async () => {
    try {
      const r = await api('/api/reach', 'POST', { setup: physics(setup) });
      if (key === reachKey) { reachNow = r.reach; $('reach').textContent = `Dashed ring: beyond ${m(r.reach)}, the light is fainter than the noise.`; drawPlan() }
    } catch { reachKey = '' }
  }, 120);
}
const round = v => Math.round(v * 10) / 10;
function place(name, px, py) { setup[name] = [round(clamp(px, 0, setup.room)), round(clamp(py, 0, setup.room))]; showSetup() }
for (const name of ['light', 'start']) {
  const pin = $(name); let grab = null;
  pin.onpointerdown = e => { if (e.button) return; const b = pin.getBoundingClientRect(); grab = [e.clientX - b.left - b.width / 2, e.clientY - b.top - b.height / 2]; pin.setPointerCapture(e.pointerId) };
  pin.onpointermove = e => { if (!grab) return; const b = $('room').getBoundingClientRect(), k = setup.room / b.width; place(name, (e.clientX - grab[0] - b.left) * k, (b.bottom - e.clientY + grab[1]) * k) };
  pin.onpointerup = pin.onpointercancel = pin.onlostpointercapture = () => { grab = null };
  pin.onkeydown = e => {
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key], n = e.shiftKey ? 1 : .1;
    if (d) { e.preventDefault(); place(name, setup[name][0] + d[0] * n, setup[name][1] + d[1] * n) }
  };
}
$('sigma').oninput = e => { setup.sigma = +e.target.value; showSetup() };
$('strength').oninput = e => { setup.strength = +e.target.value; showSetup() };
$('size').oninput = e => { const r = +e.target.value, f = r / setup.room; setup.room = r; for (const n of ['light', 'start']) setup[n] = setup[n].map(v => round(clamp(v * f, 0, r))); showSetup() };
$('seed').oninput = e => { if (e.target.validity.valid) { setup.seed = e.target.valueAsNumber; showSetup() } }; // the form refuses to run while it is invalid
const anySeed = () => Math.floor(Math.random() * 10000), newSeed = v => { setup.seed = v; $('seed').value = v };
$('reroll').onclick = () => { newSeed(anySeed()); showSetup() };
$('shuffle').onclick = () => { const spot = () => [0, 0].map(() => round(Math.random() * setup.room)); setup.light = spot(); setup.start = spot(); newSeed(anySeed()); showSetup() };
$('reset').onclick = () => { setup = structuredClone(DEFAULT); newSeed(setup.seed); showSetup() };
for (const s of SIDES) $(s).onchange = e => { setup[s] = e.target.value; showSetup() };

// ---------- running ----------
const say = (text, bad) => { $('message').textContent = text; $('message').className = bad ? 'bad' : '' };
function busy(on) { $('busy').hidden = !on; $('run').hidden = on }
$('setup').onsubmit = async e => {
  e.preventDefault();
  if (race) return;
  const mine = race = { id: null, dropped: false }, asked = structuredClone(setup), focused = document.activeElement === $('run');
  say(''); $('progress').value = 0; $('worklabel').textContent = 'Starting'; busy(true); if (focused) $('cancel').focus();
  try {
    const { id, limit } = await api('/api/races', 'POST', { setup: physics(asked), planners: SIDES.map(s => asked[s]) });
    mine.id = id;
    if (mine.dropped) { api('/api/races/' + id, 'DELETE').catch(() => { }); return }
    for (; ;) {
      const s = await api('/api/races/' + id);
      if (mine.dropped) return;
      if (s.state === 'failed') throw new Error('The simulation stopped unexpectedly. Run it again.');
      if (s.state === 'cancelled') throw new Error('The run was cancelled.');
      if (s.state === 'done') break;
      $('worklabel').textContent = `Reading ${s.readings[0]} and ${s.readings[1]}, at most ${limit}`; $('progress').value = (s.readings[0] + s.readings[1]) / 2 / limit;
      await new Promise(r => setTimeout(r, 100));
      if (mine.dropped) return;
    }
    const data = await api(`/api/races/${id}/result`), runs = await Promise.all(data.runs.map(unpack));
    if (mine.dropped) return;
    run = { setup: physics(asked), a: runs[0], b: runs[1] };
    showRun();
  } catch (err) { if (!mine.dropped) say(err.message, true) }
  finally { if (race === mine) { race = null; const had = document.activeElement === $('cancel'); busy(false); if (had) $('run').focus() } }
};
$('cancel').onclick = () => {
  if (!race) return;
  race.dropped = true; if (race.id) api('/api/races/' + race.id, 'DELETE').catch(() => { });
  race = null; busy(false); say('Cancelled.'); $('run').focus();
};
async function unpack(r) { // each frame is stored as its change from the one before
  const bytes = Uint8Array.from(atob(r.frames), c => c.charCodeAt(0)), n = r.side * r.side;
  const px = new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer());
  for (let i = n; i < px.length; i++) px[i] += px[i - n];
  return { ...r, frames: px };
}

// ---------- results ----------
const label = r => options.strategies.find(o => o.name === r.planner).label, other = { a: 'b', b: 'a' };
const stop = s => run[s].stops.find(x => x.level === level), end = () => Math.max(...SIDES.map(s => stop(s).readings)) - 1;
const index = s => Math.min(Math.floor(time), stop(s).readings - 1);
function forkAt() { // first reading after which the two choose differently, while both are still searching
  const n = Math.min(...SIDES.map(s => stop(s).readings)) - 1;
  for (let i = 0; i < n; i++) if (run.a.steps[i].action !== run.b.steps[i].action) return i;
  return -1;
}
const outcome = x => x.outcome === 'timeout' ? 'Ran out' : !$('truth').checked ? 'Stopped' : x.outcome === 'success' ? 'Found it' : `Wrong by ${m(x.error)}`;
function verdict(s) {
  const x = stop(s), n = `after ${x.readings} readings`;
  if (x.outcome === 'timeout') return `${LETTER[s]} ran out of readings.`;
  if (!$('truth').checked) return `${LETTER[s]} stopped ${n}.`;
  return x.outcome === 'success' ? `${LETTER[s]} found the light ${n}.` : `${LETTER[s]} chose the wrong spot ${n}.`;
}
$('robots').append(...SIDES.map(s => el('article', {},
  el('h3', {}, el('b', { className: 'chip ' + s, textContent: LETTER[s] }), el('span', { id: 'name' + s })),
  el('div', { className: 'map' }, el('canvas', { id: 'map' + s })),
  el('div', { className: 'meters', id: 'meters' + s }), el('div', { className: 'why' }, el('div', { className: 'rose', id: 'rose' + s }), el('div', { id: 'why' + s })))));
for (const s of SIDES) $('map' + s).setAttribute('role', 'img');

function showRun() {
  $('empty').hidden = true; $('show').hidden = false; $('stale').hidden = same();
  for (const s of SIDES) $('name' + s).textContent = label(run[s]);
  pause(); time = 0; showLevel();
  $('results').focus({ preventScroll: true }); $('results').scrollIntoView({ block: 'start', behavior: calm() ? 'auto' : 'smooth' });
}
function showLevel() {
  $('verdict').textContent = SIDES.map(verdict).join(' ');
  const f = forkAt(), last = end();
  $('t').max = last; time = Math.min(time, last);
  if (f < 0) $('fork').textContent = run.a.planner === run.b.planner ? 'Both robots use the same strategy, so they make the same choices.' : 'Both robots made the same choices for as long as both were searching.';
  else {
    const did = s => { const a = run[s].steps[f].action; return a === STAY ? 'waited' : 'went ' + WORDS[a] };
    $('fork').textContent = `${f ? `The first ${f === 1 ? 'choice was' : f + ' choices were'} identical. ` : ''}After reading ${f + 1}, A ${did('a')} and B ${did('b')}.`;
  }
  $('jump').hidden = f < 0;
  const marks = [[f, 'Split', 'var(--ink)']], na = stop('a').readings - 1, nb = stop('b').readings - 1;
  if (Math.abs(na - nb) < last * .06) marks.push([last, na === nb ? 'A, B end' : na < nb ? 'A, B end' : 'B, A end', 'var(--ink)']); else marks.push([na, 'A ends', 'var(--a)'], [nb, 'B ends', 'var(--b)']);
  $('marks').replaceChildren(...marks.filter(x => x[0] >= 0).map(([i, text, c]) => { const e = el('span', { textContent: text }), p = last ? i / last : 0; e.style.left = p * 100 + '%'; e.style.color = c; e.style.transform = `translateX(-${p > .93 ? 100 : p < .05 ? 0 : 50}%)`; return e }));
  const head = el('thead', {}, el('tr', {}, el('th', { textContent: 'Stop when' }), ...SIDES.flatMap(s => [el('th', {}, el('b', { className: 'chip ' + s, textContent: LETTER[s] }), 'Result'), el('th', { textContent: 'Readings' }), el('th', { textContent: 'Travel' })])));
  $('compare').replaceChildren(head, el('tbody', {}, ...options.levels.map((l, i) => el('tr', { className: l === level ? 'now' : '' }, el('th', { scope: 'row', textContent: rule(l) + ' sure' }),
    ...SIDES.flatMap(s => { const x = run[s].stops[i]; return [outcome(x), x.readings, m(x.travel)].map(t => el('td', { textContent: t })) })))));
  shown = null; draw();
}

// What the robot did next and why, from the reason and scores the planner itself returned.
function explain(s) {
  const r = run[s], i = index(s), q = r.steps[i], x = stop(s), seen = $('truth').checked;
  if (i === x.readings - 1) {
    if (x.outcome === 'timeout') return [`Out of readings at ${pct(q.confidence)} sure, so it never declared.`, seen ? `Its best guess was ${m(x.error)} from the light.` : ''];
    return [`It is ${pct(q.confidence)} sure, which passes the ${rule(level)} rule, so it declares its best guess.`, seen ? (x.outcome === 'success' ? `It is ${Math.round(x.error * 100)} cm off, inside the 30 cm limit.` : `It is ${Math.round(x.error * 100)} cm off, outside the 30 cm limit.`) : ''];
  }
  const a = q.action, v = q.scores, away = Math.hypot(q.guess[0] - q.at[0], q.guess[1] - q.at[1]), goal = a === STAY ? 'Waits' : `Goes ${WORDS[a]}`;
  const learn = 'Numbers: expected learning, with the best choice at 100.', left = what => `Numbers: metres left to ${what} after each choice.`;
  if (r.travel_budget - q.travel < .5 - 1e-6) return ['Its travel budget is used up, so it can only keep measuring here.', ''];
  switch (q.reason) {
    case 'approach': return [a === STAY ? 'Waits. It is already as close to its best guess as it can get.' : `${goal}. Its best guess is ${m(away)} away, and this step gets closest to it.`, left('its best guess')];
    case 'random escape': return [`${goal} at random. Staying would be closest to its guess, but a new spot teaches it more.`, left('its best guess')];
    case 'explore': {
      const next = Math.max(...v.map((n, j) => n === null || j === a ? -Infinity : n)), lead = next > 0 ? v[a] / next - 1 : 0;
      return [`${goal}. ${a === STAY ? 'Another reading here' : 'A reading there'} should teach it the most about where the light is, ${lead < .02 ? 'though only just' : `${Math.round(lead * 100)}% more than the next best choice`}.`, learn];
    }
    case 'waited long enough': return [`${goal}. Waiting scores best, but it has waited as long as it is allowed, so it takes the most useful move.`, learn];
    case 'leaving the corner': return [`${goal}. It waited too long in a corner, so it is walking out into the room.`, v ? learn : ''];
    case 'check a possible source': return [`${goal}. It picked a likely spot from its map and is walking there.`, left('that spot')];
    case 'sweep': return [`${goal}, following its path through the room.`, left('the next turn')];
    case 'wander': return [`${goal}. This strategy picks its direction at random.`, ''];
    default: return [`${goal}: ${q.reason}.`, ''];
  }
}
function rose(s) {
  const i = index(s), q = run[s].steps[i], fin = i === stop(s).readings - 1, v = fin ? null : q.scores, top = v && Math.max(...v.filter(n => n !== null)), gain = q.metric === 'expected information gain';
  $('rose' + s).replaceChildren(...[3, 2, 1, 4, 8, 0, 5, 6, 7].map(a => {
    const on = !fin && q.action === a, n = v && v[a], has = v && n !== null;
    const e = el('div', { className: (on ? 'on' : '') + (v && !has ? ' off' : '') }, options.action_names[a] === 'stay' ? 'Wait' : options.action_names[a], ...(has ? [el('br'), gain ? (top > 0 ? Math.round(n / top * 100) : 0) : n.toFixed(1)] : []));
    if (on) e.style.background = `color-mix(in srgb, ${COLOR[s]} 45%, transparent)`;
    return e;
  }));
}
function meters(s) {
  const r = run[s], q = r.steps[index(s)];
  const bar = (f, c, mark) => { const i = el('i'), d = el('div', { className: 'meter' }, i); i.style.width = clamp(f, 0, 1) * 100 + '%'; i.style.background = c; if (mark) { const u = el('u'); u.style.left = mark * 100 + '%'; d.append(u) } return d };
  const rows = [['Sure', bar(q.confidence, COLOR[s], level), pct(q.confidence)], ['Travel', bar(q.travel / r.travel_budget, 'var(--soft)'), `${+q.travel.toFixed(1)} of ${r.travel_budget} m`], ['Readings', bar((index(s) + 1) / r.reading_budget, 'var(--soft)'), `${index(s) + 1} of ${r.reading_budget}`]];
  $('meters' + s).replaceChildren(...rows.map(([name, b, text]) => el('div', {}, el('span', { textContent: name }), b, el('span', { textContent: text }))));
}

// ---------- maps ----------
const ramp = (stops, v) => { const p = v * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(p)); return stops[i].map((c, j) => c + (stops[i + 1][j] - c) * (p - i)) };
const DARK = [7, 8, 11], HEAT = Array.from({ length: 256 }, (_, i) => ramp([DARK, [18, 48, 96], [44, 124, 214], [150, 203, 255], [255, 255, 255]], i / 255));
const LIFT = Array.from({ length: 256 }, (_, i) => i ? Math.round(255 * Math.max(0, 1 + Math.log10((i / 255) ** 2) / 4.9)) : 0); // log scale, down to 1/65,000 of the peak
const off = document.createElement('canvas');
function paint(x, S, s, layer) {
  const r = run[s], n = r.side, at = index(s) * n * n, A = run.a, B = run.b, ia = index('a'), ib = index('b'), top = Math.max(A.peaks[ia], B.peaks[ib]);
  off.width = off.height = n;
  const o = off.getContext('2d'), im = o.createImageData(n, n);
  for (let y = 0; y < n; y++) for (let c = 0; c < n; c++) {
    const j = y * n + c, k = ((n - 1 - y) * n + c) * 4; let p;
    if (layer === 'diff') {
      const d = (A.frames[ia * n * n + j] / 255) ** 2 * A.peaks[ia] / top - (B.frames[ib * n * n + j] / 255) ** 2 * B.peaks[ib] / top, t = Math.sqrt(Math.abs(d)), to = d > 0 ? [255, 170, 30] : [240, 90, 170];
      p = DARK.map((b, q) => b + (to[q] - b) * t);
    } else p = HEAT[layer === 'faint' ? LIFT[r.frames[at + j]] : r.frames[at + j]];
    im.data[k] = p[0]; im.data[k + 1] = p[1]; im.data[k + 2] = p[2]; im.data[k + 3] = 255;
  }
  o.putImageData(im, 0, 0);
  const size = n * r.pixel / r.setup.room * S; x.drawImage(off, 0, S - size, size, size); // the last block may reach past the wall
}
function drawMap(s) {
  const canvas = $('map' + s), [x, S] = surface(canvas), r = run[s], k = S / r.setup.room, layer = $('layer').value, i = index(s), q = r.steps[i], X = p => p[0] * k, Y = p => S - p[1] * k;
  if (!S) return;
  if (layer !== 'none') paint(x, S, s, layer);
  x.lineJoin = x.lineCap = 'round'; x.beginPath(); for (let j = 0; j <= i; j++) x.lineTo(X(r.steps[j].at), Y(r.steps[j].at));
  let at = q.at; const f = time - Math.floor(time);
  if (f && !calm() && i < stop(s).readings - 1) { const b = r.steps[i + 1].at; at = [0, 1].map(j => at[j] + (b[j] - at[j]) * f); x.lineTo(X(at), Y(at)) }
  x.strokeStyle = '#000a'; x.lineWidth = 5; x.stroke(); x.strokeStyle = COLOR[s]; x.lineWidth = 2.5; x.stroke();
  x.fillStyle = '#fff'; x.fillRect(X(r.steps[0].at) - 3, Y(r.steps[0].at) - 3, 6, 6);
  x.beginPath(); x.arc(X(q.guess), Y(q.guess), 11, 0, 7); x.strokeStyle = '#000c'; x.lineWidth = 5; x.stroke(); x.strokeStyle = '#fff'; x.lineWidth = 2.5; x.stroke();
  if ($('truth').checked) { const p = r.setup.light, d = 7; for (const [w, c] of [[6, '#000'], [3, '#ffe9a8']]) { x.lineWidth = w; x.strokeStyle = c; x.beginPath(); x.moveTo(X(p) - d, Y(p) - d); x.lineTo(X(p) + d, Y(p) + d); x.moveTo(X(p) + d, Y(p) - d); x.lineTo(X(p) - d, Y(p) + d); x.stroke() } }
  x.beginPath(); x.arc(X(at), Y(at), 7, 0, 7); x.fillStyle = COLOR[s]; x.fill(); x.strokeStyle = '#fff'; x.lineWidth = 2; x.stroke();
  canvas.setAttribute('aria-label', `Robot ${LETTER[s]} at ${q.at.map(v => v.toFixed(1)).join(', ')} metres. Best guess ${q.guess.map(v => v.toFixed(1)).join(', ')}, ${pct(q.confidence)} sure.`);
}

// ---------- charts ----------
const L = 46, R = 8;
function chart(id, get, lo, hi, format, mark) {
  const [x, W, H] = surface($(id)), last = Math.max(1, end()), T = 10, B = 24, X = i => L + i / last * (W - L - R), Y = v => T + (hi - v) / (hi - lo) * (H - T - B), ink = getComputedStyle(document.body).color, soft = getComputedStyle($('key')).color;
  if (!W) return;
  const rail = (y, dash) => { x.strokeStyle = soft; x.lineWidth = 1; x.setLineDash(dash); x.beginPath(); x.moveTo(L, y); x.lineTo(W - R, y); x.stroke(); x.setLineDash([]) };
  x.font = '13px "Segoe UI", system-ui, sans-serif'; x.fillStyle = soft; x.textBaseline = 'middle'; x.textAlign = 'right';
  for (const v of [lo, (lo + hi) / 2, hi]) { x.globalAlpha = .3; rail(Y(v), []); x.globalAlpha = 1; x.fillText(format(v), L - 6, Y(v)) }
  x.textBaseline = 'alphabetic'; x.textAlign = 'left'; x.fillText('Reading 1', L, H - 5); x.textAlign = 'right'; x.fillText(String(end() + 1), W - R, H - 5);
  if (mark) rail(Y(mark), [4, 4]);
  for (const s of SIDES) {
    const n = stop(s).readings, steps = run[s].steps; x.strokeStyle = x.fillStyle = COLOR[s]; x.lineWidth = 2; x.lineJoin = 'round';
    x.beginPath(); for (let i = 0; i < n; i++) x.lineTo(X(i), Y(get(steps[i]))); x.stroke(); x.beginPath(); x.arc(X(index(s)), Y(get(steps[index(s)])), 4.5, 0, 7); x.fill();
  }
  const now = X(Math.floor(time)); x.strokeStyle = ink; x.lineWidth = 1; x.beginPath(); x.moveTo(now, T); x.lineTo(now, H - B); x.stroke();
}
function drawCharts() {
  const all = SIDES.flatMap(s => run[s].steps.slice(0, stop(s).readings).map(q => q.reading)), lo = Math.floor(Math.min(...all) / 10) * 10, hi = Math.max(lo + 10, Math.ceil(Math.max(...all) / 10) * 10);
  chart('readings', q => q.reading, lo, hi, v => v.toFixed(0)); chart('sure', q => q.confidence, 0, 1, v => Math.round(v * 100) + '%', level);
  const i = Math.floor(time) + 1, both = f => SIDES.map(s => `${LETTER[s]} ${f(run[s].steps[index(s)])}`).join(', ');
  $('readings').setAttribute('aria-label', `Sensor readings. At reading ${i}: ${both(q => q.reading.toFixed(1))}.`); $('sure').setAttribute('aria-label', `Confidence. At reading ${i}: ${both(q => pct(q.confidence))}.`);
}
for (const id of ['readings', 'sure']) {
  const seek = e => { const b = $(id).getBoundingClientRect(); pause(); go(Math.round(clamp((e.clientX - b.left - L) / (b.width - L - R), 0, 1) * end())) };
  $(id).onpointerdown = seek; $(id).onpointermove = e => { if (e.buttons & 1) seek(e) };
}

// ---------- playback: only ever reads the finished run ----------
const calm = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
let shown = null, before = 0;
function draw() {
  if (!run) return;
  for (const s of SIDES) drawMap(s);
  const i = Math.floor(time);
  if (shown === i) return; // between readings only the dots on the maps move
  shown = i;
  for (const s of SIDES) { meters(s); rose(s); const [why, how] = explain(s); $('why' + s).replaceChildren(el('p', { textContent: why }), el('p', { className: 'note', textContent: how })) }
  $('t').value = i; $('count').replaceChildren(el('span', { textContent: 'Reading ' }), `${i + 1} of ${end() + 1}`); $('t').setAttribute('aria-valuetext', $('count').textContent);
  drawCharts();
  const keys = { belief: "Brighter means more likely, compared with that map's own brightest spot.", faint: 'Brighter means more likely. Faint areas are lifted, so places the robot has nearly ruled out stay visible.', diff: 'Orange: A thinks the light is more likely there. Pink: B does. Both maps show the same comparison.', none: '' };
  $('key').textContent = `${keys[$('layer').value]} White ring: best guess. White square: start.${$('truth').checked ? ' Cross: the real light.' : ''}`.trim();
}
const go = i => { time = clamp(i, 0, end()); draw() }, step = d => { pause(); go(Math.floor(time) + d) };
function frame(now) {
  if (!playing) return;
  time = Math.min(end(), time + Math.min(.25, (now - before) / 1000) * $('speed').value); before = now;
  if (time >= end()) pause();
  draw(); if (playing) requestAnimationFrame(frame);
}
function pause() { playing = false; time = Math.floor(time); $('play').textContent = 'Play' }
function play() { if (!run || !end()) return; if (Math.floor(time) >= end()) time = 0; playing = true; $('play').textContent = 'Pause'; before = performance.now(); requestAnimationFrame(frame) }
$('play').onclick = () => { if (playing) { pause(); draw() } else play() };
$('back').onclick = () => step(-1); $('next').onclick = () => step(1); $('first').onclick = () => step(-Infinity); $('last').onclick = () => step(Infinity);
$('t').oninput = e => { pause(); go(+e.target.value) };
$('jump').onclick = () => { pause(); go(forkAt()); $('robots').scrollIntoView({ block: 'start', behavior: calm() ? 'auto' : 'smooth' }) };
$('layer').onchange = () => { shown = null; draw() };
$('truth').onchange = () => { showSetup(); if (run) showLevel() };
document.addEventListener('keydown', e => {
  if (!run || e.ctrlKey || e.metaKey || e.altKey || e.target.closest('input,select,button,a')) return; // controls keep their own keys
  const act = { ' ': () => $('play').click(), ArrowRight: () => step(1), ArrowLeft: () => step(-1), Home: () => step(-Infinity), End: () => step(Infinity) }[e.key];
  if (act) { e.preventDefault(); act() }
});

// ---------- start ----------
try {
  options = await api('/api/options');
  for (const s of SIDES) for (const name of new Set(options.strategies.map(o => o.group))) $(s).append(el('optgroup', { label: name }, ...options.strategies.filter(o => o.group === name).map(o => el('option', { value: o.name, textContent: o.label }))));
  for (const [id, key] of [['sigma', 'sigma'], ['size', 'room'], ['strength', 'strength'], ['seed', 'seed']]) [$(id).min, $(id).max] = options.limits[key];
  $('levels').append(...options.levels.map(l => { const i = el('input', { type: 'radio', name: 'level', value: l, checked: l === level }); i.onchange = () => { level = l; pause(); showLevel() }; return el('label', {}, i, el('span', { textContent: rule(l) })) }));
  try { // pick up where the user left off, if what was saved still makes sense
    const old = JSON.parse(localStorage.getItem('signal-seeker')), lim = options.limits, inside = (v, [lo, hi]) => Number.isFinite(v) && v >= lo && v <= hi;
    if (old && Number.isInteger(old.room) && Number.isInteger(old.seed) && ['room', 'sigma', 'strength', 'seed'].every(k => inside(old[k], lim[k])) && ['light', 'start'].every(k => old[k]?.length === 2 && old[k].every(v => inside(v, [0, old.room]))) && SIDES.every(s => options.strategies.some(o => o.name === old[s]))) setup = old;
  } catch { }
  $('seed').value = setup.seed; showSetup();
} catch (err) { say(err.message, true); $('run').disabled = true }
new ResizeObserver(() => { if (!options) return; drawPlan(); if (run) { shown = null; draw() } }).observe(document.body);
matchMedia('(prefers-color-scheme: dark)').onchange = () => { shown = null; draw() };
