'use strict';
// 927 Lights on a Stream Deck. Every key and every dial is a piece of one living picture: the show that runs on the laptop right now.
// It talks to two programs on this PC: the Stream Deck app, and the 927 Lights engine on port 8835 (see docs/api.md). No packages, no network.
const { performance } = require('perf_hooks'), http = require('http'), fs = require('fs'), path = require('path'), { spawn } = require('child_process');
const Socket = require('./socket'), { url, Field, Lid, box, footlight } = require('./picture');

const arg = n => { const i = process.argv.indexOf(n); return i < 0 ? '' : process.argv[i + 1] };
const APP = +arg('-port'), ME = arg('-pluginUUID'), HELLO = arg('-registerEvent'), INFO = JSON.parse(arg('-info') || '{}'), PORT = +(process.env.LIGHTS_PORT || 8835);
const ID = 'com.coldbricks.lights927.', FPS = +(process.env.LIGHTS_FPS || 60), LAMPS = 117, LIDS = 810, KEY = 120, SOFT = 60, GAP = .28, PROFILE = '927 Lights + XL', PAGE = { picture: 0, controls: 1 };
const GREEN = [72, 222, 148], CYAN = [86, 204, 230], AMBER = [246, 182, 52], GRAY = [90, 104, 116];                      // what they mean is in the style guide of the panel: fine, on its way, look here, off
const devices = new Map((INFO.devices || []).map(d => [d.id, d])), slots = new Map();
// An empty file called log.txt next to this one, and it writes down how fast it is and what goes wrong
const LOG = process.env.LIGHTS_LOG || path.join(__dirname, 'log.txt'), log = t => { if (process.env.LIGHTS_LOG || fs.existsSync(LOG)) try { fs.appendFileSync(LOG, `${new Date().toISOString()} ${t}\n`) } catch {} };
process.on('uncaughtException', e => log('ERROR ' + e.stack));

// ---- the engine --------------------------------------------------------------------------------------------------------------
let engine = null, status = null, plan = null, power = 1, target = new Float32Array(3 * LAMPS + LIDS), light = new Float32Array(3 * LAMPS + LIDS), fresh = false;
const state = () => status?.state || {}, room = id => id === 'desk' ? status?.desk : status?.room?.find(k => k.id === id);
const get = (p, done) => http.get({ host: '127.0.0.1', port: PORT, path: p, timeout: 3000 }, r => { let t = ''; r.on('data', d => t += d); r.on('end', () => { try { done(JSON.parse(t)) } catch {} }) }).on('error', () => {});
function post(p, what, failed) {
  const b = JSON.stringify(what), q = http.request({ host: '127.0.0.1', port: PORT, path: p, method: 'POST', timeout: 3000, headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(b) } }, r => { r.resume(); if (r.statusCode !== 200) failed?.() });
  q.on('error', () => failed?.()); q.end(b);
}
function link() {
  engine = new Socket(PORT, '/ws?every=1', {
    open: () => get('/layout', l => { plan = l; for (const s of slots.values()) shape(s); titles() }),
    text: t => { status = JSON.parse(t); titles() },
    data: b => { for (let i = 0; i < light.length; i++) target[i] = b[i]; power = b[b.length - 1] / 255; fresh = true; draw() },              // the last byte: what the master lets through, bedtime and blackout included
    close: () => { engine = null; status = null; target.fill(0); fresh = true; titles(); setTimeout(link, 1500) } });
}
const change = (what, s) => { if (status) Object.assign(status.state, what); titles(); post('/set', what, () => say(s, 'showAlert')) };

// ---- the Stream Deck app --------------------------------------------------------------------------------------------------------
const app = new Socket(APP, '/', { open: () => { app.send({ event: HELLO, uuid: ME }); link(); setInterval(draw, 40) }, text: t => heard(JSON.parse(t)), close: () => process.exit(0) });
const say = (s, event, payload) => s && app.send({ event, context: s.ctx, ...(payload ? { payload } : {}) });

function heard(m) {
  const p = m.payload || {}, s = slots.get(m.context);
  if (m.event === 'didReceiveGlobalSettings') return answered();
  if (m.event === 'deviceDidConnect') return void devices.set(m.device, m.deviceInfo);
  if (m.event === 'willAppear') {
    const n = { ctx: m.context, kind: m.action.slice(ID.length), device: m.device, col: p.coordinates?.column ?? 0, row: p.coordinates?.row ?? 0, set: p.settings || {}, dial: p.controller === 'Encoder', at: 0, said: {} };
    if (n.set.hint) { n.until = Date.now() + 4000; setTimeout(titles, 4050) }
    slots.set(n.ctx, n); layout(n.device); return titles();
  }
  if (m.event === 'willDisappear') { clearTimeout(s?.held); slots.delete(m.context); return s && layout(s.device) }
  if (!s) return;
  if (m.event === 'didReceiveSettings') { s.set = p.settings || {}; s.said = {}; layout(s.device); return titles() }
  if (m.event === 'propertyInspectorDidAppear' || m.event === 'sendToPlugin') return app.send({ event: 'sendToPropertyInspector', action: m.action, context: s.ctx, payload: { shows: (plan?.scenes || []).map(x => ({ id: x.id, name: x.name, group: x.group })), presets: (status?.presets || []).map(x => ({ id: x.id, name: x.name, own: x.own })), kind: s.kind } });
  if (m.event === 'keyDown') return press(s);
  if (m.event === 'keyUp') return clearTimeout(s.held);
  if (m.event === 'dialRotate') { speak(s); return turn(s, p.ticks) }
  if (m.event === 'dialDown') { speak(s); return push(s) }
  if (m.event === 'touchTap') return touch(s);
}

// ---- what the keys and dials do ----------------------------------------------------------------------------------------------------
const DIALS = { show: 'SHOW', master: 'MASTER', contrast: 'CONTRAST', bright: 'KEYS', board: 'KEYCHRON', lid: 'LID', speed: 'SPEED', hue: 'HUE', sat: 'COLOR', room: 'AROUND YOU', ceiling: 'CEILING', face: 'YOUR FACE' }, STEP = { speed: .05, hue: 5, master: .04 }, ZONES = ['bright', 'board', 'lid', 'room', 'ceiling', 'face'];
const SWITCHES = { on: 'LIGHTS', tour: 'TOUR', level: 'LEVEL', rings: 'KEY RINGS', keychron: 'KEYCHRON', govee: 'GOVEE', sky: 'SKY', litra: 'LITRA', dmx: 'DMX OUT', desk: 'DMX IN', dark: 'BLACKOUT' };
const scene = id => plan?.scenes.find(x => x.id === id), stars = () => state().stars || [];
const showOf = s => s.set.star ? stars()[s.set.star - 1] : s.set.show;

/** To the picture, to the controls, or back to whatever page of yours it was. */
const go = (s, where) => app.send({ event: 'switchToProfile', context: ME, device: s.device, payload: where === 'back' ? {} : { profile: PROFILE, page: PAGE[where] } });
function press(s) {
  if (s.kind === 'deck') return go(s, s.set.go || 'picture');
  if (s.set.hold) s.held = setTimeout(() => go(s, s.set.hold), 650);                                                         // on the page that is all picture, every key is the way out
  if (!status) return s.set.hold || (s.kind === 'switch' && (s.set.what || 'on') === 'on') ? start(s) : say(s, 'showAlert');
  if (s.kind === 'show') { const id = showOf(s); return id ? change({ scene: id }, s) : say(s, 'showAlert') }
  if (s.kind === 'picture') return tap(s);
  if (s.kind === 'preset') return bed(s) ? post('/bedtime', { minutes: status.bedtime ? 0 : bed(s) }, () => say(s, 'showAlert')) : preset(s);
  const what = s.set.what || 'on';
  if (what === 'on') return post('/stop', {}, () => say(s, 'showAlert'));
  if (what === 'next') return step(1, s);
  change({ [what]: !state()[what] }, s);
}
/** A preset fades in. A key for bedtime counts minutes instead: "bed 20", and a second press is "not yet". */
const bed = s => +(/^bed (\d+)$/.exec(s.set.preset || '')?.[1] || 0), chosen = s => status?.presets?.find(x => x.id === (s.set.preset || 'normal'));
const preset = s => { s.asked = Date.now(); titles(); post('/preset', { play: s.set.preset || 'normal' }, () => say(s, 'showAlert')) };
/** The engine is off. Its own shortcut in the Start menu turns it on, the same one Ctrl+Alt+A uses. */
function start(s) {
  const at = path.join(process.env.APPDATA || '', 'Microsoft/Windows/Start Menu/Programs'), link = ['927 Lights.lnk'].map(n => path.join(at, n)).find(p => fs.existsSync(p));
  if (!link) return say(s, 'showAlert'); s.starting = Date.now(); titles();
  spawn('explorer.exe', [link], { detached: true, stdio: 'ignore', windowsHide: true }).on('error', () => say(s, 'showAlert')).unref();
}
/** A tap on the picture sends a ring out from there, on the laptop too. */
const tap = s => { const [x, y] = middle(s); post('/tap', { x, y }) };
const pool = () => (plan?.scenes || []).filter(x => stars().length ? stars().includes(x.id) : !x.private);
let picked = null, settle = 0;
function step(by, s) { const all = pool(); if (!all.length) return; const now = all.findIndex(x => x.id === (picked || state().scene)); change({ scene: all[(now + by + all.length) % all.length].id }, s) }
function turn(s, ticks) {
  const k = s.set.what || 'show'; if (!status || !plan) return say(s, 'showAlert');
  if (k === 'show') {
    const all = pool(), now = all.findIndex(x => x.id === (picked || state().scene)); if (!all.length) return;
    picked = all[((now + ticks) % all.length + all.length) % all.length].id; titles(); clearTimeout(settle);
    return void (settle = setTimeout(() => { const id = picked; picked = null; change({ scene: id }, s) }, 450));                                        // it plays when you stop turning
  }
  const [low, high] = plan.limits?.[k] || [0, 1], by = STEP[k] || .05; let v = ZONES.includes(k) ? Math.max(Math.sqrt(state()[k]) + ticks * .025, 0) ** 2 : state()[k] + ticks * by;         // a step looks the same size in the dark as in the light
  if (k === 'hue') v = (v % 360 + 360) % 360;
  change({ [k]: Math.round(Math.min(Math.max(v, low), high) * 1000) / 1000 }, s);
}
function push(s) {
  const k = s.set.what || 'show'; if (!status || !plan) return start(s);
  if (k === 'master') return change({ dark: !state().dark }, s);                                                                         // the way a lighting desk does it: the fader stays where it is
  if (k !== 'show') return change({ [k]: plan.defaults?.[k] ?? 1 }, s);
  const all = pool().filter(x => x.id !== state().scene); if (all.length) change({ scene: all[Math.random() * all.length | 0].id }, s);                                    // surprise me
}
const touch = s => (s.set.what || 'show') === 'show' && !s.set.quiet ? step(1, s) : tap(s);
/** A quiet dial says what it does only while you use it. Then its piece of the strip is picture again. */
const quiet = s => s.set.quiet && status && !(Date.now() < s.loud) && !(s.set.what === 'master' && state().dark);
function speak(s) { if (!s.set.quiet) return; if (quiet(s)) s.old = null; s.loud = Date.now() + 2500; clearTimeout(s.calm); s.calm = setTimeout(() => { s.old = null; titles() }, 2550) }

// ---- words ------------------------------------------------------------------------------------------------------------------------------
/** A name on a key: at most three lines. */
function wrap(name, most = 9) { const out = ['']; for (const w of name.split(' ')) { const last = out[out.length - 1]; if (last && (last + ' ' + w).length > most) out.push(w); else out[out.length - 1] = last ? last + ' ' + w : w } return out.slice(0, 3).join('\n') }
/** The longest name still has to fit on its piece of the strip, 180 points wide. */
const fit = t => Math.max(13, Math.min(24, Math.floor(180 / (.67 * t.length || 1))));
const value = (k, v) => k === 'speed' ? v.toFixed(2) + 'x' : k === 'hue' ? Math.round(v) + '\u00b0' : k === 'contrast' ? v.toFixed(2) : (v < .0995 && ZONES.includes(k) ? (v * 100).toFixed(1) : Math.round(v * 100)) + '%';
function words(s) {
  if (s.dial) {
    if (quiet(s)) return { name: '', value: '', bar: -1 };
    const k = s.set.what || 'show', now = state()[k === 'show' ? 'scene' : k];
    if (!status) return { name: DIALS[k], value: s.starting && Date.now() - s.starting < 9000 ? 'STARTING' : 'LIGHTS ARE OFF', bar: 0 };
    if (k === 'show') return { name: picked ? 'NEXT SHOW' : 'SHOW', value: scene(picked || now)?.name || '', bar: Math.round(100 * (pool().findIndex(x => x.id === (picked || now)) + 1) / Math.max(pool().length, 1)) };
    if (k === 'master' && state().dark) return { name: DIALS[k], value: 'BLACKOUT', bar: 0 };
    if (ZONES.includes(k)) return { name: DIALS[k], value: value(k, now), bar: Math.round(100 * Math.sqrt(now)) };
    const [low, high] = plan?.limits?.[k] || [0, 1]; return { name: DIALS[k], value: value(k, now), bar: Math.round(100 * (now - low) / (high - low)) };
  }
  const coming = s.starting && Date.now() - s.starting < 9000;
  if (s.kind === 'picture') return !s.set.hint ? '' : !status ? coming ? 'LIGHTS\nSTARTING' : 'PRESS\nTO START' : Date.now() < s.until ? 'HOLD\nTO GO\nBACK' : '';
  if (s.kind === 'deck') return { back: 'BACK', picture: 'WHOLE\nDECK', controls: 'CONTROLS' }[s.set.go] || '927\nLIGHTS';
  if (s.kind === 'show') { const x = scene(showOf(s)); return x ? wrap(x.name) : s.set.star ? `STAR ${s.set.star}` : 'PICK A\nSHOW' }
  if (s.kind === 'preset') {
    const left = status?.bedtime || 0; if (bed(s)) return left ? `DARK IN\n${left > 90 ? Math.round(left / 60) + ' MIN' : left + ' S'}` : `BEDTIME\n${bed(s)} MIN`;
    return s.set.preset === 'undo' ? 'UNDO' : wrap(chosen(s)?.name || (s.set.preset || 'normal').toUpperCase());
  }
  const what = s.set.what || 'on';
  if (what === 'next') return 'NEXT\nSHOW';
  if (!status) return what === 'on' ? (coming ? 'LIGHTS\nSTARTING' : 'LIGHTS\nOFF') : SWITCHES[what];
  const r = room(what); return `${SWITCHES[what]}\n${r ? { 'NOT THERE': 'NOT\nTHERE', 'HANDING BACK': 'HANDING\nBACK', 'GOING DARK': 'GOING\nDARK' }[r.word] || r.word : state()[what] ? 'ON' : 'OFF'}`;
}
/** The color of the line at the bottom of a switch or a preset. */
function mark(s) {
  if (s.kind === 'preset') return !status ? GRAY : bed(s) ? status.bedtime ? CYAN : GRAY : chosen(s)?.now ? status.fading ? CYAN : GREEN : Date.now() - (s.asked || 0) < 900 ? CYAN : GRAY;
  const what = s.set.what || 'on', r = room(what); if (what === 'next') return CYAN; if (!status) return s.starting && Date.now() - s.starting < 9000 ? CYAN : GRAY;
  return r ? { LIVE: GREEN, LOOKING: CYAN, LISTENING: CYAN, SENDING: CYAN, 'HANDING BACK': CYAN, 'GOING DARK': CYAN, OFF: GRAY }[r.word] || AMBER : state()[what] ? what === 'dark' ? AMBER : GREEN : GRAY;
}
function titles() {
  for (const s of slots.values()) {
    const w = words(s);
    if (s.dial) { const f = {}; for (const k of ['name', 'value', 'bar']) if (s.said[k] !== w[k]) { s.said[k] = w[k]; f[k] = k === 'bar' && s.set.quiet ? { enabled: w.bar >= 0, value: Math.max(w.bar, 0) } : k === 'value' ? { value: w.value, font: { size: fit(w.value), weight: 700 } } : w[k] } if (Object.keys(f).length) say(s, 'setFeedback', f); continue }
    if (s.said.title !== w) { s.said.title = w; say(s, 'setTitle', { title: w, target: 0 }) }
    const look = s.kind === 'show' ? `${showOf(s) === state().scene}${scene(showOf(s))?.accent}` : s.kind === 'switch' || s.kind === 'preset' ? mark(s).join() : ''; if (s.look !== look) { s.look = look; s.old = null }
  }
}

// ---- which part of the picture is whose -----------------------------------------------------------------------------------------------------
/** The lid takes the rows that show it. The colors of the keyboard fill the rest of the deck, and go on behind the gaps and down to the touch strip. */
function layout(device) {
  const here = [...slots.values()].filter(s => s.device === device), lid = here.filter(s => s.kind === 'picture' && s.set.part === 'lid'), low = f => Math.min(...lid.map(f)), high = f => Math.max(...lid.map(f)), size = devices.get(device)?.size || { columns: 5, rows: 3 };
  const top = lid.length && low(s => s.row) === 0 && here.every(s => s.dial || lid.includes(s) || s.row > high(l => l.row)) ? high(s => s.row) + 1 : 0, dials = here.filter(s => s.dial);
  const wide = size.columns * (1 + GAP) - GAP, tall = (size.rows - top) * (1 + GAP) + (dials.length ? .85 : -GAP), ways = Math.max(size.columns > 4 ? 6 : 4, ...dials.map(s => s.col + 1));                  // a + has four dials, a + XL six. One that is not ours still has its place on the strip
  for (const s of here) {
    if (lid.includes(s)) s.part = ['lid', s.col - low(l => l.col), s.row - low(l => l.row), high(l => l.col) - low(l => l.col) + 1, high(l => l.row) - low(l => l.row) + 1].join();
    else if (s.dial) s.part = ['field', s.col / ways, (size.rows - top) * (1 + GAP) / tall, (s.col + 1) / ways, 1].join();
    else s.part = ['field', s.col * (1 + GAP) / wide, Math.max(s.row - top, 0) * (1 + GAP) / tall, (s.col * (1 + GAP) + 1) / wide, (Math.max(s.row - top, 0) * (1 + GAP) + 1) / tall].join();
    shape(s);
  }
}
const LEFT = 26, WIDE = 350, UP = 66, TALL = 116;                                                                                     // where the keys are on the laptop, in mm
function shape(s) {
  if (!plan || !s.part || (s.is === s.part && s.src)) return; const [what, a, b, c, d] = s.part.split(','), n = [a, b, c, d].map(Number), w = s.dial ? 200 : what === 'lid' ? KEY : SOFT, h = s.dial ? 100 : w, at = (k, n, p, q) => Array.from({ length: k }, (_, i) => p + (q - p) * (i + .5) / k);
  s.is = s.part; s.px = new Uint8ClampedArray((what === 'lid' ? 1 : 3) * w * h); s.old = null;                    // soft colors need no more points than this: the app makes them bigger
  s.w = w; s.h = h;
  if (what === 'lid') { const pitch = Math.min(n[2] * KEY / 68, n[3] * KEY / 15); s.src = new Lid(plan.lid, (n[0] * KEY - (n[2] * KEY - 68 * pitch) / 2) / pitch, (n[1] * KEY - (n[3] * KEY - 15 * pitch) / 2) / pitch, pitch, w, h) }
  else s.src = new Field([...plan.keys, ...plan.bar], at(s.dial ? 20 : 12, 0, LEFT + WIDE * n[0], LEFT + WIDE * n[2]), at(s.dial ? 6 : 12, 0, UP + TALL * n[1], UP + TALL * n[3]), w, h);
}
const middle = s => { const n = (s.part || '').split(',').map(Number); return s.part?.startsWith('lid') ? [(n[1] + .5) / n[3], (n[2] + .5) / n[4]] : [(n[1] + n[3]) / 2, (n[2] + n[4]) / 2] };

// ---- frames ----------------------------------------------------------------------------------------------------------------------------------
// The app sets the pace: it draws about a thousand keys a second, whatever is on them (measured on a + XL). So a picture is only the keys where something moves, the ones that move most first.
// After every picture we ask the app a question. What it has not answered is still on its way. A few pictures may be, or 60 a second would be out of reach, but never many: a press of a key waits behind them.
const SEEN = 1.5;                                                                                             // a change smaller than this is not one an eye can see, in steps of 255
let flying = [], last = 0, due = 0, most = 24, glow = 1, stats = { t: performance.now(), pictures: 0, sent: 0, wait: 0, took: 0, cpu: process.cpuUsage() };
function answered() {
  const at = flying.shift(); if (!at) return; const took = performance.now() - at; stats.wait = Math.max(stats.wait, took); stats.took += took;
  most = took > 26 ? Math.max(10, most * .92) : Math.min(60, most + .3); draw();
}
function draw() {
  const now = performance.now(), every = 1000 / FPS; if (flying.length && now - flying[0] > 400) flying = [];
  if (!slots.size || !plan || now < due - 1 || flying.length > 2) return;
  due = Math.max(due + every, now);                                                                          // the engine sends one every 10 ms: 20, 20, 10 and again makes 60 a second, "at least 16.7" would make 50
  const k = 1 - Math.exp(-(now - last) / 14), fader = !status ? 1 : power < .15 ? 4 * power : .6 + .47 * (power - .15); last = now; let moving = false;
  if (Math.abs(fader - glow) > .002) { glow += (fader - glow) * k / 3; if (Math.abs(fader - glow) <= .002) glow = fader; for (const s of slots.values()) s.old = null; fresh = true }                 // the deck is a light as well: it follows the master, all the way into the dark. But gently: at 14 % a lamp still shines, and a small screen is just black
  if (fresh) for (let i = 0; i < light.length; i++) { const d = target[i] - light[i]; if (d > .5 || d < -.5) { light[i] += d * k; moving = true } else light[i] = target[i] }
  fresh = moving || (fresh && !!engine);
  const todo = [], gain = s => glow * (s.kind === 'picture' || quiet(s) ? 1 : s.dial ? .6 : .8);
  for (const s of slots.values()) if (s.src) {
    const v = s.src.read(light); let far = s.old ? 0 : 999; if (s.old) for (let i = 0; i < v.length; i++) { const d = Math.abs(v[i] - s.old[i]); if (d > far) far = d }
    if (!s.old || far * gain(s) > SEEN) todo.push([far + (now - s.at) * .4, s, v]);
  }
  if (!todo.length) return;
  todo.sort((a, b) => b[0] - a[0]);
  for (const [, s, v] of todo.slice(0, most)) {
    (s.old ||= new Float32Array(v.length)).set(v); s.at = now; s.src.draw(s.px, gain(s));
    if (s.kind === 'show') { const x = scene(showOf(s)), on = x && x.id === state().scene; if (x) footlight(s.px, s.w, s.h, x.accent); if (on) for (const b of [[0, 0, s.w, 3], [0, s.h - 3, s.w, s.h], [0, 0, 3, s.h], [s.w - 3, 0, s.w, s.h]]) box(s.px, s.w, ...b, GREEN) }
    if (s.kind === 'switch' || s.kind === 'preset') { box(s.px, s.w, 5, s.h - 9, s.w - 5, s.h - 2, [0, 0, 0], .6); box(s.px, s.w, 7, s.h - 7, s.w - 7, s.h - 4, mark(s)) }
    const image = url(s.px, s.w, s.h); if (s.dial) say(s, 'setFeedback', { picture: image }); else say(s, 'setImage', { image, target: 0 });
  }
  stats.pictures++; stats.sent += Math.min(todo.length, Math.floor(most)); flying.push(now); app.send({ event: 'getGlobalSettings', context: ME });
  if (now - stats.t > 5000) { const s = (now - stats.t) / 1000, c = process.cpuUsage(stats.cpu); log(`${(stats.pictures / s).toFixed(1)} pictures/s, ${(stats.sent / s).toFixed(0)} keys/s, an answer takes ${(stats.took / stats.pictures).toFixed(0)} ms, the slowest ${stats.wait.toFixed(0)}, up to ${most.toFixed(0)} keys a picture, ${((c.user + c.system) / 1e4 / s).toFixed(0)}% of a core, ${slots.size} places`); stats = { t: now, pictures: 0, sent: 0, wait: 0, took: 0, cpu: process.cpuUsage() } }
}
