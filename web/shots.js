// What is photographed for docs/, and when. Runs inside the page; shots.py starts it and collects the pictures.
// Pictures that move start by themselves in a README, so only calm shows are in them.
const T = window.TEST, hand = T.hand, press = id => document.getElementById(id).click();
const send = (name, body) => fetch('/' + name, { method: 'POST', body }), say = t => send('say', t);
// the second in which a show looks its best: most light, most colors, something on the lid (measured)
const BEST = { baldmountain: 73.5, towerlights: 2.6, graveyardcab: 77.3, amradio: 62.7, fmradio: 23.6, modulation: 56.9, harmony: 46.8, qrst: 58.7, brainwaves: 70.1, emg: 62.7, stubbedtoe: 29.1, eightdifficult: 49.4, champagneroom: 14.4, rollerparty: 62.3, backlightsback: 40.8, dabaui: 59.6, glowglow: 15.2, bowlingalley: 7.5, ticket847: 55.2, y2k: 45, blackout77: 8.6, hostoutage: 18.3, uvb76: 60.5, redsprite: 20.76, greenflash: 7.8, snowday: 66.3, mathtest: 56.7, copyroom: 46.3, firealarm: 61.9, phantomjam: 40.3, motelpool: 52.8, dialup: 13.4, popcorn: 27.3, laundromat: 8, redeye: 79.6, loadin: 59, houselights: 66.5, channels: 74.5, focus: 68.5, poweralley: 32.7, soundcheck: 57.3, halfhour: 74.7, ghostlight: 57.6, desk: 3.9, beams: 19.8, lasers: 36.2, blinders: 13.2, parcans: 18.9, atomic: 31.5, wristbands: 38.9, pyramid: 27.8, phones: 29.6, drop: 56.6, wheel: 64.4, embers: 43.4, ruby: 47.3, cherenkov: 48.8, moon: 51.6, tubes: 42.3, lava: 33, dusk: 2.5, velvet: 45.2, tide: 65.9, fireflies: 5.6, a320: 3, b737: 11.1, b747: 11.3, twa: 65.3, g450: 37, skyhawk: 2.6, soup: 7.5, push: 29.1, cruise: 31.9, eve: 7.8, koi: 8.9, totality: 52.3, chrome: 65.6, prism: 46.7, slit: 12.7, neon: 2.7, soap: 53, above: 44.7, event: 36.4, lake: 2.9, orbit: 47.8, diamond: 35.2, powder: 4.1, jupiter: 22.4, nebula: 17.4, ash: 10.4, tailstrike: 8.4, milehigh: 21.6, livery: 4.7, combo: 10.7, stage: 10, slots: 28.9, midnight: 36.3, squeeze: 25.6, alive: 12.1, plasma: 18.7, quantum: 16.9, liquid: 4.9, burner: 10.4, horizon: 7.6, wall: 11.6, trick: 2.5, liftoff: 23.1, wopr: 35.4, gate: 21.3, dragon: 18.9, volcano: 18.8, bullet: 14.4, hologram: 11.4, santa: 39.3, outrun: 7.2, shatter: 26.4, earth: 17.6, sky: 12.7, block: 22.3, aurora: 18.1, doom: 8.9, chomp: 15.9, rush: 29, approach: 17.4, radar: 7.6, inferno: 23.1, warp: 9.4, storm: 2.7, boom: 5.9, shock: 9.4, bricks: 18.3, finally1: 9.9, grid: 11.2, hole: 26.4, deepsea: 11.2, traffic: 19.4, tape: 18.3, redline: 15.8, kitt: 15.7, snake: 29.6, pong: 11.4 };
// shows that need you, need music, or wait for a flash
const TYPE = new Set(['shock', 'combo', 'liquid', 'emg', 'milehigh']), MUSIC = new Set(['boom', 'outrun', 'shatter', 'stage', 'kitt', 'modulation']), FLASH = { storm: .10, above: .13, soup: .16, atomic: .16, volcano: .16 };
// a tour of the room: show, second it starts at, and how long it stays
const HERO = [['aurora', 14, 2.6], ['koi', 6, 2.2], ['towerlights', 104, 2.6], ['eve', 20, 2.2], ['embers', 30, 2.0], ['lake', 14, 2.6], ['orbit', 20, 2.4], ['velvet', 12, 2.0]];
const SMALL = { baldmountain: 30, qrst: 16, cruise: 1.2, popcorn: 15, halfhour: 8, ghostlight: 20, cherenkov: 30, tide: 24 };
const films = {}; let c, x;
const start = (w, h) => { hand.start(w, h); c = new OffscreenCanvas(w, h); x = c.getContext('2d', { willReadFrequently: true }); };
const pixels = () => x.getImageData(0, 0, c.width, c.height).data;
function take() {                                             // the picture, with the same soft line between the two views that the page has
  hand.draw(x); const m = c.width / 2, w = c.width / 40, g = x.createLinearGradient(m - w, 0, m + w, 0);
  g.addColorStop(0, '#0000'); g.addColorStop(.46, '#000'); g.addColorStop(.54, '#000'); g.addColorStop(1, '#0000'); x.fillStyle = g; x.fillRect(m - w, 0, 2 * w, c.height);
}

function more(id, t, dt) {                                   // fingers on the keys, and a kick drum nobody hears
  const m = {}; if (TYPE.has(id) && t % .3 < dt) m.hits = [22 + Math.floor(Math.random() * 68)];
  if (MUSIC.has(id)) { const s = new Float32Array(512 * Math.round(48000 * dt / 512)); for (let i = 0; i < s.length; i++) { const u = t + i / 48000, b = u % .5; s[i] = .55 * Math.sin(2 * Math.PI * 52 * b) * Math.exp(-b / .13) + .10 * Math.sin(2 * Math.PI * 440 * u) * Math.exp(-(u % .25) / .1) + .04 * (Math.random() * 2 - 1); } m.sound = Array.from({ length: s.length / 512 }, (_, k) => s.slice(512 * k, 512 * k + 512)); }
  return m;
}
async function to(id, second) {                              // wind a show to a moment, quickly at first
  await T.play(id); await hand.step(.02); let raw, t = 0;
  for (; t < second - 2; t += .1) await hand.step(.1, more(id, t, .1));
  for (; t < second; t += .04) raw = await hand.step(.04, more(id, t, .04));
  if (FLASH[id]) for (let k = 0; k < 1500; k++) { raw = await hand.step(.03); let sum = 0; for (let i = 351; i < 1161; i++) sum += raw[i]; if (sum / 810 / 255 > FLASH[id]) break; }
}
async function film(name, fps, width, quality, shots) {       // one picture after the other, and a soft change between two shows
  let n = 0, old = null;
  for (const [id, second, long] of shots) {
    await to(id, second);
    for (let k = 0; k < Math.round(long * fps); k++) {
      await hand.step(1 / fps); x.globalAlpha = 1; take();
      if (old && k < 7) { x.globalAlpha = 1 - (k + 1) / 8; x.drawImage(old, 0, 0); x.globalAlpha = 1; }
      await send(`${name}.rgba`, pixels()); n++;
    }
    old = new OffscreenCanvas(c.width, c.height); old.getContext('2d').drawImage(c, 0, 0);
  }
  films[name] = { fps, width, quality, size: [c.width, c.height] }; await say(`${name}: ${n} pictures`);
}

for (let i = 0; i < 400 && !T.state().ready; i++) await new Promise(r => setTimeout(r, 150));
{ const g = document.createElement('canvas').getContext('webgl2'), e = g?.getExtension('WEBGL_debug_renderer_info'); await say('drawn by ' + (e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'nobody')); }
T.start(true); const only = new URLSearchParams(location.search).get('only');
if (!only || only === 'stills') {
  start(800, 334); let n = 0;
  for (const [id, second] of Object.entries(BEST)) { await to(id, second); take(); await send(`shows/${id}.rgba?800x334`, pixels()); if (++n % 47 === 0) await say(`${n} shows`); }
}
if (!only || only === 'small') { start(560, 234); for (const [id, second] of Object.entries(SMALL)) await film(id, 20, 560, 86, [[id, second, 4]]); }
if (!only || only === 'hero') { press('around'); start(1200, 500); for (let i = 0; i < 40; i++) hand.settle(.05); await film('hero', 16, 1000, 78, HERO); }
if (!only || only === 'card') { if (only) press('around'); start(1280, 640); for (let i = 0; i < 40; i++) hand.settle(.05); await to('aurora', 15); take(); await send('card/social.rgba?1280x640', pixels()); }
if (window.TROUBLE) await say('TROUBLE: ' + window.TROUBLE); await send('films.json', JSON.stringify(films)); await send('done', ''); document.title = 'DONE';
