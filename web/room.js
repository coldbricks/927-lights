import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { Pass } from 'three/addons/postprocessing/Pass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';

const $ = i => document.getElementById(i), un = b => Uint8Array.from(atob(b), c => c.charCodeAt(0));
const LAY = window.LAYOUT, N = 117, LEDS = LAY.lid.length, MM = v => v / 100;       // 1 unit is 100 mm

// ---- the laptop: 399 x 298 mm, every key and every light where it really is ------------------------------
// Keys and light bar: from the laptop itself. Lid, logo, trackpad and hinges: measured in Notebookcheck's photos of a G835LX,
// with the keys as the ruler (they fit within half a millimeter; the lid LEDs come out at ASUS's own spacing).
const canvas = $('view'), gl = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance' });
gl.toneMapping = THREE.NeutralToneMapping;
const scene = new THREE.Scene(), H = .22; scene.fog = new THREE.Fog(0x020204, 7, 15); scene.background = new THREE.Color(0x020204);
const metal = new THREE.MeshStandardMaterial({ color: 0x23262d, roughness: .46, metalness: .5 });
const board = (x, y) => new THREE.Vector3(MM(x - 200), H, MM(y - 145));             // lamp millimeters to the room
scene.add(new THREE.HemisphereLight(0x8fa4c8, 0x0a0c12, .50));
for (const [x, y, z, power] of [[-3, 4, -6, 1.1], [4, 2.5, -5, .7], [1, 6, 3, .35]]) { const l = new THREE.DirectionalLight(0xbfd0ff, power); l.position.set(x, y, z); scene.add(l); }
const desk = new THREE.Mesh(new THREE.PlaneGeometry(40, 40), new THREE.MeshStandardMaterial({ color: 0x08090c, roughness: .8 })); desk.rotation.x = -Math.PI / 2; scene.add(desk);
// The case from above: round corners, straight sides in small steps, so light that runs around it can change color on the way.
const ROUND = 8, SIDE = 24, around = 4 * (ROUND + SIDE);
function outline(inset) {
  const r = Math.max(.09 - inset * .5, .02), w = 1.995 - inset - r, d = 1.49 - inset - r, C = [[1, 1], [-1, 1], [-1, -1], [1, -1]], p = [];
  C.forEach(([sx, sz], k) => {
    for (let i = 0; i <= ROUND; i++) { const a = (k + i / ROUND) * Math.PI / 2; p.push([sx * w + r * Math.cos(a), sz * d + r * Math.sin(a)]); }
    const [x, z] = p[p.length - 1], n = C[(k + 1) % 4], a = (k + 1) * Math.PI / 2, X = n[0] * w + r * Math.cos(a), Z = n[1] * d + r * Math.sin(a);
    for (let i = 1; i < SIDE; i++) p.push([x + (X - x) * i / SIDE, z + (Z - z) * i / SIDE]);
  }); return p;
}
function loft(levels) {                                       // [height, inset] from the bottom up
  const at = levels.map(([y, inset]) => outline(inset).map(([x, z]) => [x, y, z])), v = [];
  for (let l = 1; l < at.length; l++) for (let i = 0; i < around; i++) { const a = at[l - 1][i], b = at[l - 1][(i + 1) % around], c = at[l][i], d = at[l][(i + 1) % around]; v.push(...a, ...c, ...b, ...b, ...c, ...d); }
  return v;
}
const solid = (v, material) => { const q = new THREE.BufferGeometry(); q.setAttribute('position', new THREE.Float32BufferAttribute(v, 3)); q.computeVertexNormals(); return new THREE.Mesh(q, material); };
const rim = outline(.010), lidOfBase = rim.flatMap((p, i) => { const q = rim[(i + 1) % around]; return [0, H, 0, q[0], H, q[1], p[0], H, p[1]]; });
scene.add(solid([...loft([[.068, .118], [.125, .012], [.137, 0], [H - .010, 0], [H, .010]]), ...lidOfBase], metal));
const box = (w, h, d, x, y, z, color, rough = .6, shine = .3, round = 0) => { const m = new THREE.Mesh(round ? new RoundedBoxGeometry(w, h, d, 3, round) : new THREE.BoxGeometry(w, h, d), new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: shine })); m.position.set(x, y, z); return m; };
// Behind the lid the case goes on for 29 mm: the shelf with the exhausts.
{ const cut = [[-1.488, H - .03], [-1.470, H + .055], [-1.435, H + .078], [-1.225, H + .078], [-1.200, H]], v = [], L = 1.965; for (let i = 0; i < cut.length; i++) { const [z, y] = cut[i], [Z, Y] = cut[(i + 1) % cut.length]; v.push(-L, y, z, -L, Y, Z, L, y, z, L, y, z, -L, Y, Z, L, Y, Z); if (i && i < cut.length - 1) for (const x of [L, -L]) { const t = [[x, cut[0][1], cut[0][0]], [x, y, z], [x, Y, Z]]; v.push(...(x > 0 ? t : t.reverse()).flat()); } } scene.add(solid(v, metal)); }
for (let i = 0; i < 14; i++) scene.add(box(.205, .070, .012, 1.60 - .47 * (i >> 1) - .222 * (i % 2), .168, -1.489, 0x010102, 1, 0));
for (const x of [-1.8375, 1.834]) scene.add(box(.125, .115, .17, x, H + .045, -1.150, 0x43474f, .32, .75, .03));
scene.add(box(3.50, .050, .09, 0, H + .018, -1.165, 0x191b20, .6, .3, .015), box(3.20, .006, .006, 0, H + .036, -1.119, 0x020203, 1, 0));
const plane = (w, h, x, y, color, rough, lift) => { const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: .3 })); m.rotation.x = -Math.PI / 2; m.position.copy(board(x, y)).y += lift; return m; };
scene.add(plane(1.508, .990, 165, 235.4, 0x3a3e47, .5, .0008), plane(1.496, .978, 165, 235.4, 0x0c0d11, .32, .0016));      // trackpad, 150 x 98 mm, and the fine line around it
{ const p = new THREE.Mesh(new THREE.CylinderGeometry(.082, .086, .02, 6), new THREE.MeshStandardMaterial({ color: 0x0b0c0f, roughness: .5 })); p.rotation.y = Math.PI / 6; p.position.copy(board(366, 62)).y += .01; scene.add(p); }

function soft() {                                              // a round glow
  const c = document.createElement('canvas'); c.width = c.height = 128; const x = c.getContext('2d'), g = x.createRadialGradient(64, 64, 0, 64, 64, 64);
  for (let i = 0; i <= 10; i++) g.addColorStop(i / 10, `rgba(255,255,255,${Math.pow(1 - i / 10, 2.2)})`); x.fillStyle = g; x.fillRect(0, 0, 128, 128); return new THREE.CanvasTexture(c);
}
function many(count, geometry, material, place) {
  const m = new THREE.InstancedMesh(geometry, material, count), o = new THREE.Object3D(); m.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(count * 3), 3); m.instanceColor.setUsage(THREE.DynamicDrawUsage); m.frustumCulled = false;
  for (let i = 0; i < count; i++) { o.position.set(0, 0, 0); o.rotation.set(0, 0, 0); o.scale.set(1, 1, 1); place(o, i); o.updateMatrix(); m.setMatrixAt(i, o.matrix); } return m;
}
const glow = new THREE.MeshBasicMaterial({ map: soft(), blending: THREE.AdditiveBlending, transparent: true, depthWrite: false }), flat = new THREE.PlaneGeometry(1, 1), caps = LAY.keys;
const under = many(caps.length, flat, glow, (o, i) => { const k = caps[i]; o.position.copy(board(k.x, k.y)).y += .004; o.rotation.x = -Math.PI / 2; o.scale.set(MM(k.w * 1.5 + 22), MM(k.h * 1.4 + 24), 1); });
scene.add(under);
// The light bar: one ring around the whole underside. It has twelve lamps, three at each corner: one for the corner itself, one along each side.
const bars = LAY.bar, step = (a, b, x) => { const t = Math.min(Math.max((x - a) / (b - a), 0), 1); return t * t * (3 - 2 * t); }, ring = outline(.137), barLight = new Float32Array(bars.length * 3);
const share = ring.map(([x, z]) => {                          // which lamps light this spot of the ring, and how much
  const w = bars.map(b => { const sx = b.x < 200 ? -1 : 1, sz = b.y < 145 ? -1 : 1; return b.x % 400 || b.y % 290 ? 0 : 1 - step(.10, .50, Math.hypot(x - sx * 1.82, z - sz * 1.32)); }), left = Math.max(1 - w.reduce((a, b) => a + b, 0), 0), flatSide = Math.abs(z) > 1.30;
  bars.forEach((b, j) => { const sx = b.x < 200 ? -1 : 1, sz = b.y < 145 ? -1 : 1; if (b.x % 400 && flatSide && sz === Math.sign(z)) w[j] = left * step(-1.1, 1.1, sx * x); if (b.y % 290 && !flatSide && sx === Math.sign(x)) w[j] = left * step(-.8, .8, sz * z); });
  return w.map((v, j) => [j, v]).filter(q => q[1] > .002);
});
const band = solid(loft([[.048, .157], [.068, .118]]), new THREE.MeshBasicMaterial({ vertexColors: true })), bandLight = new THREE.Float32BufferAttribute(new Float32Array(around * 18), 3); bandLight.setUsage(THREE.DynamicDrawUsage); band.geometry.setAttribute('color', bandLight); scene.add(band);
// What each lamp does to the desk never changes, so it is worked out once: twelve pictures in three textures. Every frame only mixes them.
const FX = 168, FZ = 152, SX = 8.4, SZ = 7.6, fields = [0, 1, 2].map(() => new Uint16Array(FX * FZ * 4));
{ const long = ring.map((p, i) => { const q = ring[(i + 1) % around], o = ring[(i + around - 1) % around]; return Math.hypot(q[0] - o[0], q[1] - o[1]) / 2; }), sum = new Float64Array(12);
  for (let j = 0; j < FZ; j++) for (let i = 0; i < FX; i++) { const x = (i + .5) / FX * SX - SX / 2, z = SZ / 2 - (j + .5) / FZ * SZ; sum.fill(0);
    for (let k = 0; k < around; k++) { const d = (x - ring[k][0]) ** 2 + (z - ring[k][1]) ** 2 + .0484, e = long[k] * .024 / (d * Math.sqrt(d)); for (const [l, w] of share[k]) sum[l] += w * e; }
    for (let l = 0; l < 12; l++) fields[l >> 2][4 * (j * FX + i) + (l & 3)] = THREE.DataUtils.toHalfFloat(sum[l]); } }
const spill = new THREE.Mesh(new THREE.PlaneGeometry(SX, SZ), new THREE.ShaderMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, uniforms: { lamps: { value: barLight }, ...Object.fromEntries(fields.map((f, i) => { const t = new THREE.DataTexture(f, FX, FZ, THREE.RGBAFormat, THREE.HalfFloatType); t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true; return ['f' + i, { value: t }]; })) },
  vertexShader: 'varying vec2 at;void main(){at=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
  fragmentShader: `varying vec2 at;uniform sampler2D f0,f1,f2;uniform vec3 lamps[12];void main(){vec4 a=texture2D(f0,at),b=texture2D(f1,at),c=texture2D(f2,at);vec2 e=smoothstep(.5,.36,abs(at-.5));
   gl_FragColor=vec4(e.x*e.y*(lamps[0]*a.x+lamps[1]*a.y+lamps[2]*a.z+lamps[3]*a.w+lamps[4]*b.x+lamps[5]*b.y+lamps[6]*b.z+lamps[7]*b.w+lamps[8]*c.x+lamps[9]*c.y+lamps[10]*c.z+lamps[11]*c.w),1.);}` }));
spill.rotation.x = -Math.PI / 2; spill.position.y = .004; scene.add(spill);

// Keycaps: one flat picture says which lamp is under every spot, a tiny texture says what each lamp does right now.
const KX = 18, KY = 46, KW = 364, KH = 138, S = 2048 / KW, lampPix = new Uint8Array(N * 4).fill(255), lampTex = new THREE.DataTexture(lampPix, N, 1); lampTex.minFilter = lampTex.magFilter = THREE.NearestFilter;
function keycaps() {
  const [a, b] = [0, 1].map(() => { const c = document.createElement('canvas'); c.width = 2048; c.height = Math.round(KH * S); return c; }), m = a.getContext('2d'), n = b.getContext('2d');
  m.fillStyle = n.fillStyle = '#000'; m.fillRect(0, 0, 2048, 2048); n.fillRect(0, 0, 2048, 2048); m.textAlign = 'center'; m.textBaseline = 'middle'; m.globalCompositeOperation = 'lighter';
  for (const k of caps) {
    const w = (k.w - 1.6) * S, h = (k.h - 1.4) * S, x = (k.x - KX) * S - w / 2, y = (k.y - KY) * S - h / 2;
    n.fillStyle = `rgb(${k.i + 1},0,0)`; n.fillRect(Math.floor(x) - 3, Math.floor(y) - 3, Math.ceil(w) + 6, Math.ceil(h) + 6);
    m.fillStyle = 'rgb(255,0,0)'; m.beginPath(); m.roundRect(x, y, w, h, 9); m.fill();
    const g = m.createLinearGradient(0, y, 0, y + h); g.addColorStop(0, 'rgb(0,0,150)'); g.addColorStop(.18, 'rgb(0,0,60)'); g.addColorStop(.82, 'rgb(0,0,60)'); g.addColorStop(1, 'rgb(0,0,190)'); m.fillStyle = g; m.beginPath(); m.roundRect(x, y, w, h, 9); m.fill();
    const text = k.n || ''; m.fillStyle = 'rgb(0,255,0)';
    if (text) { const big = text.length === 1; m.font = `700 ${big ? 48 : text.length > 4 ? 23 : 27}px "927",Bahnschrift,"Arial Narrow",sans-serif`; m.fillText(text, x + w / 2, y + h / 2 + 2, w - 12); } else if (k.w < 60 && k.y < 70) { m.beginPath(); m.arc(x + w / 2, y + h / 2, 9, 0, 7); m.fill(); }
  }
  const mask = new THREE.CanvasTexture(a), which = new THREE.CanvasTexture(b); mask.anisotropy = 8; which.minFilter = which.magFilter = THREE.NearestFilter; which.generateMipmaps = false; return { mask, which };
}
const top = new THREE.Mesh(new THREE.PlaneGeometry(MM(KW), MM(KH)), new THREE.ShaderMaterial({ transparent: true, uniforms: { mask: { value: null }, which: { value: null }, lamps: { value: lampTex } },
  vertexShader: 'varying vec2 at;void main(){at=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
  fragmentShader: `varying vec2 at;uniform sampler2D mask,which,lamps;void main(){vec4 m=texture2D(mask,at);if(m.r<.05)discard;float i=floor(texture2D(which,at).r*255.+.5)-1.;vec4 l=texture2D(lamps,vec2((i+.5)/117.,.5));
   vec3 c=l.rgb;gl_FragColor=vec4(vec3(.010,.011,.014)+c*(.42+1.45*m.g+.75*m.b),m.r);}` }));
top.rotation.x = -Math.PI / 2; top.position.copy(board(KX + KW / 2, KY + KH / 2)).y += .024; scene.add(top);
document.fonts.load('700 48px "927"').catch(() => { }).then(() => { const k = keycaps(); top.material.uniforms.mask.value = k.mask; top.material.uniforms.which.value = k.which; });

// The lid ends 29 mm before the back of the case. From behind, the strip falls 35 degrees from left to right, and its rows are level.
// Behind every LED are nine small holes, three by three.
const LH = 2.67, hinge = new THREE.Group(); hinge.position.set(0, H + .045, -1.185); hinge.rotation.x = -.36; scene.add(hinge);
const plate = new THREE.Mesh(new RoundedBoxGeometry(3.99, LH, .066, 4, .032), metal); plate.position.y = LH / 2; hinge.add(plate, box(.40, .034, .058, 0, LH + .004, .004, 0x17191d, .5, .3, .012));
const back = (x, y, lift = .0335) => new THREE.Vector3(1.995 - MM(x), LH - MM(y), -lift), DX = .04136, DY = .02867;       // millimeters from the lid's top left corner, as seen from behind
{ const c = [[16.5, 46.5], [16.5, 133], [199, 255], [319, 255]].map(([x, y]) => back(x, y)); hinge.add(solid([c[0], c[1], c[2], c[0], c[2], c[3]].flatMap(v => [v.x, v.y, v.z]), new THREE.MeshStandardMaterial({ color: 0x14161a, roughness: .8, metalness: .2 }))); }
const holes = (() => { const c = document.createElement('canvas'); c.width = c.height = 96; const x = c.getContext('2d'); x.fillStyle = 'rgb(22,22,22)'; x.fillRect(0, 0, 96, 96); x.fillStyle = '#fff'; for (let i = 0; i < 9; i++) { x.beginPath(); x.arc(16 + 32 * (i % 3), 16 + 32 * Math.floor(i / 3), 10, 0, 7); x.fill(); } const t = new THREE.CanvasTexture(c); t.anisotropy = 8; return t; })();
const cell = new THREE.BufferGeometry(); cell.setAttribute('position', new THREE.Float32BufferAttribute([DX, 0, 0, 0, DY, 0, -DX, 0, 0, 0, -DY, 0], 3)); cell.setAttribute('uv', new THREE.Float32BufferAttribute([1, 0, 0, 0, 0, 1, 1, 1], 2)); cell.setIndex([0, 1, 2, 0, 2, 3]);
const LED = many(LEDS, cell, new THREE.MeshBasicMaterial({ map: holes }), (o, i) => { const [u, v] = LAY.lid[i]; o.position.copy(back(30.5 + (u - v) * 100 * DX, 54.9 + (u + v) * 100 * DY, .0345)); o.rotation.y = Math.PI; });
hinge.add(LED);
// The logo lamp. The real lid has ASUS's eye here; that is their trademark, so this one has our number.
const badge = new THREE.Mesh(new THREE.PlaneGeometry(.92, .50), new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false })); badge.position.copy(back(311, 104, .0345)); badge.rotation.y = Math.PI; badge.visible = false; hinge.add(badge);
document.fonts.load('700 48px "927"').catch(() => { }).then(() => { const c = document.createElement('canvas'); c.width = 460; c.height = 250; const x = c.getContext('2d'); x.setTransform(1, 0, -.21, 1, 26, 0); x.font = '700 262px "927",Bahnschrift,"Arial Narrow",sans-serif'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillStyle = '#fff'; x.fillText('927', 230, 138, 400); const t = new THREE.CanvasTexture(c); t.anisotropy = 8; badge.material.map = t; badge.material.needsUpdate = true; badge.visible = true; });
const screen = new THREE.Mesh(new THREE.PlaneGeometry(3.877, 2.423), new THREE.MeshStandardMaterial({ color: 0x07080a, roughness: .42, metalness: 0 })); screen.position.set(0, LH - .045 - 1.2115, .0338); hinge.add(screen);      // off: the lights are the show

// ---- the room ----------------------------------------------------------------------------------------------
// Off until you press THE ROOM. The place is made up; what is on the second keyboard, the eight lamps around the desk and the ceiling is what the program sends to real ones.
const chamber = new THREE.Group(), BOARD = LAY.board, RING = LAY.around.length; chamber.visible = false; scene.add(chamber);
const ringLight = new Float32Array(RING * 3), skyLight = new THREE.Vector3(), towards = LAY.around.map(a => [Math.sin(a * Math.PI / 180), -Math.cos(a * Math.PI / 180)]);
const boardPix = new Uint8Array(BOARD.length * 4).fill(255), boardTex = new THREE.DataTexture(boardPix, BOARD.length, 1); boardTex.minFilter = boardTex.magFilter = THREE.NearestFilter;
{ // a full-size keyboard, about 445 x 137 mm: a metal case, dark keycaps, and the light comes out between them
  const [bx, bz] = [2.53, -.06], group = new THREE.Group(), BW = 437.6, BH = 122, P = 2048 / BW; group.position.set(0, 0, bx); group.rotation.x = .06; chamber.add(group);
  group.add(box(4.45, .20, 1.37, 0, .135, 0, 0x1b1e24, .42, .7, .05));
  const [a, b] = [0, 1].map(() => { const c = document.createElement('canvas'); c.width = 2048; c.height = Math.round(BH * P); const x = c.getContext('2d'); x.fillStyle = '#000'; x.fillRect(0, 0, 2048, 2048); return x; });
  const at = k => [(k.x + 4.5) * P, (k.y + 1.5) * P, k.w * P, k.h * P]; a.globalCompositeOperation = 'lighter'; a.textAlign = 'center'; a.textBaseline = 'middle';
  BOARD.forEach((k, i) => { const [x, y, w, h] = at(k); b.fillStyle = `rgb(${i + 1},0,0)`; b.fillRect(Math.floor(x - w / 2), Math.floor(y - h / 2), Math.ceil(w) + 1, Math.ceil(h) + 1); a.fillStyle = 'rgb(255,0,0)'; a.fillRect(x - w / 2, y - h / 2, w, h); });
  a.globalCompositeOperation = 'source-over';
  const paint = () => { for (const k of BOARD) { const [x, y, w, h] = at(k), g = a.createLinearGradient(0, y - h / 2, 0, y + h / 2); g.addColorStop(0, 'rgb(20,70,0)'); g.addColorStop(.7, 'rgb(14,70,0)'); g.addColorStop(1, 'rgb(46,70,0)');
    a.fillStyle = g; a.beginPath(); a.roundRect(x - w / 2 + 1.35 * P, y - h / 2 + 1.1 * P, w - 2.7 * P, h - 2.9 * P, 1.6 * P); a.fill(); if (k.n) { a.fillStyle = 'rgb(20,70,150)'; a.font = `700 ${k.n.length === 1 ? 34 : 19}px "927",Bahnschrift,"Arial Narrow",sans-serif`; a.fillText(k.n, x, y - .6 * P, w - 4 * P); } } };
  paint(); const mask = new THREE.CanvasTexture(a.canvas), which = new THREE.CanvasTexture(b.canvas); mask.anisotropy = 8; which.minFilter = which.magFilter = THREE.NearestFilter; which.generateMipmaps = false;
  document.fonts.load('700 48px "927"').catch(() => { }).then(() => { paint(); mask.needsUpdate = true; });
  const caps = new THREE.Mesh(new THREE.PlaneGeometry(MM(BW), MM(BH)), new THREE.ShaderMaterial({ uniforms: { mask: { value: mask }, which: { value: which }, lamps: { value: boardTex }, sky: { value: skyLight } }, vertexShader: 'varying vec2 at;void main(){at=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
    fragmentShader: `varying vec2 at;uniform sampler2D mask,which,lamps;uniform vec3 sky;void main(){vec4 m=texture2D(mask,at);float i=floor(texture2D(which,at).r*255.+.5)-1.;vec3 c=i<0.?vec3(0.):texture2D(lamps,vec2((i+.5)/${BOARD.length}.,.5)).rgb;
     gl_FragColor=vec4(vec3(.008,.009,.011)*(1.+m.g)+c*m.r*1.5+(m.g*.05+m.b*.10)*(vec3(.25)+sky),1.);}` }));
  caps.rotation.x = -Math.PI / 2; caps.position.set(0, .237, bz); group.add(caps);
}
const lampsIn = { ring: { value: ringLight }, sky: { value: skyLight } }, dirs = towards.map(([x, z]) => `vec2(${x.toFixed(4)},${z.toFixed(4)})`), sum = f => dirs.map((d, i) => `c+=ring[${i}]*${f(d)};`).join('');
{ // walls and ceiling: every lamp washes its own piece of wall, the sky comes down from above
  const wall = new THREE.Mesh(new THREE.CylinderGeometry(12.5, 12.5, 11, 96, 1, true), new THREE.ShaderMaterial({ side: THREE.BackSide, uniforms: lampsIn, vertexShader: 'varying vec3 p;void main(){p=position+vec3(0.,5.5,0.);gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
    fragmentShader: `varying vec3 p;uniform vec3 ring[${RING}],sky;void main(){vec2 d=normalize(p.xz);float up=exp(-pow((p.y-2.2)/2.9,2.));vec3 c=vec3(.0012,.0014,.002);${sum(q => `up*.27*pow(max(dot(d,${q}),0.),14.)`)}c+=sky*.17*smoothstep(1.5,10.,p.y);gl_FragColor=vec4(c,1.);}` }));
  wall.position.y = 5.5; chamber.add(wall);
  const top = new THREE.Mesh(new THREE.CircleGeometry(12.5, 64), new THREE.ShaderMaterial({ side: THREE.DoubleSide, uniforms: lampsIn, vertexShader: 'varying vec2 p;void main(){p=position.xy;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}', fragmentShader: `varying vec2 p;uniform vec3 ring[${RING}],sky;void main(){gl_FragColor=vec4(sky*.42*exp(-dot(p,p)/70.),1.);}` }));
  top.rotation.x = Math.PI / 2; top.position.y = 11; chamber.add(top);
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(25, 25), new THREE.ShaderMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, uniforms: lampsIn, vertexShader: 'varying vec2 p;void main(){p=vec2(position.x,-position.y);gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
    fragmentShader: `varying vec2 p;uniform vec3 ring[${RING}],sky;void main(){vec3 c=sky*.022;${sum(q => `.066*exp(-dot(p-7.5*${q},p-7.5*${q})/14.)`)}gl_FragColor=vec4(c*smoothstep(12.5,8.,length(p)),1.);}` }));
  floor.rotation.x = -Math.PI / 2; floor.position.y = .003; chamber.add(floor);
}
const fromAbove = new THREE.HemisphereLight(0, 0, 1.6), fromAround = towards.map(([x, z]) => { const l = new THREE.DirectionalLight(0, .55); l.position.set(6 * x, 2.4, 6 * z); return l; }); chamber.add(fromAbove, ...fromAround);
function roomLight(raw) {                                     // 108 keys, eight lamps, one ceiling
  const n = BOARD.length; for (let i = 0; i < n; i++) for (let q = 0; q < 3; q++) boardPix[4 * i + q] = raw[3 * i + q]; boardTex.needsUpdate = true;
  for (let i = 0; i < 3 * RING; i++) ringLight[i] = raw[3 * n + i] / 255; const s = 3 * (n + RING), soft = 1 - Math.exp(-pace / .06);     // an Aputure light gets there on its own, not in one step
  skyLight.set(skyLight.x + (raw[s] / 255 - skyLight.x) * soft, skyLight.y + (raw[s + 1] / 255 - skyLight.y) * soft, skyLight.z + (raw[s + 2] / 255 - skyLight.z) * soft);
  fromAbove.color.setRGB(skyLight.x, skyLight.y, skyLight.z); fromAround.forEach((l, i) => l.color.setRGB(ringLight[3 * i], ringLight[3 * i + 1], ringLight[3 * i + 2]));
}

// ---- two seats ---------------------------------------------------------------------------------------------
const seats = [{ at: new THREE.Vector3(0, .28, -.30), far: 5.05, az: 0, el: .98 }, { at: new THREE.Vector3(0, 1.30, -1.75), far: 4.7, az: Math.PI + .22, el: .17 }].map(s => ({ ...s, az0: s.az, el0: s.el, cam: new THREE.PerspectiveCamera(36, 1, .1, 60), box: [0, 0, 1, 1] }));
let sides = 0;                                                 // 0 both, 1 yours, 2 theirs
class Seats extends Pass {
  constructor() { super(); this.needsSwap = false; }
  render(r, write, read) {
    // Clear all of it first and split on whole pixels: a row that belongs to nobody holds junk, and the glow makes a white screen of it.
    const w = read.width, h = read.height, whole = () => { read.viewport.set(0, 0, w, h); read.scissor.set(0, 0, w, h); read.scissorTest = false; };
    whole(); r.setRenderTarget(read); r.setClearColor(0x020204, 1); r.clear();
    for (const s of seats) if (s.box) { const [x, y, a, b] = s.box, l = Math.round(x * w), d = Math.round(y * h); read.viewport.set(l, d, Math.round((x + a) * w) - l, Math.round((y + b) * h) - d); read.scissor.copy(read.viewport); read.scissorTest = true; r.setRenderTarget(read); r.render(scene, s.cam); }
    whole();
  }
}
const composer = new EffectComposer(gl, new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples: 4 })), bloom = new UnrealBloomPass(new THREE.Vector2(4, 4), .36, .50, .04);
composer.addPass(new Seats()); composer.addPass(bloom); composer.addPass(new OutputPass());
let wound = null;                                               // set by hand(): somebody else winds the clock
function fit() {
  const r = wound || $('room').getBoundingClientRect(), dpr = wound ? 1 : Math.min(devicePixelRatio, 1.75), wide = r.width > r.height * 1.25;
  const w = Math.max(Math.floor(r.width * dpr), 2), h = Math.max(Math.floor(r.height * dpr), 2);
  gl.setPixelRatio(1); gl.setSize(w, h, false); composer.setPixelRatio(1); composer.setSize(w, h);
  seats[0].box = sides === 2 ? null : sides === 1 ? [0, 0, 1, 1] : wide ? [0, 0, .5, 1] : [0, 0, 1, .5]; seats[1].box = sides === 1 ? null : sides === 2 ? [0, 0, 1, 1] : wide ? [.5, 0, .5, 1] : [0, .5, 1, .5];
  $('seam').className = sides ? '' : wide ? 'beside' : 'below';
  seats.forEach((s, i) => { const l = $('seat' + i); l.hidden = !s.box; if (s.box) { l.style.left = `calc(${s.box[0] * 100}% + 14px)`; l.style.top = `calc(${(1 - s.box[1] - s.box[3]) * 100}% + 12px)`; s.cam.aspect = r.width * s.box[2] / (r.height * s.box[3]); s.cam.updateProjectionMatrix(); s.fit = Math.max(1, 1.44 / s.cam.aspect); } });
}
new ResizeObserver(fit).observe($('room'));
const seatAt = e => { const r = canvas.getBoundingClientRect(), x = (e.clientX - r.left) / r.width, y = 1 - (e.clientY - r.top) / r.height; return seats.map(s => s.box && [s, (x - s.box[0]) / s.box[2], (y - s.box[1]) / s.box[3]]).find(q => q && q[1] >= 0 && q[1] <= 1 && q[2] >= 0 && q[2] <= 1); };
let drag = null, moved = 0; const ray = new THREE.Raycaster(), taps = [];
canvas.onpointerdown = e => { const q = seatAt(e); if (!q) return; drag = { s: q[0], x: e.clientX, y: e.clientY }; moved = 0; canvas.setPointerCapture(e.pointerId); };
canvas.onpointermove = e => { mouse = [e.clientX / innerWidth, e.clientY / innerHeight]; if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; moved += Math.abs(dx) + Math.abs(dy); drag.s.az -= dx * .006; drag.s.el = Math.min(Math.max(drag.s.el + dy * .005, .03), 1.5); drag.x = e.clientX; drag.y = e.clientY; };
canvas.onpointerup = e => {
  if (drag && moved < 6) { const q = seatAt(e); ray.setFromCamera(new THREE.Vector2(q[1] * 2 - 1, q[2] * 2 - 1), q[0].cam); const hit = ray.intersectObject(top)[0]; if (hit) { const x = KX + hit.uv.x * KW, y = KY + (1 - hit.uv.y) * KH, k = caps.find(k => Math.abs(k.x - x) < k.w / 2 && Math.abs(k.y - y) < k.h / 2); if (k) taps.push(k.i); } }
  drag = null;
};
canvas.ondblclick = () => seats.forEach(s => { s.az = s.az0; s.el = s.el0; });
canvas.addEventListener('wheel', e => { const q = seatAt(e); if (q) q[0].far = Math.min(Math.max(q[0].far * (1 + e.deltaY * .0007), 2.2), 11); e.preventDefault(); }, { passive: false });

// ---- one frame of light ------------------------------------------------------------------------------------
// These are the bytes the laptop's own lamps get. Taken as: twice the number, twice the light. The lid runs at 80 percent, the program's own default.
const lin = Float32Array.from({ length: 256 }, (_, i) => i / 255), led = Float32Array.from({ length: 256 }, (_, i) => .006 + 1.75 * i / 255 / .8);
function light(raw) {
  for (let i = 0; i < N; i++) { lampPix[4 * i] = raw[3 * i]; lampPix[4 * i + 1] = raw[3 * i + 1]; lampPix[4 * i + 2] = raw[3 * i + 2]; } lampTex.needsUpdate = true;
  const put = (mesh, list, gain) => { const a = mesh.instanceColor.array; list.forEach((k, j) => { for (let q = 0; q < 3; q++) a[3 * j + q] = lin[raw[3 * k.i + q]] * gain; }); mesh.instanceColor.needsUpdate = true; };
  put(under, caps, .72);
  bars.forEach((k, j) => { for (let q = 0; q < 3; q++) barLight[3 * j + q] = lin[raw[3 * k.i + q]]; });
  const b = bandLight.array, spot = (i, o) => { for (let q = 0; q < 3; q++) { let v = 0; for (const [l, w] of share[i]) v += w * barLight[3 * l + q]; b[o + q] = v * 3.4; } };
  for (let i = 0; i < around; i++) { const n = (i + 1) % around, o = 18 * i; spot(i, o); spot(i, o + 3); spot(n, o + 6); for (let q = 0; q < 3; q++) { b[o + 9 + q] = b[o + 15 + q] = b[o + 6 + q]; b[o + 12 + q] = b[o + q]; } } bandLight.needsUpdate = true;
  const g = LAY.logo[0], shine = 1.9; badge.material.color.setRGB(.010 + shine * lin[raw[3 * g]], .011 + shine * lin[raw[3 * g + 1]], .013 + shine * lin[raw[3 * g + 2]]);
  if (raw.length > 3 * N + LEDS) roomLight(raw.subarray(3 * N + LEDS));
  const a = LED.instanceColor.array; for (let i = 0; i < LEDS; i++) a[3 * i] = a[3 * i + 1] = a[3 * i + 2] = led[raw[3 * N + i]]; LED.instanceColor.needsUpdate = true;
}

// ---- Python, in its own thread -----------------------------------------------------------------------------
// From a file on disk only a data: address may start this kind of worker. On a website a blob: is better: the browser then keeps Python for the next visit.
const code = $('worker').textContent, worker = new Worker(location.protocol === 'file:' ? 'data:text/javascript;charset=utf-8,' + encodeURIComponent(code) : URL.createObjectURL(new Blob([code], { type: 'text/javascript' })), { type: 'module' });
let pace = 1 / 60, shown = null, ready = false, open = false, waiting = false, last = 0, want = null, current = null, mouse = null, calmOnly = false, chunks = [], asked = 0, stats = { n: 0, cost: 0 }; const held = new Set(), pressed = [], films = {}, info = {};
worker.onmessage = ({ data: m }) => {
  if (m.k === 'step') $('load').textContent = 'LOADING ' + m.text.toUpperCase();
  else if (m.k === 'ready') { ready = true; $('load').textContent = 'READY'; $('go').disabled = $('calm').disabled = false; }
  else if (m.k === 'film') films[m.name](); else if (m.k === 'error') { waiting = false; const l = $('load'); if (l) { l.textContent = 'TROUBLE'; l.className = 'bad'; } $('says').textContent = m.text.split('\n').filter(Boolean).pop(); window.TROUBLE = m.text; if (shown) { shown(new Uint8Array(3 * N + LEDS)); shown = null; } }
  else if (m.k === 'frame') { waiting = false; light(m.raw); if (shown) { shown(m.raw); shown = null; } stats.n++; stats.cost += m.cost; if (!wound) for (const h of m.hits || []) strike(h); if (m.says !== undefined && m.says !== info.says) { info.says = m.says; const s = LAY.scenes.find(s => s.id === current); $('says').textContent = (s && s.live ? 'SAMPLE DATA: ' : '') + m.says; } }
};
const pack = un(window.ENGINE).buffer; worker.postMessage({ k: 'boot', zip: pack }, [pack]);
window.FILM = (name, b) => { const d = un(b).buffer; worker.postMessage({ k: 'film', name, data: d }, [d]); };
const film = name => films[name] === undefined ? new Promise((ok, no) => { films[name] = () => { films[name] = null; ok(); };
  if (location.protocol !== 'file:') { fetch(`films/${name}.npz`).then(r => r.ok ? r.arrayBuffer() : Promise.reject()).then(d => worker.postMessage({ k: 'film', name, data: d }, [d])).catch(() => { delete films[name]; no(); }); return; }
  const s = document.createElement('script'); s.src = `films/${name}.js`; s.onerror = () => { delete films[name]; no(); }; document.head.append(s); }) : Promise.resolve();
async function play(id) {
  const s = LAY.scenes.find(s => s.id === id); if (!s) return; current = id; info.says = null; $('name').textContent = s.name; $('tag').textContent = s.tag; $('says').textContent = ''; history.replaceState(null, '', '#' + id);
  document.querySelectorAll('.show').forEach(b => { const on = b.dataset.id === id; b.setAttribute('aria-pressed', on); if (on) b.scrollIntoView({ block: 'nearest' }); });
  if (s.film) { $('says').textContent = 'Fetching the film...'; try { await film(s.film); if (s.level) await film(s.film + '_level'); } catch (_) { $('says').textContent = 'This film is not here.'; return; } $('says').textContent = ''; }
  if (current === id) want = { ...want, scene: id }; touring = performance.now();
}

// ---- the opening: a recording, so there is light before Python has arrived ------------------------------------
let reel = null; (async () => { const o = window.OPENING, d = new Uint8Array(await new Response(new Blob([un(o.data)]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer()), w = 3 * N + LEDS; for (let i = w; i < d.length; i++) d[i] += d[i - w]; reel = { d, w, n: d.length / w, fps: o.fps }; })();

let touring = 0, stepBack = 0, drawn = 0; const list = () => LAY.scenes.filter(s => !calmOnly || s.calm);
function draw(now) {
  requestAnimationFrame(draw); if (wound) return;
  const dt = Math.min((now - last) / 1000, .1);
  if (open && ready && !waiting) {
    last = now; pace = dt; waiting = true; const ask = now - asked > 120; if (ask) asked = now;
    worker.postMessage({ k: 'frame', dt, hits: [...pressed.splice(0), ...taps.splice(0)], held: [...held], x: mouse ? mouse[0] : -1, y: mouse ? mouse[1] : -1, sound: chunks.splice(0), set: want, ask }); want = null;
  } else if (!open && reel) { const f = Math.floor(now / 1000 * reel.fps) % reel.n; light(reel.d.subarray(f * reel.w, (f + 1) * reel.w)); }
  if ($('tour').getAttribute('aria-pressed') === 'true' && now - touring > 32000) { const all = list().filter(s => !s.game); play(all[Math.floor(Math.random() * all.length)].id); }
  look(now); composer.render();
}
function look(now) {
  const wide = chamber.visible ? 1 : 0; if (Math.abs(wide - stepBack) > .001) stepBack += (wide - stepBack) * Math.min(Math.max(now - drawn, 0) / 260, 1); drawn = now;
  seats[0].at.z = -.30 + .95 * stepBack; seats[1].at.y = 1.30 + .35 * stepBack;
  seats.forEach((s, i) => { if (!s.box) return; const az = s.az + .07 * Math.sin(now / 7300 + i * 2), el = s.el + .02 * Math.sin(now / 5100 + i), d = s.far * s.fit * (1 + [.30, .22][i] * stepBack); s.cam.position.set(s.at.x + d * Math.sin(az) * Math.cos(el), s.at.y + d * Math.sin(el), s.at.z + d * Math.cos(az) * Math.cos(el)); s.cam.lookAt(s.at); });
}
// For web/shots.py, which takes the pictures in docs/: every picture is asked for, one after the other, so none is missed however long it takes.
const hand = {
  start(width, height, seat = 0) { Object.assign(this, { width, height }); wound = { width, height }; sides = seat; fit(); this.t = 0; },
  settle(dt) { this.t += dt; look(this.t * 1000); },            // lets the camera get where it is going
  async step(dt, more) { this.t += dt; pace = dt; return new Promise(ok => { shown = ok; worker.postMessage({ k: 'frame', dt, hits: more?.hits || [], held: more?.held || [], x: more?.x ?? -1, y: more?.y ?? -1, sound: more?.sound || [], set: want, ask: true }); want = null; }); },
  draw(on) { look(this.t * 1000); composer.render(); on.drawImage(canvas, 0, 0); },
  end() { wound = null; waiting = false; fit(); }
};

// ---- hands ----------------------------------------------------------------------------------------------------
const HID = { Enter: 40, Escape: 41, Backspace: 42, Tab: 43, Space: 44, Minus: 45, Equal: 46, BracketLeft: 47, BracketRight: 48, Backslash: 49, Semicolon: 51, Quote: 52, Backquote: 53, Comma: 54, Period: 55, Slash: 56, CapsLock: 57, PrintScreen: 70, Pause: 72, Home: 74, Delete: 76, ArrowRight: 79, ArrowLeft: 80, ArrowDown: 81, ArrowUp: 82, NumLock: 83, NumpadDivide: 84, NumpadMultiply: 85, NumpadSubtract: 86, NumpadAdd: 87, NumpadEnter: 88, Numpad0: 98, NumpadDecimal: 99, ControlLeft: 224, ShiftLeft: 225, AltLeft: 226, MetaLeft: 227, ControlRight: 228, ShiftRight: 229, AltRight: 230 };
for (let i = 0; i < 26; i++) HID['Key' + String.fromCharCode(65 + i)] = 4 + i; for (let i = 0; i < 10; i++) HID['Digit' + (i + 1) % 10] = 30 + i; for (let i = 0; i < 12; i++) HID['F' + (i + 1)] = 58 + i; for (let i = 0; i < 9; i++) HID['Numpad' + (i + 1)] = 89 + i;
const lampOf = e => { const k = caps.find(k => k.u === HID[e.code]); return k && k.i; };
addEventListener('keydown', e => {
  const i = lampOf(e), s = LAY.scenes.find(s => s.id === current); if (i === undefined || !open || e.target.matches('select,input')) return;
  if (s && s.keys && !e.ctrlKey && !e.altKey && !e.metaKey && !/^F(5|11|12)$/.test(e.code)) { e.preventDefault(); document.activeElement.blur(); }
  if (!e.repeat) pressed.push(i); held.add(i);
}, true);
addEventListener('keyup', e => { const i = lampOf(e); if (i !== undefined) held.delete(i); }); addEventListener('blur', () => held.clear());

// ---- ears: what plays on this page, and nothing else -------------------------------------------------------------
let ac, bus, hall, beating = 0;
function sound() {
  if (ac) return; ac = new AudioContext({ sampleRate: 48000 }); bus = ac.createGain(); bus.connect(ac.destination);
  const tap = ac.createScriptProcessor(512, 2, 1), mute = ac.createGain(); mute.gain.value = 0; bus.connect(tap); tap.connect(mute); mute.connect(ac.destination);
  tap.onaudioprocess = e => { const a = e.inputBuffer.getChannelData(0), b = e.inputBuffer.numberOfChannels > 1 ? e.inputBuffer.getChannelData(1) : a, m = new Float32Array(a.length); for (let i = 0; i < m.length; i++) m[i] = (a[i] + b[i]) / 2; chunks.push(m); if (chunks.length > 10) chunks.shift(); };
  const len = 48000 * 3, ir = ac.createBuffer(2, len, 48000); for (let c = 0; c < 2; c++) { const d = ir.getChannelData(c); let low = 0; for (let i = 0; i < len; i++) { const t = i / 48000; low += (Math.random() * 2 - 1 - low) * Math.max(.45 * Math.exp(-t * 1.6), .05); d[i] = low * Math.exp(-6.9 * t / 3) * (t < .02 ? t / .02 : 1); } for (const [t, g] of [[.262, .5], [.525, .8], [.787, .3], [1.05, .35]]) for (let i = 0; i < 260; i++) d[Math.floor(t * 48000) + i + c * 37] += g * (1 - i / 260) * (Math.random() * .6 + .2); }
  hall = ac.createConvolver(); hall.buffer = ir; const wet = ac.createGain(); wet.gain.value = 1.1; hall.connect(wet); wet.connect(ac.destination);       // an empty arena, three seconds long. The shows do not hear it, only you do
}
const tone = (t, a, b, long, gain, to, shape = 'sine') => { const o = ac.createOscillator(), g = ac.createGain(); o.type = shape; o.frequency.setValueAtTime(a, t); o.frequency.exponentialRampToValueAtTime(b, t + Math.min(long * .5, .12)); g.gain.setValueAtTime(.0001, t); g.gain.exponentialRampToValueAtTime(gain, t + .004); g.gain.exponentialRampToValueAtTime(.0001, t + long); o.connect(g); to.forEach(d => g.connect(d)); o.start(t); o.stop(t + long + .02); };
const hiss = (t, long, gain, low, to) => { const n = ac.createBufferSource(), f = ac.createBiquadFilter(), g = ac.createGain(), b = ac.createBuffer(1, 48000 * long | 0, 48000), d = b.getChannelData(0); for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1; n.buffer = b; f.type = 'highpass'; f.frequency.value = low; g.gain.setValueAtTime(gain, t); g.gain.exponentialRampToValueAtTime(.0001, t + long); n.connect(f); f.connect(g); to.forEach(d => g.connect(d)); n.start(t); };
function strike([drum, power]) {                               // SOUNDCHECK: you hear what you see, in the same room
  if (!ac || ac.state !== 'running' || beating || songOn) return; const t = ac.currentTime + .005, p = Math.min(power, 1.2) * .8, to = [ac.destination, hall];
  ({ kick: () => { tone(t, 135, 46, .42, p, to); hiss(t, .012, .25 * p, 2500, to); }, snare: () => { hiss(t, .20, .5 * p, 1300, to); tone(t, 240, 180, .13, .5 * p, to); }, high: () => tone(t, 230, 148, .40, .8 * p, to), mid: () => tone(t, 170, 105, .48, .85 * p, to), floor: () => tone(t, 118, 70, .62, .95 * p, to),
    bass: () => tone(t, 41.2, 41.2, .52, .62 * p, to, 'triangle'), voice: () => tone(t, 190, 150, .24, .22 * p, to, 'sawtooth'), all: () => { tone(t, 135, 40, .7, p, to); hiss(t, 1.6, .4 * p, 3500, to); tone(t, 82.4, 82.4, 1.2, .3 * p, to, 'sawtooth'); } })[drum]?.();
}
$('beat').onclick = () => {
  sound(); ac.resume(); const on = !beating; $('beat').setAttribute('aria-pressed', on); if (!on) { clearInterval(beating); beating = 0; return; } stopSong(); let at = ac.currentTime + .08, n = 0; const step = 60 / 122 / 2, notes = [43.7, 43.7, 43.7, 52, 43.7, 43.7, 58.3, 52];
  beating = setInterval(() => { while (at < ac.currentTime + .22) { if (n % 2 === 0) tone(at, 140, 45, .34, .85, [bus]); else { hiss(at, .05, .12, 7000, [bus]); tone(at, notes[(n >> 1) % 8] * 2, notes[(n >> 1) % 8] * 2, .2, .22, [bus], 'sawtooth'); } if (n % 8 === 4) hiss(at, .16, .22, 1500, [bus]); at += step; n++; } }, 50);
};
let songOn = null; const stopSong = () => { if (songOn) { songOn.pause(); URL.revokeObjectURL(songOn.src); songOn = null; $('song').textContent = 'YOUR SONG'; } };
$('song').onclick = () => songOn ? stopSong() : $('file').click();
$('file').onchange = () => { const f = $('file').files[0]; if (!f) return; sound(); ac.resume(); if (beating) $('beat').click(); stopSong(); songOn = new Audio(URL.createObjectURL(f)); songOn.loop = true; ac.createMediaElementSource(songOn).connect(bus); songOn.play(); $('song').textContent = 'STOP SONG'; $('file').value = ''; };

// ---- buttons ---------------------------------------------------------------------------------------------------------
let group = ''; for (const s of LAY.scenes) {
  if (s.group !== group) { const h = document.createElement('h2'); h.textContent = group = s.group; $('shows').append(h); }
  const b = document.createElement('button'), t = document.createElement('b'), d = document.createElement('span'); b.className = 'show'; b.dataset.id = s.id; b.style.setProperty('--accent', `rgb(${s.accent})`); t.textContent = s.name; d.textContent = s.tag; b.append(t, d); b.onclick = () => { if (!open) start(); play(s.id); }; $('shows').append(b);
}
function start(calm = false) {
  if (!ready) return; open = true; calmOnly = calm; $('start').remove(); sound(); ac.resume(); last = performance.now();
  if (calm) document.querySelectorAll('.show').forEach(b => b.hidden = !LAY.scenes.find(s => s.id === b.dataset.id).calm);
  document.querySelectorAll('#shows h2').forEach(h => { let n = h.nextElementSibling, any = false; while (n && n.matches('.show')) { any ||= !n.hidden; n = n.nextElementSibling; } h.hidden = !any; });
  const id = location.hash.slice(1); play(list().some(s => s.id === id) ? id : calm ? 'halfhour' : 'soundcheck');
}
$('go').onclick = () => start(); $('calm').onclick = () => start(true);
const move = by => { if (!open) return; const all = list(), i = all.findIndex(s => s.id === current); play(all[(i + by + all.length) % all.length].id); }; $('next').onclick = () => move(1); $('prev').onclick = () => move(-1);
$('tour').onclick = () => { const on = $('tour').getAttribute('aria-pressed') !== 'true'; $('tour').setAttribute('aria-pressed', on); touring = on ? -1e9 : performance.now(); };
$('around').onclick = () => { const on = !chamber.visible; $('around').setAttribute('aria-pressed', on); chamber.visible = on; $('roomsays').hidden = !on; want = { ...want, around: on }; };
// the same desk the program has: one master over everything, and how steep it is between dark and bright
for (const k of ['master', 'contrast']) { $(k).oninput = () => want = { ...want, [k]: $(k).value / 100 }; $(k).ondblclick = () => { $(k).value = 100; $(k).oninput(); }; }
$('dark').onclick = () => { const on = $('dark').getAttribute('aria-pressed') !== 'true'; $('dark').setAttribute('aria-pressed', on); want = { ...want, dark: on }; };
$('words').onclick = () => { const on = $('words').getAttribute('aria-pressed') !== 'true'; $('words').setAttribute('aria-pressed', on); want = { ...want, letters: on ? 'all' : 'need' }; };
$('sides').onclick = () => { sides = (sides + 1) % 3; $('sides').textContent = ['BOTH SIDES', 'YOUR SEAT', 'THE LID'][sides]; fit(); };
coldbricksThemes($('theme'));
window.TEST = { stats, seats, play, start, light, scene, hand, state: () => ({ ready, open, current, says: info.says, films: Object.keys(films) }) };
fit(); requestAnimationFrame(draw);
