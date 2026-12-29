'use strict';
// The picture on the deck. The show knows 117 lamps and 810 lid lights; every key and every piece of the touch strip gets its own part of it.
const zlib = require('zlib');

// ---- PNG, by hand: 8 bits, color or gray, no filter
const TABLE = Int32Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xEDB88320 ^ (n >>> 1) : n >>> 1; return n });
const crc = b => { let c = -1; for (let i = 0; i < b.length; i++) c = TABLE[(c ^ b[i]) & 255] ^ (c >>> 8); return (c ^ -1) >>> 0 };
const chunk = (name, data) => { const b = Buffer.allocUnsafe(12 + data.length); b.writeUInt32BE(data.length, 0); b.write(name, 4, 'latin1'); data.copy(b, 8); b.writeUInt32BE(crc(b.subarray(4, 8 + data.length)), 8 + data.length); return b };
const HEAD = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), TAIL = chunk('IEND', Buffer.alloc(0));
function png(px, w, h) {
  const n = px.length / h, raw = Buffer.allocUnsafe(h * (n + 1)), size = Buffer.alloc(13); size.writeUInt32BE(w, 0); size.writeUInt32BE(h, 4); size[8] = 8; size[9] = n > w ? 2 : 0;
  for (let y = 0; y < h; y++) { raw[y * (n + 1)] = 0; raw.set(px.subarray(n * y, n * (y + 1)), y * (n + 1) + 1) }
  return Buffer.concat([HEAD, chunk('IHDR', size), chunk('IDAT', zlib.deflateSync(raw, { level: 1 })), TAIL]);
}
const url = (px, w, h) => 'data:image/png;base64,' + png(px, w, h).toString('base64');

// ---- soft color: the lamps of the keyboard, blended into each other. The farther away the next lamp is, the softer, or the strip would show an edge between two of them
const NEAR = 6;
class Field {
  /** cols x rows points at (x, y) in mm of the laptop's keyboard, for a piece of w x h pixels. */
  constructor(lamps, xs, ys, w, h) {
    this.w = w; this.h = h; this.c = xs.length; this.r = ys.length; const n = this.c * this.r; this.who = new Uint16Array(n * NEAR); this.much = new Float32Array(n * NEAR); this.v = new Float32Array(n * 3);
    let o = 0;
    for (const y of ys) for (const x of xs) {
      const best = lamps.map(l => [((l.x - x) / 17) ** 2 + ((l.y - y) / 13) ** 2, l.i]).sort((a, b) => a[0] - b[0]).slice(0, NEAR), low = best[0][0], w8 = best.map(b => Math.exp((low - b[0]) / (1 + low))), sum = w8.reduce((a, b) => a + b);
      best.forEach((b, k) => { this.who[o * NEAR + k] = b[1]; this.much[o * NEAR + k] = w8[k] / sum }); o++;
    }
  }
  read(light) {
    const { who, much, v } = this;
    for (let i = 0, o = 0; o < v.length; o += 3) { let r = 0, g = 0, b = 0; for (let k = 0; k < NEAR; k++, i++) { const l = 3 * who[i], m = much[i]; r += light[l] * m; g += light[l + 1] * m; b += light[l + 2] * m } v[o] = r; v[o + 1] = g; v[o + 2] = b }
    return v;
  }
  /** Blow the points up to pixels. */
  draw(px, gain) {
    const { w, h, c, r, v } = this;
    for (let y = 0; y < h; y++) {
      const fy = Math.min(Math.max((y + .5) / h * r - .5, 0), r - 1), j = Math.min(fy | 0, r - 2), b = fy - j;
      for (let x = 0; x < w; x++) {
        const fx = Math.min(Math.max((x + .5) / w * c - .5, 0), c - 1), i = Math.min(fx | 0, c - 2), a = fx - i, p = 3 * (j * c + i), q = p + 3 * c, o = 3 * (y * w + x);
        for (let k = 0; k < 3; k++) px[o + k] = gain * ((v[p + k] * (1 - a) + v[p + 3 + k] * a) * (1 - b) + (v[q + k] * (1 - a) + v[q + 3 + k] * a) * b);
      }
    }
  }
}

// ---- the lid: every one of its lights, as a round lamp with a little glow. White only, so its picture is gray
class Lid {
  /** The part of the lid from light column u0 and row v0 on, `pitch` pixels from light to light. lights: [[u, v], ...] in the order of the frame. */
  constructor(lights, u0, v0, pitch, w, h) {
    this.w = w; this.h = h; this.n = []; this.v = null; const reach = Math.ceil(pitch * .62); this.dot = [];
    lights.forEach(([u, v], i) => { const x = (u - u0 + .5) * pitch, y = (v - v0 + .5) * pitch; if (x > -reach && x < w + reach && y > -reach && y < h + reach) this.n.push([i, x, y]) });
    this.reach = reach; this.pitch = pitch; this.v = new Float32Array(this.n.length);
    // the exact shape for every lamp is worked out once: which pixels it touches, and how much
    this.shape = this.n.map(([, x, y]) => { const s = []; for (let py = Math.max(0, Math.floor(y - reach)); py < Math.min(h, y + reach); py++) for (let qx = Math.max(0, Math.floor(x - reach)); qx < Math.min(w, x + reach); qx++) {
      const d = Math.hypot(qx + .5 - x, py + .5 - y) / pitch, m = Math.min(Math.max((.38 - d) * pitch + .5, 0), 1), glow = .22 * Math.max(0, 1 - d / .62); if (m > 0 || glow > .01) s.push(py * w + qx, Math.max(m, glow)) } return Float32Array.from(s) });
  }
  read(light) { this.n.forEach(([i], k) => this.v[k] = light[351 + i]); return this.v }
  draw(px, gain) {
    px.fill(0); this.shape.forEach((s, k) => { const v = Math.max(this.v[k] * gain, 14); for (let i = 0; i < s.length; i += 2) { const o = s[i], a = v * s[i + 1]; if (a > px[o]) px[o] = a } });
  }
}

/** A filled box on a w-wide picture. */
function box(px, w, x0, y0, x1, y1, c, a = 1) { for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) { const o = 3 * (y * w + x); for (let k = 0; k < 3; k++) px[o + k] = px[o + k] * (1 - a) + c[k] * a } }
/** Light from below in the color of a show, on top of the picture. It is a button, so it stays as bright as it is when the room gets dark. */
function footlight(px, w, h, c) { for (let y = 0; y < h; y++) { const a = .62 * (y / h) ** 2.2; for (let x = 0; x < w; x++) { const o = 3 * (y * w + x), m = a * (1 - .55 * Math.abs(2 * (x + .5) / w - 1) ** 2); for (let k = 0; k < 3; k++) px[o + k] += c[k] * m } } box(px, w, 0, h - 3, w, h, c) }
module.exports = { url, png, Field, Lid, box, footlight };
