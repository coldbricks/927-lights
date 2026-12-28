'use strict';
// A small WebSocket client for programs on this PC. The plugin needs two of them, and no package has to be installed.
const net = require('net'), crypto = require('crypto');

class Socket {
  /** on: {open(), text(string), data(Buffer), close()}. close() comes once, whatever happened. */
  constructor(port, path, on) {
    this.on = on; this.rest = Buffer.alloc(0); this.parts = []; this.ready = false; this.done = false;
    this.s = net.connect(port, '127.0.0.1', () => this.s.write(`GET ${path} HTTP/1.1\r\nHost: 127.0.0.1:${port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ${crypto.randomBytes(16).toString('base64')}\r\nSec-WebSocket-Version: 13\r\n\r\n`));
    this.s.setNoDelay(true); this.s.on('data', b => this.take(b)); this.s.on('error', () => {}); this.s.on('close', () => this.end());
  }
  get waiting() { return this.s.writableLength; }                    // bytes the other side did not read yet
  end() { if (this.done) return; this.done = true; this.s.destroy(); this.on.close?.(); }
  take(b) {
    this.rest = this.rest.length ? Buffer.concat([this.rest, b]) : b;
    if (!this.ready) {
      const at = this.rest.indexOf('\r\n\r\n'); if (at < 0) return;
      if (!/^HTTP\/1\.1 101/.test(this.rest.toString('latin1', 0, 20))) return this.end();
      this.rest = this.rest.subarray(at + 4); this.ready = true; this.on.open?.();
    }
    for (;;) {
      const r = this.rest; if (r.length < 2) return;
      let n = r[1] & 127, at = 2; if (n === 126) { if (r.length < 4) return; n = r.readUInt16BE(2); at = 4 } else if (n === 127) { if (r.length < 10) return; n = Number(r.readBigUInt64BE(2)); at = 10 }
      if (r.length < at + n) return;
      const body = r.subarray(at, at + n), code = r[0] & 15; this.rest = r.subarray(at + n);
      if (code === 8) return this.end();
      if (code === 9) { this.frame(10, body); continue }
      if (code === 10) continue;
      if (code) this.kind = code; this.parts.push(body); if (!(r[0] & 128)) continue;
      const whole = this.parts.length > 1 ? Buffer.concat(this.parts) : this.parts[0]; this.parts = [];
      if (this.kind === 1) this.on.text?.(whole.toString()); else this.on.data?.(whole);
    }
  }
  frame(code, data) {
    if (this.done || !this.ready) return; const n = data.length, long = n > 65535 ? 10 : n > 125 ? 4 : 2, b = Buffer.allocUnsafe(long + 4 + n); b[0] = 128 | code;
    if (long === 2) b[1] = 128 | n; else if (long === 4) { b[1] = 254; b.writeUInt16BE(n, 2) } else { b[1] = 255; b.writeBigUInt64BE(BigInt(n), 2) }
    const mask = crypto.randomBytes(4); mask.copy(b, long); for (let i = 0; i < n; i++) b[long + 4 + i] = data[i] ^ mask[i & 3]; this.s.write(b);
  }
  send(what) { this.frame(1, Buffer.from(JSON.stringify(what))) }
}
module.exports = Socket;
