// Python lives in here, away from the page, so the picture never waits for it.
const PY = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
let py, api = {}, busy = false;
const say = (k, more = {}, move = []) => postMessage({ k, ...more }, move);
async function boot(zip) {
  say("step", { text: "Python" });
  const { loadPyodide } = await import(PY + "pyodide.mjs");
  py = await loadPyodide({ indexURL: PY });
  say("step", { text: "math" });
  await py.loadPackage(["numpy", "pillow"], { messageCallback() {} });
  say("step", { text: "the shows" });
  py.FS.mkdir("/app"); py.FS.chdir("/app");
  await py.unpackArchive(zip, "zip", { extractDir: "/app" });
  py.FS.mkdirTree("/app/films");
  py.runPython("import sys; sys.path.insert(0, '/app'); import shim");
  const m = py.pyimport("shim");
  for (const n of ["frame", "tell", "hear", "says", "struck"]) api[n] = m[n];
  say("ready");
}
function frame(m) {
  if (m.set) api.tell(JSON.stringify(m.set));
  for (const s of m.sound || []) { const a = py.toPy(s); api.hear(a); a.destroy(); }
  const t = performance.now(), hits = py.toPy(m.hits || []), held = py.toPy(m.held || []);
  const out = api.frame(m.dt, hits, held, m.x ?? -1, m.y ?? -1), raw = out.toJs();
  out.destroy(); hits.destroy(); held.destroy();
  const cost = performance.now() - t;
  say("frame", { raw, cost, says: m.ask ? api.says() : undefined, hits: JSON.parse(api.struck()) }, [raw.buffer]);
}
onmessage = async e => {
  const m = e.data;
  try {
    if (m.k === "boot") await boot(m.zip);
    else if (m.k === "film") { py.FS.writeFile(`/app/films/${m.name}.npz`, new Uint8Array(m.data)); say("film", { name: m.name }); }
    else if (m.k === "frame") frame(m);
  } catch (err) { say("error", { text: String(err.message || err).slice(-700), n: m.n }); }
};
