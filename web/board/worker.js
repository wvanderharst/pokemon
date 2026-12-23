// One of the network's helpers: a second copy of the engine, with the network, off the page's own thread.
// A battle comes as the calls that made it (engine.js: journal); each copy of the engine then has the same one.
let wasm, kept = "", game = 0;
const put = b => { const p = wasm.room(b.length); new Uint8Array(wasm.memory.buffer, p, b.length).set(b); return p };
function call(...a) {
  const b = new TextEncoder().encode(a.join("\t")), r = wasm.call(put(b), b.length), n = new DataView(wasm.memory.buffer).getUint32(r, true);
  const out = new TextDecoder().decode(new Uint8Array(wasm.memory.buffer, r + 4, n)); if (out[0] == "!") throw Error(out.slice(1)); return out }
function battle(journal) {
  const key = JSON.stringify(journal); if (key == kept) return game;
  if (game) call("drop", game); kept = ""; game = 0;
  for (const [op, ...a] of journal) {
    if (op == "new") game = +call(op, ...a);
    else if (op == "fork") { const old = game; game = +call(op, old, ...a); call("drop", old) }
    else try { call(op, game, ...a) } catch (e) { if (e instanceof WebAssembly.RuntimeError) throw e } }  // a choice the engine refused then too
  kept = key; return game }
async function start(code, net) {
  wasm = (await WebAssembly.instantiate(code, {})).instance.exports; const b = new Uint8Array(net);
  if (!wasm.brain(put(b), b.length)) throw Error("The network's file can't be read.") }
const answer = ({ journal, op, args }) => JSON.parse(call(op, battle(journal), ...args));
if (typeof WorkerGlobalScope != "undefined") onmessage = async ({ data }) => {
  try { if (data.code) { await start(data.code, data.net); postMessage({ ready:true }) } else postMessage({ n:data.n, out:answer(data) }) }
  catch (e) { postMessage({ n:data.n, error:e.message || String(e) }) } };
