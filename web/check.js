// For tests/test_web_net.py: node web/check.js <network file> <battles.json>: replays each battle in the web
// board's engine and prints what its network says at the asked points, and how long it took.
const fs = require("fs"), path = require("path");
const [net, file] = process.argv.slice(2), here = path.join(__dirname, "board", "engine.wasm.txt");
WebAssembly.instantiate(Buffer.from(fs.readFileSync(here, "utf8"), "base64"), {}).then(({ instance:{ exports:w } }) => {
  const put = b => { const p = w.room(b.length); new Uint8Array(w.memory.buffer, p, b.length).set(b); return p };
  const call = (...a) => { const b = Buffer.from(a.join("\t")), r = w.call(put(b), b.length), n = new DataView(w.memory.buffer).getUint32(r, true), o = Buffer.from(new Uint8Array(w.memory.buffer, r + 4, n)).toString(); if (o[0] == "!") throw Error(a[0] + ": " + o); return o };
  const b = fs.readFileSync(net); if (!w.brain(put(b), b.length)) throw Error("the network file can't be read");
  const out = []; let ms = 0;
  for (const g of JSON.parse(fs.readFileSync(file))) { const id = call("new", ...g.teams, g.seed);
    for (const s of g.steps) { if (s[0] == "submit") call("submit", id, s[1], s[2]); else { const t = performance.now(); out.push(JSON.parse(call(s[0], id, ...s.slice(1)))); ms += performance.now() - t } } }
  console.log(JSON.stringify({ out, ms }));
});
