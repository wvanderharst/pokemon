// The trained network in the page (rust/vgcbot_net.rs): its first look, and the search of vgcbot/secure.py over
// several helpers (worker.js), so that the page stays usable.
const Net = (() => {
  const OURS = 8, OTHER = 3, PULL = .02, DROP = .05, COUNTED = 8, LEADS = 12;
  let helpers = [], queue = [], count = 0, loading;

  // ---- the helpers
  function give(h) { const job = !h.job && queue.shift(); if (job) { h.job = job; h.send(job) } }
  function done(h, m) { const job = h.job; h.job = null; give(h); if (job) m.error ? job.bad(Error(m.error)) : job.ok(m.out) }
  const ask = (run, journal, op, ...args) => new Promise((ok, bad) => { queue.push({ n:++count, run, journal, op, args, ok, bad }); helpers.forEach(give) });
  function stop() { const old = queue; queue = []; old.forEach(j => j.bad(Error("stopped"))) }
  function helper(code, net) {
    return new Promise((ok, bad) => { const w = new Worker("worker.js"), h = { job:null, send:({ n, journal, op, args }) => w.postMessage({ n, journal, op, args }) };
      w.onerror = e => bad(Error(e.message || "no helper")); w.onmessage = ({ data }) => { if (data.ready) { w.onmessage = m => done(h, m.data); ok(h) } else bad(Error(data.error)) };
      w.postMessage({ code, net }) }) }
  async function here(code, net) {  // no helpers in this browser: on the page's own thread, with pauses
    await new Promise((ok, bad) => document.head.append(Object.assign(document.createElement("script"), { src:"worker.js", onload:ok, onerror:() => bad(Error("The page could not load the network.")) })));
    await start(code, net); const h = { job:null, send:job => setTimeout(() => { let m; try { m = { out:answer(job) } } catch (e) { m = { error:e.message } } done(h, m) }) }; return h }
  function load(progress = () => {}) { return loading ||= (async () => {
    const r = await fetch("net.b64.txt"); if (!r.ok) throw Error("The page could not load the network. Reload it.");
    const parts = [], size = 16.8e6; let got = 0; if (r.body) { const s = r.body.getReader(); for (let x; !(x = await s.read()).done;) { parts.push(x.value); got += x.value.length; progress(Math.min(.99, got / size)) } } else parts.push(await r.arrayBuffer());
    const bin = atob((await new Blob(parts).text()).trim()), net = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) net[i] = bin.charCodeAt(i);
    const code = Engine.code(), n = Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1));
    try { helpers.push(await helper(code, net)) } catch { helpers.push(await here(code, net)); return }
    // the others as they come: the first can start
    for (let i = 1; i < n; i++) helper(code, net).then(h => { helpers.push(h); give(h) }, () => {}) })().catch(e => { loading = null; throw e }) }

  // ---- small parts
  const sum = v => v.reduce((a, b) => a + b, 0), say = m => m.slots.map(x => x.label).filter(x => x != "Nothing").join(" + ") || "Nothing";
  // without hitting its own partner (but for the network's first choice, unless the battle is all but decided), and
  // without aiming at an empty place, which only repeats the move on the one that is there
  const decided = win => win > .9 || win < .1;
  const good = (list, win) => { const ok = list.filter((m, i) => m.slots.length == 2 && (!i && !decided(win) || !m.ownGoal) && !m.slots.some(x => x.label.includes(" on ?"))); return ok.length ? ok : list.filter(m => m.slots.length == 2) };
  function varied(list) {  // the likeliest, and enough in which either Pokémon does something else (vgcbot/punish.py)
    const keep = list.slice(0, OURS); for (const s of [0,1]) for (const m of list.slice(OURS)) { if (keep.filter(k => k.acts[s] != list[0].acts[s]).length >= OTHER) break; if (m.acts[s] != list[0].acts[s] && !keep.includes(m)) keep.push(m) } return keep }
  function solve(M, prior) {  // regret matching, the network's taste deciding between equals; M[ours][theirs]
    const top = Math.max(...prior), P = M.map((r, i) => r.map(v => v + PULL * prior[i] / top)), { x, y } = Engine.solve(P);
    return { x, y, cols:M[0].map((_, j) => sum(x.map((p, i) => p * M[i][j]))) } }
  // win chances for each of ours against each of theirs, in pieces over the helpers
  async function table(run, journal, ours, theirs, how, seed, tick) {
    const M = ours.map(() => Array(theirs.length).fill(null)), jobs = [];
    ours.forEach((o, i) => { for (let j = 0; j < theirs.length; j += 5) { const part = theirs.slice(j, j + 5); jobs.push(ask(run, journal, "cells", 0, o, part.join(";"), how, how == "dice" ? seed + 1000 * i + j : seed, "late").then(v => { v.forEach((x, k) => M[i][j + k] = x); tick(part.length) })) } });
    await Promise.all(jobs); return M }

  // ---- what the page asks. The first look: both sides' likeliest moves
  async function look(pos) {
    const journal = Engine.journal(pos), kinds = Engine.kinds(pos), t = performance.now();
    const sides = await Promise.all([0,1].map(s => kinds[s] == "wait" ? null : ask(0, journal, "think", s).then(d => ({ win:d.win, moves:good(d.moves, d.win).map(m => ({ ...m, slots:Engine.named(pos, s, m.slots) })) }))));
    const w = [sides[0] && sides[0].win, sides[1] && 1 - sides[1].win].filter(x => x !== null);
    return { pos, journal, kinds, sides, win:sum(w) / w.length, ms:performance.now() - t } }

  // The search: the opponent knows our mix and may do anything legal
  async function search(first, progress, only) {
    const { journal, sides } = first, t = performance.now(), run = ++count, mine = only ? only.map(a => sides[0].moves.find(m => m.acts.join() == a.join())).filter(Boolean) : varied(sides[0].moves), sure = decided(first.win), all = sides[1].moves, seed = 7;
    // their likeliest replies, and the likeliest one with every single action
    const near = all.slice(0, 10); for (const s of [0,1]) for (const a of new Set(all.map(m => m.acts[s]))) if (!near.some(m => m.acts[s] == a)) near.push(all.find(m => m.acts[s] == a));
    // nearly won or lost, the network finds all moves about equal: also look at the heuristic's attack, and let what
    // does best against their likely replies decide between equals, not its taste
    let plain; if (sure) { const h = Engine.simple(first.pos, 0), m = h && sides[0].moves.find(m => m.slots.every((x, k) => x.id == h[k].id)); if (m && !only && !mine.includes(m)) mine.push(m); plain = mine.indexOf(m) }
    const taste = () => { if (!sure) return mine.map(m => m.chance); const q = foes.map(m => m.chance + 1e-6), r = M.map(r => sum(r.map((v, j) => v * q[j])) / sum(q)), lo = Math.min(...r), d = Math.max(.01, Math.max(...r) - lo); return r.map((v, i) => .01 + (v - lo) / d + (i == plain ? .5 : 0)) };
    const rest = all.filter(m => !near.includes(m)); let tried = 0; const total = mine.length * near.length + 3 * rest.length + 1.5 * mine.length * COUNTED;
    const tick = n => { tried += n; progress(Math.min(.99, tried / total)) }, text = v => v.map(m => m.text);
    let foes = near, M = await table(run, journal, text(mine), text(near), "scan", seed, tick);
    const tidy = () => { const ok = foes.map((_, j) => M.some(r => r[j] !== null)); foes = foes.filter((_, j) => ok[j]); M = M.map(r => r.filter((_, j) => ok[j]));
      M.forEach(r => r.forEach((v, j) => { if (v === null) { const c = M.map(q => q[j]).filter(x => x !== null); r[j] = sum(c) / c.length } })) };
    tidy(); if (!foes.length) throw Error("The search could not play this position out.");
    // Until nothing changes: every other reply against what we would play (one that does better joins the table);
    // then the replies that matter once more, with the chances of a knockout counted.
    const checked = new Map(), exact = new Set(), seen = (m, i) => checked.get(m)?.get(i);  // reply -> our option -> win chance
    for (let round = 0; round < 12; round++) {
      const { x, y, cols } = solve(M, taste()), value = Math.min(...cols), play = x.map((p, i) => [p, i]).filter(p => p[0] >= DROP).map(p => p[1]), w = sum(play.map(i => x[i]));
      await Promise.all(play.map(async i => { const left = rest.filter(m => !foes.includes(m) && seen(m, i) === undefined); if (!left.length) return;
        const [r] = await table(run, journal, [mine[i].text], text(left), "scan", seed, tick); left.forEach((m, j) => { if (!checked.has(m)) checked.set(m, new Map()); checked.get(m).set(i, r[j]) }) }));
      const hurts = rest.filter(m => !foes.includes(m) && play.every(i => seen(m, i) != null)).map(m => [sum(play.map(i => x[i] * seen(m, i))) / w, m]).filter(p => p[0] < value - .005).sort((a, b) => a[0] - b[0]).slice(0, 6).map(p => p[1]);
      if (hurts.length) { const add = await table(run, journal, text(mine), text(hurts), "scan", seed, tick); foes = [...foes, ...hurts]; M = M.map((r, i) => [...r, ...add[i]]); tidy(); continue }
      const want = cols.map((v, j) => [v, j]).filter(([v, j]) => !exact.has(foes[j]) && (y[j] > .05 || v <= value + 1e-9)).sort((a, b) => a[0] - b[0]).slice(0, Math.min(4, COUNTED - exact.size)).map(p => p[1]);
      if (!want.length) break;
      const C = await table(run, journal, text(mine), want.map(j => foes[j].text), "count", seed, tick); want.forEach((j, k) => { exact.add(foes[j]); C.forEach((r, i) => { if (r[k] !== null) M[i][j] = r[k] }) }) }
    let { x, y, cols } = solve(M, taste()); x = x.map(p => p >= DROP ? p : 0); const w = sum(x); if (w) x = x.map(p => p / w); else x[M.map(r => Math.min(...r)).reduce((b, v, i, a) => v > a[b] ? i : b, 0)] = 1;
    const moves = mine.map((m, i) => ({ ...m, play:x[i], win:sum(M[i].map((v, j) => v * y[j])) })).sort((a, b) => b.play - a.play || b.win - a.win);
    const answers = foes.map((m, j) => ({ ...m, play:y[j] })).filter(m => m.play > .01).sort((a, b) => b.play - a.play);
    return { ours:mine, foes, M, moves, answers, win:Math.min(...M[0].map((_, j) => sum(x.map((p, i) => p * M[i][j])))), tried, replies:all.length, seconds:(performance.now() - t) / 1000 } }

  // Closed team sheets: `firsts` are looks at the same board with other sets for the opponent. We choose one mix without
  // knowing which it is, and the opponent, who knows, answers it in each (regret matching over all of them at once).
  async function unsure(firsts, progress) {
    const t = performance.now(), done = []; let ours;
    for (const f of firsts) { const d = await search(f, p => progress((done.length + p) / firsts.length), ours); ours ||= d.ours.map(m => m.acts); done.push(d) }
    const row = (d, a) => d.ours.findIndex(m => m.acts.join() == a.join()), acts = ours.filter(a => done.every(d => row(d, a) >= 0)), W = done.length, T = done.map(d => acts.map(a => d.M[row(d, a)]));
    const list = acts.map(a => done[0].ours[row(done[0], a)]), top = Math.max(...list.map(m => m.chance)), pull = list.map(m => PULL * m.chance / top);
    const mix = r => { const s = sum(r); return s > 0 ? r.map(v => v / s) : r.map(() => 1 / r.length) }, rx = acts.map(() => 0), ry = T.map(M => M[0].map(() => 0)), sx = acts.map(() => 0), sy = ry.map(r => r.map(() => 0));
    for (let n = 1; n <= 1000; n++) { const x = mix(rx), y = ry.map(mix), u = acts.map((_, i) => pull[i] + sum(T.map((M, w) => sum(M[i].map((v, j) => v * y[w][j])))) / W), v = sum(u.map((q, i) => q * x[i]));
      T.forEach((M, w) => { const c = y[w].map((_, j) => sum(x.map((p, i) => p * M[i][j]))), e = sum(c.map((q, j) => q * y[w][j])); c.forEach((q, j) => { ry[w][j] = Math.max(0, ry[w][j] + e - q); sy[w][j] += n * y[w][j] }) });
      u.forEach((q, i) => { rx[i] = Math.max(0, rx[i] + q - v); sx[i] += n * x[i] }) }
    let x = mix(sx).map(p => p >= DROP ? p : 0); x = sum(x) ? mix(x) : mix(sx); const y = sy.map(mix);
    const moves = list.map((m, i) => ({ ...m, play:x[i], win:sum(T.map((M, w) => sum(M[i].map((v, j) => v * y[w][j])))) / W })).sort((a, b) => b.play - a.play || b.win - a.win);
    const said = new Map(); done.forEach((d, w) => d.foes.forEach((m, j) => { const k = say(m), o = said.get(k); if (o) o.play += y[w][j] / W; else said.set(k, { ...m, play:y[w][j] / W, set:w }) }));
    return { moves, answers:[...said.values()].filter(m => m.play > .01).sort((a, b) => b.play - a.play), win:sum(T.map(M => Math.min(...M[0].map((_, j) => sum(x.map((p, i) => p * M[i][j])))))) / W, tried:sum(done.map(d => d.tried)), seconds:(performance.now() - t) / 1000 } }

  // Team preview: which four, and who leads
  async function lineups(d) {
    const g = Engine.preview(d), journal = Engine.journal(g); Engine.drop(g);
    const sides = await Promise.all([0,1].map(s => ask(0, journal, "lineups", s))); return { journal, sides:sides.map(x => x.list.map(l => ({ four:l.four, play:l.chance }))), win:(sides[0].win + 1 - sides[1].win) / 2 } }
  async function leads(first, progress) {
    const t = performance.now(), run = ++count, text = l => "team " + l.four.map(i => i + 1).join(", "), top = first.sides.map(l => l.slice(0, LEADS)); let n = 0;
    const M = await table(run, first.journal, top[0].map(text), top[1].map(text), "dice", 7, k => progress(Math.min(.99, (n += k) / (top[0].length * top[1].length))));
    M.forEach(r => { const c = r.filter(v => v !== null), m = sum(c) / c.length; r.forEach((v, j) => { if (v === null) r[j] = m }) });
    const { x, y, us, them } = Engine.solve(M), best = [[x, us], [y, them]];
    return { sides:top.map((l, s) => l.map((c, i) => ({ four:c.four, play:best[s][0][i], win:best[s][1][i] })).sort((a, b) => b.play - a.play || b.win - a.win)), seconds:(performance.now() - t) / 1000 } }
  return { load, look, search, unsure, lineups, leads, stop, say, helpers:() => helpers.length } })();
