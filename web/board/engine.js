// The analysis board's program, in the page: pikapro (Rust, as WebAssembly) and its port of poke-env's
// SimpleHeuristicsPlayer. The same as vgcbot/board.py; the network is in net.js.
const Engine = (() => {
  const STAGES = ["atk","def","spa","spd","spe","accuracy","evasion"], SIDE = ["tailwind","reflect","lightscreen","auroraveil"];
  const LASTS = { weather:5, terrain:5, trickroom:5, tailwind:4, reflect:5, lightscreen:5, auroraveil:5 }, LONGER = { ...LASTS, weather:8, terrain:8, reflect:8, lightscreen:8, auroraveil:8 };
  const SIX = v => Array(6).fill(v), rnd = () => Math.floor(Math.random() * 2 ** 31);
  let wasm, program, broken = false; const journals = new Map(), READS = new Set(["team","info","options","request","log","heuristic","playouts","leads"]);  // game -> the calls that made it
  const hidden = new Map();  // game -> the opponent's Pokémon that are only a guess

  function call(...a) {
    if (broken) throw Error("The engine stopped. Reload the page.");
    const bytes = new TextEncoder().encode(a.join("\t"));
    try {
      const p = wasm.room(bytes.length); new Uint8Array(wasm.memory.buffer, p, bytes.length).set(bytes);
      const r = wasm.call(p, bytes.length), n = new DataView(wasm.memory.buffer).getUint32(r, true);
      const out = new TextDecoder().decode(new Uint8Array(wasm.memory.buffer, r + 4, n));
      if (out[0] == "!") throw Error(out.slice(1));
      if (a[0] == "new") journals.set(+out, [a]); else if (a[0] == "fork") journals.set(+out, [...journals.get(+a[1]), ["fork", a[2]]]); else if (a[0] == "drop") journals.delete(+a[1]); else if (!READS.has(a[0])) journals.get(+a[1]).push([a[0], ...a.slice(2)]);
      return out;
    } catch (e) { if (e instanceof WebAssembly.RuntimeError) { broken = true; throw Error("The engine stopped on this position. Reload the page.") } throw e } }
  const json = (...a) => JSON.parse(call(...a)), info = g => json("info", g);

  // ---- teams
  function team(text) {
    text = text.replace(/\ufeff/g, "").split(/\r?\n/).map(x => x.trimEnd()).join("\n").trim(); let note = "";
    if (/^(https?:\/\/|<<)/.test(text)) throw Error("This page can't open links. Open it yourself, copy the team's text and paste that.");
    if (!text) throw Error("There is no team here.");
    if (text.includes("|") && !text.includes("\n")) text = text.replace(/^gen\d[a-z0-9]*\][^|\]]*\|/, "");
    else {
      if ((text.match(/^===.*===$/gm) || []).length > 1) throw Error("There is more than one team here; paste one at a time.");
      text = text.replace(/^===.*===$/gm, "").replace(/^IVs:.*\n?/gm, "").trim();
      if (/^EVs:.*\b(3[3-9]|[4-9]\d|\d{3})\b/m.test(text)) {
        text = text.replace(/^EVs:.*$/gm, l => l.replace(/\d+/g, x => Math.floor((+x + 4) / 8))); note = "This team was written with old EVs; I turned them into Champions stat points (252 is 32)." }
      else if (!/^(EVs|SPs):/m.test(text)) note = "This team has no stat points, so turns count it as having none." }
    let t; try { t = json("team", text) } catch (e) { throw Error("I can't use this team: " + e.message.replace(/^team: /, "")) }
    if (t.mons.length < 4) throw Error("A team needs at least four Pokémon."); return { ...t, note } }

  // ---- a battle that shows a board: a short quiet history, then everything set (vgcbot/board.py: build)
  const mon = (S, i) => ({ hp:100, status:"", boosts:{}, item:true, ...(S.mons[i] || {}) });
  function script(S, later) {
    const gone = S.bench.filter(i => mon(S, i).hp == 0), back = S.bench.filter(i => mon(S, i).hp > 0 && (mon(S, i).seen || mon(S, i).mega)), seq = [[],[]], empty = S.active.indexOf(null);
    if (empty >= 0) seq[empty].push(gone.pop());
    const first = empty < 0 ? 0 : 1 - empty, key = k => (S.active[k] !== null && mon(S, S.active[k]).fresh ? 0 : 2) + (k == first ? 0 : 1), order = [0,1].sort((a, b) => key(a) - key(b));
    [...gone, ...back].forEach((i, n) => seq[order[n % 2]].push(i)); if (empty >= 0 && seq[empty].length > 1) seq[empty].reverse();
    let ready = 1; const plans = [0,1].map(k => { let t = 1; const plan = {};
      for (const i of seq[k]) { if (mon(S, i).mega) plan[t++] = ["mega", i]; plan[t++] = [mon(S, i).hp == 0 ? "faint" : "switch", i] }
      const a = S.active[k]; if (a !== null && mon(S, a).mega) plan[t++] = ["mega", a]; else if (a !== null && later && !mon(S, a).fresh) t++;
      ready = Math.max(ready, t); return plan });
    return { seq, plans, ready } }
  function check(d) {
    d.sides.forEach((S, s) => { const who = s ? "The opponent" : "You", out = S.active.filter(i => i !== null), all = [...out, ...S.bench];
      if (!out.length) throw Error(`${who}: put two Pokémon on the field first.`);
      if (all.length > 4) throw Error(`${who} can have at most four Pokémon in a battle.`);
      if (out.length == 1 && !S.bench.some(i => mon(S, i).hp == 0)) throw Error(`${who}: put a second Pokémon on the field, or set the one that fainted to 0% HP.`);
      if (!s && all.length < 4) throw Error("Your side needs all four Pokémon you brought. Mark the ones that fainted with 0% HP.");
      if (all.filter(i => mon(S, i).mega).length > 1) throw Error(`${who} can Mega Evolve only once.`);
      if (d.turn > 1 && out.filter(i => mon(S, i).fresh).length > S.bench.filter(i => mon(S, i).hp == 0 || mon(S, i).seen).length) throw Error(`${who}: a Pokémon just came in, but nobody on the bench has left the field. Mark the one it came in for as seen or fainted.`);
      for (const i of out) { const m = mon(S, i); if (m.fresh && m.mega) throw Error(`${S.names[i]} can't be both Mega Evolved and just in on this board; leave out one.`);
        if (m.encore && m.disable && m.encore[0] == m.disable[0]) throw Error(`${S.names[i]} can't have the same move encored and disabled.`) }
      if (out.length == 1 && all.length == 4 && S.bench.some(i => mon(S, i).hp > 0)) throw Error(`${who}: someone on the bench would have taken the empty place.`) }) }
  const setTimed = (g, d, [k, s], n) => k == "weather" || k == "terrain" ? call(k, g, n ? d[k][0] : "", n) : k == "trickroom" ? call(k, g, n) : call("condition", g, s, k, n);
  const show = (g, st, S, s, i) => { const m = mon(S, i), q = st.sides[s].team.find(x => x.id == i); if (!q || !q.hp) return;
    call("show", g, s, i, Math.max(1, Math.round(m.hp / 100 * q.max)), m.status, STAGES.map(k => m.boosts[k] || 0), m.item ? q.item ? "-" : "own" : "") };
  function submit(g, s, per) {
    let tries = 0; for (const a of per[0]) for (const b of per[1]) { if (tries++ > 400) break; try { call("submit", g, s, a + ", " + b); return } catch (e) { if (broken) throw e } }
    throw Error("I can't get to this position in a battle (does it hold its Mega Stone?).") }
  function build(d, begin) {
    const names = d.sides.map(S => S.names), g = +call("new", d.sides[0].team, d.sides[1].team, rnd()), S = d.sides;
    const later = d.turn > 1 || S.some(x => x.bench.some(i => mon(x, i).hp == 0 || mon(x, i).seen)), plan = S.map(x => script(x, later));
    const timed = [["weather",null],["terrain",null],["trickroom",null],...[0,1].flatMap(s => SIDE.map(c => [c, s]))].map(k => {
      const left = k[1] !== null ? S[k[1]].conditions[k[0]] || 0 : k[0] == "trickroom" ? d.trickroom : d[k[0]][0] ? d[k[0]][1] : 0; return { k, left, n:left > LASTS[k[0]] ? LONGER[k[0]] : LASTS[k[0]] } });
    const turn = Math.max(d.turn, ...plan.map(p => p.ready), ...timed.filter(x => x.left).map(x => 1 + x.n - x.left));
    S.forEach((x, s) => { const { seq, plans } = plan[s];
      for (const k of [0,1]) { const a = x.active[k], ts = Object.keys(plans[k]).map(Number); if (a !== null && mon(x, a).mega || !ts.length) continue;
        if (a === null || mon(x, a).fresh) { const l = Math.max(...ts), v = plans[k][l]; delete plans[k][l]; plans[k][turn - 1] = v } }
      const lead = [0,1].map(k => seq[k].length ? seq[k][0] : x.active[k]), order = [...lead, ...[...x.active, ...x.bench].filter(i => i !== null && !lead.includes(i))];
      const rest = names[s].map((_, i) => i).filter(i => !order.includes(i)).sort(() => Math.random() - .5);
      call("submit", g, s, "team " + [...order, ...rest].slice(0, 4).map(i => i + 1).join(", ")) });
    if (begin) return g;
    const start = t => timed.forEach(x => { if (x.left && turn - (x.n - x.left) == t) setTimed(g, d, x.k, x.n) });
    const next = (act, seq, final) => !act || act[0] == "mega" ? null : seq[seq.indexOf(act[1]) + 1] ?? final;
    for (let t = 1; t < turn; t++) {
      start(t); call("quiet", g, 1); let st = info(g); const doom = [SIX(0), SIX(0)], acts = [SIX(255), SIX(255)], now = [0,1].map(s => [0,1].map(k => plan[s].plans[k][t]));
      const place = (s, i) => info(g).sides[s].team.findIndex(x => x.id == i) + 1;
      for (const s of [0,1]) {
        st.sides[s].active.forEach((i, k) => { if (i === null) return; const act = now[s][k], m = mon(S[s], i);
          if (t == turn - 1 && S[s].active.includes(i) && m.last !== null && m.last !== undefined && m.last !== "") acts[s][i] = +m.last + 1;
          if (act && act[0] == "faint") { doom[s][i] = 1; if (!m.item) call("show", g, s, i, "", "-", "", "") }
          else if (act && act[0] == "switch") show(g, st, S[s], s, i); else call("show", g, s, i, 60000, "", "", "-") });
        call("doom", g, doom.flat()); call("act", g, acts.flat()); const req = json("request", g, s);
        submit(g, s, [0,1].map(k => { const act = now[s][k]; if (st.sides[s].active[k] === null) return ["pass"];
          if (act && act[0] == "switch") return ["switch " + place(s, next(act, plan[s].seq[k], S[s].active[k]))];
          return req.active[k].moves.flatMap((_, j) => ["", " 1", " 2", " -1", " -2"].map(to => "move " + (j + 1) + to + (act && act[0] == "mega" ? " mega" : ""))) })) }
      for (let r = 0; r < 4; r++) { st = info(g); const asked = st.over ? [] : [0,1].filter(s => st.sides[s].kind == "force_switch"); if (!asked.length) break;
        for (const s of asked) { const need = json("request", g, s).forceSwitch || [];
          submit(g, s, [0,1].map(k => { const i = need[k] ? next(now[s][k], plan[s].seq[k], S[s].active[k]) : null; return [i === null ? "pass" : "switch " + place(s, i)] })) } }
      call("quiet", g, 0); st = info(g); if (st.over || st.turn != t + 1) throw Error("I can't get to this position in a battle.") }
    start(turn); timed.forEach(x => setTimed(g, d, x.k, x.left)); const st = info(g);
    S.forEach((x, s) => { [...x.active.filter(i => i !== null), ...x.bench].forEach(i => show(g, st, x, s, i));
      x.active.filter(i => i !== null).forEach(i => { const m = mon(x, i); if (m.encore) call("volatile", g, s, i, "encore", m.encore[1], m.encore[0]); if (m.disable) call("volatile", g, s, i, "disable", m.disable[1], m.disable[0]); if (m.perish) call("volatile", g, s, i, "perishsong", m.perish, "") }) });
    return g }

  // ---- what the page asks
  function shown(g, extra = {}) {
    const st = info(g), hid = hidden.get(g) || [], kinds = st.sides.map(x => x.kind), names = teams.get(g);
    const options = [0,1].map(s => { if (st.over || kinds[s] == "wait") return null; const o = json("options", g, s);
      if (s == 1 && hid.length) o.forEach((l, k) => { if (!l.some(x => x.id.startsWith("switch"))) return; const base = l.filter(x => !x.id.startsWith("switch") || !hid.includes(st.sides[1].team[+x.id.slice(7) - 1].id));
        const on = st.sides[1].active[k], from = on === null ? "" : st.sides[1].team.find(x => x.id == on).name; const known = st.sides[1].team.map(x => x.id).filter(i => !hid.includes(i));
        names[1].forEach((x, i) => { if (!known.includes(i)) base.push({ id:"bring " + i, label:from ? `${from} switches to ${x}` : `${x} comes in` }) }); o[k] = base }); return o });
    const board = { turn:st.turn, weather:st.weather, terrain:st.terrain, trickroom:st.trickroom, sides:st.sides.map((x, s) => ({ active:x.active, conditions:x.conditions, mons:Object.fromEntries(x.team.filter(q => s == 0 || !hid.includes(q.id)).map(q => { const on = x.active.includes(q.id);
      return [q.id, { hp:Math.round(1000 * q.hp / q.max) / 10 || (q.hp ? .1 : 0), mega:q.name.includes("-Mega"), status:q.hp ? q.status : "", boosts:on ? Object.fromEntries(Object.entries(q.boosts).filter(e => e[1])) : {}, item:q.item, seen:on || q.turns > 0 || (was.get(g)?.[s] || []).includes(q.id), fresh:on && q.turns == 1 && st.turn > 1, last:on && q.turns > 1 ? q.last : null, encore:on ? q.encore : null, disable:on ? q.disable : null, perish:on ? q.perish : 0 }] })) })) };
    return { pos:g, kind:st.over ? "over" : kinds.includes("move") ? "move" : "replace", winner:st.winner, options, board, ...extra } }
  const teams = new Map(), was = new Map();  // game -> names; game -> per side who has been on the field
  function options(d) {
    if (d.pos != null) return shown(d.pos); check(d); if (d.begin && d.turn != 1) throw Error("A battle begins on turn 1.");
    const g = build(d, d.begin), st = info(g), known = [...d.sides[1].active, ...d.sides[1].bench]; teams.set(g, d.sides.map(S => S.names));
    hidden.set(g, st.sides[1].team.map(x => x.id).filter(i => !known.includes(i))); was.set(g, d.sides.map(S => [...S.active, ...S.bench.filter(i => mon(S, i).seen || mon(S, i).hp == 0)]));
    return shown(g, { log:d.begin ? tell(json("log", g, 0)) : [] }) }
  function play({ pos, choices }) {
    const st = info(pos), g = +call("fork", pos, rnd()); let hid = [...hidden.get(pos)]; teams.set(g, teams.get(pos)); was.set(g, was.get(pos).map((x, s) => [...new Set([...x, ...st.sides[s].active])]));
    try {
      const acts = [0,1].map(s => { if (st.sides[s].kind == "wait") return null; const c = choices[s].map(String); if (c.some(x => !x)) throw Error(`Choose what ${s ? "the opponent does" : "you do"} with both Pokémon.`); return c });
      if (acts[1]) { const want = acts[1].filter(x => x.startsWith("bring")).map(x => +x.slice(6));
        for (const i of want) { const out = hid.includes(i) ? i : hid.find(h => !want.includes(h)); if (out === undefined || out != i && call("swap", g, 1, out, i) != "true") throw Error("The opponent already showed the four Pokémon it brought."); hid = hid.filter(h => h != out) }
        const at = info(g).sides[1].team; acts[1] = acts[1].map(x => x.startsWith("bring") ? "switch " + (at.findIndex(q => q.id == +x.slice(6)) + 1) : x) }
      call("average", g, 1);
      acts.forEach((c, s) => { if (c) try { call("submit", g, s, c.join(", ")) } catch (e) { if (broken) throw e; throw Error(`${s ? "The opponent" : "You"} can't do these two things together.`) } });
      call("average", g, 0); hidden.set(g, hid); return shown(g, { log:tell(json("log", g, st.events)) });
    } catch (e) { if (!broken) call("drop", g); throw e } }
  // a slot's actions as the page has them: an opponent's Pokémon that is only a guess is "brought"
  function named(pos, s, slots) { const team = s == 1 && hidden.get(pos).length ? info(pos).sides[1].team : null;
    return slots.map(x => { if (team && x.id.startsWith("switch")) { const id = team[+x.id.slice(7) - 1].id; if (hidden.get(pos).includes(id)) return { ...x, id:"bring " + id } } return x }) }
  // the heuristic's own choice for one side: its two actions, or null if it could not say
  function simple(pos, s) { try { return named(pos, s, json("heuristic", pos, s, 1)) } catch { return null } }
  // the heuristic's choice for both sides, and how often you win when both go on like that
  function advise({ pos }) {
    const st = info(pos), t = performance.now(), sides = [0,1].map(s => { if (st.over || st.sides[s].kind == "wait") return null;
      return json("heuristic", pos, s, 1); }).map((x, s) => x && named(pos, s, x));
    let n = 0, won = 0; while (n < 1000 && performance.now() - t < 1200) { won += 20 * +call("playouts", pos, 20, rnd(), hidden.get(pos)); n += 20 }
    return { sides, win:won / n, games:n } }

  // Which four to bring, and who leads: every choice of ours against every choice of theirs, then more games between
  // the better ones. How often to play each is the solution of that table (regret matching): what can't be exploited.
  function solve(M) {  // M[i][j]: our win chance; -> both sides' mix, and each choice's win chance against the other's
    const a = M.length, b = M[0].length, ra = Array(a).fill(0), rb = Array(b).fill(0), sa = Array(a).fill(0), sb = Array(b).fill(0), norm = r => { const t = r.reduce((x, y) => x + y, 0); return t ? r.map(x => x / t) : r.map(() => 1 / r.length) };
    const rows = y => M.map(r => r.reduce((t, v, j) => t + v * y[j], 0)), cols = x => M[0].map((_, j) => M.reduce((t, r, i) => t + r[j] * x[i], 0)), dot = (x, y) => x.reduce((t, v, i) => t + v * y[i], 0);
    for (let t = 1; t <= 1500; t++) { const x = norm(ra), u = cols(x); let v = dot(rb, u) / (rb.reduce((p, q) => p + q, 0) || 1); if (!rb.some(Boolean)) v = dot(norm(rb), u);
      const y = norm(rb); for (let j = 0; j < b; j++) { sb[j] += t * y[j]; rb[j] = Math.max(0, rb[j] + v - u[j]) }
      const w = rows(norm(rb)), z = dot(x, w); for (let i = 0; i < a; i++) { sa[i] += t * x[i]; ra[i] = Math.max(0, ra[i] + w[i] - z) } }
    const x = norm(sa), y = norm(sb); return { x, y, us:rows(y), them:cols(x).map(v => 1 - v) } }
  async function leads(d, progress) {
    const g = +call("new", d.sides[0].team, d.sides[1].team, rnd()), t0 = performance.now(); let games = 0, last = t0, best;
    let top = d.sides.map(S => { const two = list => list.flatMap((a, i) => list.slice(i + 1).map(b => [a, b])), ids = S.names.map((_, i) => i);
      return two(ids).flatMap(l => two(ids.filter(i => !l.includes(i))).map(b => ({ four:[...l, ...b] }))) });
    const key = x => x.four.map(i => i + 1).join(", "), rounds = [[90, 2], [30, 14], [12, 120]], total = rounds.reduce((t, [k, n]) => t + k * k * n, 0);
    try { for (const [keep, each] of rounds) {
        top = top.map(l => l.slice(0, keep)); const M = [], foes = top[1].map(key).join(";");
        for (const x of top[0]) { M.push(json("leads", g, key(x), foes, each, rnd()).map(w => w / each)); games += each * top[1].length;
          if (performance.now() - last > 60) { progress(Math.min(.99, games / total)); await new Promise(r => setTimeout(r)); last = performance.now() } }
        const { x, y, us, them } = solve(M); best = [[x, us], [y, them]];
        top = top.map((l, s) => l.map((c, i) => ({ four:c.four, play:best[s][0][i], win:best[s][1][i] })).sort((p, q) => q.win + q.play / 4 - p.win - p.play / 4)) }
    } finally { if (!broken) call("drop", g) }
    return { games, seconds:(performance.now() - t0) / 1000, sides:top.map(l => l.sort((p, q) => q.play - p.play || q.win - p.win)) } }

  // ---- what happened, in words (vgcbot/board.py: tell)
  const STATS = { atk:"Attack", def:"Defense", spa:"Sp. Atk", spd:"Sp. Def", spe:"Speed", accuracy:"accuracy", evasion:"evasion" }, SAID = { brn:"burned", par:"paralysed", psn:"poisoned", tox:"badly poisoned", slp:"asleep", frz:"frozen" }, SKY = { RainDance:"rain", SunnyDay:"sun", Sandstorm:"a sandstorm", Snow:"snow", Snowscape:"snow" };
  function tell(lines) {
    const out = [], extra = {}, who = x => (x.startsWith("p1") ? "Your " : "Their ") + x.split(": ").slice(1).join(": "), low = x => { const w = who(x); return w[0].toLowerCase() + w.slice(1) }, eff = x => x.split(": ").pop();
    const hp = x => { const [a, b] = x.split(" ")[0].split("/"); return b ? Math.max(1, Math.round(100 * a / b)) + "%" : "0%" };
    for (const line of lines) { const p = line.split("|").slice(1); if (p.length < 2) continue; const [t, a] = p, src = p.slice(2).filter(x => x.startsWith("[from] ")).map(x => eff(x.slice(7)))[0] || "", by = src ? ` (${src})` : "", say = x => out.push(x);
      if (t == "move") say(`${who(a)} used ${p[2]}${/^p/.test(p[3] || "") && p[3] != a ? " on " + low(p[3]) : ""}.`);
      else if (t == "switch" || t == "drag") say(`${who(a)} came in (${hp(p[3])}).`);
      else if (t == "-mega") say(`${who(a)} Mega Evolved.`);
      else if (t == "cant") say(`${who(a)} could not move (${p[2] == "flinch" ? "flinched" : SAID[p[2]] || eff(p[2])}).`);
      else if (t == "-supereffective" || t == "-resisted" || t == "-crit") (extra[a] ||= []).push({ "-supereffective":"super effective", "-resisted":"not very effective", "-crit":"critical hit" }[t]);
      else if (t == "-damage" || t == "-heal" || t == "-sethp") { const notes = [...(extra[a] || []), ...(src ? [src] : [])]; delete extra[a]; say(`${who(a)} ${t == "-damage" ? "went" : "healed"} to ${hp(p[2])}${notes.length ? ` (${notes.join(", ")})` : ""}.`) }
      else if (t == "faint") say(`${who(a)} fainted.`);
      else if ((t == "-boost" || t == "-unboost") && p[3] != "0") say(`${who(a)}: ${STATS[p[2]] || p[2]} ${t == "-boost" ? "+" : "-"}${p[3]}${by}.`);
      else if (t == "-setboost") say(`${who(a)}: ${STATS[p[2]] || p[2]} is now ${p[3]}${by}.`);
      else if (t == "-status" || t == "-curestatus") say(`${who(a)} is ${t == "-curestatus" ? "no longer " : ""}${SAID[p[2]] || p[2]}${by}.`);
      else if (t == "-weather") { if (!p.includes("[upkeep]")) say(a == "none" ? "The weather cleared." : `The weather is now ${SKY[a] || a}${by}.`) }
      else if (t == "-fieldstart" || t == "-fieldend") say(`${eff(a)} ${t == "-fieldend" ? "ended" : "started"}.`);
      else if (t == "-sidestart" || t == "-sideend") say(`${eff(p[2])} ${t == "-sidestart" ? "started" : "ended"} on ${a.startsWith("p1") ? "your" : "their"} side.`);
      else if (t == "-start") { if (!p[2].startsWith("perish")) say(`${who(a)}: ${eff(p[2])}${p[3] && p[3][0] != "[" ? ` (${p[3]})` : ""} started.`); else if (!p.includes("[silent]")) say(`${who(a)}: Perish count ${p[2].slice(6)}.`) }
      else if (t == "-end") say(`${who(a)}: ${eff(p[2])} ended.`);
      else if (t == "-singleturn" || t == "-activate" && a[0] == "p" && p.length > 2) say(`${who(a)}: ${eff(p[2])}.`);
      else if (t == "-ability") say(`${who(a)}'s ${p[2]}.`);
      else if (t == "-item") say(`${who(a)}'s item: ${p[2]}${by}.`);
      else if (t == "-enditem") say(`${who(a)} no longer has its ${p[2]}${by}.`);
      else if (t == "-prepare") say(`${who(a)} is charging ${p[2]}.`);
      else if (t == "-immune") say(`${who(a)} is immune${by}.`);
      else if (t == "-miss") say(`${who(a)} missed.`);
      else if (t == "-fail") say(out.length && out.at(-1).includes(" used ") ? "But it failed." : `It failed on ${low(a)}.`) }
    return out }

  async function load(base = "") {
    const get = async f => { const r = await fetch(base + f); if (!r.ok) throw Error("The page could not load its engine. Reload it."); return r.text() };
    const [code, pool] = await Promise.all([get("engine.wasm.txt"), get("teams.json")]);
    const bin = Uint8Array.from(atob(code.trim()), c => c.charCodeAt(0)); program = bin; wasm = (await WebAssembly.instantiate(bin, {})).instance.exports;
    const list = JSON.parse(pool); Engine.sample = () => team(list[Math.floor(Math.random() * list.length)].team) }
  const kinds = pos => { const st = info(pos); return st.sides.map(x => st.over ? "wait" : x.kind) };
  // for the network (net.js)
  const more = { code:() => program, journal:g => journals.get(g).map(x => [...x]), kinds, named, solve, preview:d => +call("new", d.sides[0].team, d.sides[1].team, rnd()), drop:g => call("drop", g) };
  return { load, team, options, play, advise, simple, leads, ...more } })();
