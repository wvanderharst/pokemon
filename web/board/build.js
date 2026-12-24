// The team builder: search a Pokémon, get its usual tournament set, change what you want. Lists: dex.json
// (scripts/export_builder.js). A team being built is a list of sets in the side's `draft`.
const Builder = (() => {
  const KEYS = ["HP","Atk","Def","SpA","SpD","Spe"], SHORT = { atk:"Atk", def:"Def", spa:"SpA", spd:"SpD", spe:"Spe" };
  let dex, by, full; const $ = (t, p = {}, ...kids) => { const e = Object.assign(document.createElement(t), p); e.append(...kids); return e };
  const plain = x => x.normalize("NFD").toLowerCase().replace(/[^a-z0-9 ]/g, ""), tight = x => plain(x).replace(/ /g, "");
  async function load() { const r = await fetch("dex.json"); if (!r.ok) throw Error("The list of Pokémon didn't load. Reload the page."); dex = await r.json(); by = new Map(dex.mons.map(m => [m.n, m]));
    full = new Map([...dex.items, ...dex.moves, ...dex.mons.flatMap(m => [m.n, ...m.a])].map(x => [tight(x), x])) }  // the engine writes teams without spaces

  // what fits the letters typed: names that start with them, then a later word that does, then anywhere; each in the list's own order
  function find(list, q) { const w = tight(q); if (!w) return list;
    const rank = x => { const n = tight(x.v); return n.startsWith(w) ? 0 : plain(x.v.replace(/-/g, " ")).split(" ").some(p => p.startsWith(w)) ? 1 : n.includes(w) ? 2 : x.also && tight(x.also).startsWith(w) ? 3 : 9 };
    return list.map((x, i) => [rank(x), i, x]).filter(x => x[0] < 9).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map(x => x[2]) }
  // "charizard/goliso/mega gengar": several at once. Each part is the best match, also with a typing mistake; "mega" gives its stone.
  const typos = (a, b) => { let row = [...b].map((_, i) => i + 1); row.unshift(0); for (let i = 1; i <= a.length; i++) { const next = [i]; for (let j = 1; j <= b.length; j++) next[j] = Math.min(next[j - 1] + 1, row[j] + 1, row[j - 1] + (a[i - 1] != b[j - 1])); row = next } return row.at(-1) };
  function several(text, have) {
    const got = [], lost = [], taken = new Set(have.map(m => m.name)), base = n => n.split("-")[0];
    for (const part of text.split(/[\/,;\n]+/).map(x => x.trim()).filter(Boolean)) {
      const mega = /\bmega\b/i.test(part), all = part.replace(/\bmega\b/ig, " ").trim(), side = mega && (all.match(/[ -]([xyz])$/i) || [])[1], q = side ? all.slice(0, -2) : all; if (!tight(q)) { lost.push(part); continue }
      const list = dex.mons.map(m => ({ v:m.n })); let hit = (find(list, q)[0] || {}).v;
      if (!hit) { const w = tight(q), near = dex.mons.map((m, i) => [Math.min(typos(w, tight(m.n)), typos(w, tight(base(m.n)))), i, m.n]).sort((a, b) => a[0] - b[0] || a[1] - b[1])[0]; if (w.length > 3 && near[0] <= (w.length > 7 ? 3 : w.length > 5 ? 2 : 1)) hit = near[2] }
      if (!hit) { lost.push(part); continue } if (taken.has(hit)) continue; taken.add(hit);
      const st = mega ? (by.get(hit).i || []).filter(i => dex.stones.includes(i)) : []; got.push({ name:hit, item:st.find(i => side && i.toLowerCase().endsWith(" " + side.toLowerCase())) || st[0] || "" }) }
    return { got:got.slice(0, 6 - have.length), lost, over:Math.max(0, got.length + have.length - 6) } }
  const HINT = "Name, or several: charizard/golisopod/…";
  let ids = 0;
  function search(label, value, list, pick, hint = "", many = null) {
    const id = "find" + ++ids, input = $("input", { type:"text", value, placeholder:hint, autocomplete:"off", spellcheck:false }), box = $("div", { className:"found", id, hidden:true }); let hits = [], on = 0;
    for (const [k, v] of [["role","combobox"],["aria-label",label],["aria-expanded","false"],["aria-controls",id],["aria-autocomplete","list"],["autocapitalize","off"]]) input.setAttribute(k, v); box.setAttribute("role", "listbox");
    const mark = () => [...box.children].forEach((b, i) => { b.setAttribute("aria-selected", i == on); if (i == on) { input.setAttribute("aria-activedescendant", b.id); b.scrollIntoView({ block:"nearest" }) } });
    const show = q => { if (many && /[\/,;\n]/.test(q)) { const m = many.read(q); hits = m.got.length && !m.lost.length ? [{ all:m.got }] : []; on = 0; input.removeAttribute("aria-activedescendant");
        const b = hits.length && $("div", { id:id + "-0", onclick:() => many.add(m.got) }, "Add " + m.got.map(x => x.name + (x.item ? ` (${x.item})` : "")).join(", ")); if (b) { b.setAttribute("role", "option"); b.setAttribute("aria-selected", "true") }
        box.replaceChildren(...(b ? [b] : [$("p", { className:"dim", textContent:m.lost.length ? `I don't know ${m.lost.map(x => `"${x}"`).join(", ")}.` + (m.got.length ? ` Found: ${m.got.map(x => x.name).join(", ")}.` : "") : "They are in the team already." })]), ...(m.over ? [$("p", { className:"dim", textContent:"A team has six; the rest is left out." })] : []));
        box.hidden = false; input.setAttribute("aria-expanded", "true"); return }
      hits = find(list(), q).slice(0, 40); on = 0; input.removeAttribute("aria-activedescendant");
      box.replaceChildren(...(hits.length ? hits.map((x, i) => { const b = $("div", { id:id + "-" + i, onclick:() => pick(x.v) }, x.v || "None", x.also ? $("small", { textContent:x.also }) : ""); b.setAttribute("role", "option"); b.setAttribute("aria-selected", "false"); return b }) : [$("p", { className:"dim", textContent:"Nothing found." })]));
      box.hidden = false; box.scrollTop = 0; input.setAttribute("aria-expanded", "true") };
    const hide = () => { box.hidden = true; input.value = value; input.setAttribute("aria-expanded", "false") };
    box.onmousedown = e => e.preventDefault();  // the input keeps the focus while the list is used
    input.onfocus = () => { input.select(); show("") }; input.onclick = () => { if (box.hidden) show("") }; input.oninput = () => show(input.value); input.onblur = hide;
    input.onkeydown = e => { if (e.key == "Escape") { hide(); return } if (e.key == "Enter") { e.preventDefault(); if (!box.hidden && hits[on]) hits[on].all ? many.add(hits[on].all) : pick(hits[on].v); return }
      if (e.key == "ArrowDown" || e.key == "ArrowUp") { e.preventDefault(); if (box.hidden) show(""); else on = Math.max(0, Math.min(hits.length - 1, on + (e.key == "ArrowDown" ? 1 : -1))); mark() } };
    return $("div", { className:"find" }, input, box) }

  const usual = (name, sets) => { const m = by.get(name), held = new Set(sets.map(s => s.item)), [nature, sp] = (m.s || "Serious|").split("|"), x = sp.split(",");
    return { name, item:m.i.find(i => !held.has(i)) || "", ability:m.a[0], moves:[0,1,2,3].map(k => k < m.k ? dex.moves[m.m[k]] : ""), nature, sp:KEYS.map((_, i) => +x[i] || 0) } };
  const pack = sets => sets.map(s => [s.name, "", s.item, s.ability, s.moves.filter(Boolean).join(","), s.nature, s.sp.map(x => x || "").join(","), "", "", "", "50", ""].join("|")).join("]");
  const unpack = text => text.split("]").map(t => { const f = t.split("|"), x = (f[6] || "").split(","), mv = f[4].split(","); const name = x => full.get(tight(x || "")) || x || ""; return { name:name(f[1] || f[0]), item:name(f[2]), ability:name(f[3]), moves:[0,1,2,3].map(k => name(mv[k])), nature:f[5] || "Serious", sp:KEYS.map((_, i) => +x[i] || 0) } });
  // the opponent's team as it can be known: its spreads are not, so each gets the most used one of its kind
  const guessed = text => pack(unpack(text).map(s => by.has(s.name) ? { ...s, nature:usual(s.name, []).nature, sp:usual(s.name, []).sp } : s));
  // ---- a closed team sheet: a Pokémon is { name, seen:{ item, moves } }, with "" for what has not been seen
  const unseen = name => ({ name, seen:{ item:"", moves:["","","",""] } }), stonesOf = name => ((by.get(name) || {}).i || []).filter(i => dex.stones.includes(i));
  // A team that fits what was seen: every Pokémon the tournament set that fits best, the most used one or (with
  // `random`) drawn by how much it is used. Moves that were seen keep their place.
  function suppose(mons, random) {
    const taken = new Set(mons.map(m => m.seen.item).filter(Boolean));
    return mons.map(({ name, seen }) => { const m = by.get(name), known = seen.moves.filter(Boolean), free = i => i == seen.item || !taken.has(i);
      const all = (m && m.g || []).map(([n, item, ability, mv, sp]) => ({ n, item, ability, moves:mv.map(x => dex.moves[x]), sp })).filter(g => seen.item || free(g.item));
      const fit = g => (seen.item && g.item == seen.item ? 1 : 0) + known.filter(x => g.moves.includes(x)).length, best = Math.max(0, ...all.map(fit)), list = all.filter(g => fit(g) == best);
      let g = list[0]; if (random && list.length) { let r = random() * list.reduce((a, x) => a + x.n, 0); g = list.find(x => (r -= x.n) < 0) || g }
      const base = usual(name, []), item = seen.item || (g ? g.item : (m ? m.i : []).find(free) || ""), [nature, sp] = g ? g.sp.split("|") : [base.nature, base.sp.join(",")]; if (item) taken.add(item);
      const more = [...new Set([...(g ? g.moves : []), ...(m ? m.m.map(x => dex.moves[x]) : [])])].filter(x => !known.includes(x)), x = sp.split(",");
      return { name, item, ability:seen.ability || (g ? g.ability : base.ability), moves:seen.moves.map(v => v || more.shift() || ""), nature, sp:KEYS.map((_, i) => +x[i] || 0) } }) }
  // what was seen of one Pokémon; `now` is the set the board supposes, pick("item" or a move's place, what)
  function drawSeen(mon, now, pick) {
    const m = by.get(mon.name), first = m ? m.i : [], items = () => [{ v:"", also:"not seen" }, ...first.map(v => ({ v, also:"often used" })), ...dex.items.filter(v => !first.includes(v)).map(v => ({ v }))];
    const moves = k => () => [{ v:"", also:"not seen" }, ...(m ? m.m.map((x, j) => ({ v:dex.moves[x], also:j < m.k ? "often used" : "" })) : []).filter(x => !mon.seen.moves.some((y, j) => j != k && y == x.v))];
    const maybe = v => v ? `Not seen (${v}?)` : "Not seen", key = (k, el) => { el.dataset.key = k; return el };
    return [$("label", { className:"wide" }, "Item", key("item", search(mon.name + ": item seen", mon.seen.item, items, v => pick("item", v), maybe(now.item)))),
      $("div", { className:"wide" }, "Moves", ...[0,1,2,3].map(k => key("move" + k, search(`${mon.name}: move seen ${k + 1}`, mon.seen.moves[k], moves(k), v => { const j = v ? now.moves.indexOf(v) : -1; pick(j >= 0 && !mon.seen.moves[j] ? j : k, v, k) }, maybe(now.moves[k])))))] }
  const adder = (mons, who, add) => search(who + ": add a Pokémon", "", () => dex.mons.filter(m => !mons.some(s => s.name == m.n)).map(m => ({ v:m.n, also:m.t.join(", ") })), add, HINT, { read:q => several(q, mons), add:l => { for (const x of l) add(x.name, x.item) } });
  const say = s => { const n = dex.natures.find(x => x[0] == s.nature); return s.nature + (n && n[1] ? ` (+${SHORT[n[1]]}, -${SHORT[n[2]]})` : "") };
  const twice = l => { const x = l.find((v, i) => v && l.indexOf(v) != i); return x ? `${x} is on two Pokémon; a team can have it once.` : "" };
  const wrong = sets => sets.length < 6 ? `${6 - sets.length} more to go: a team has six.` : sets.map(s => s.moves.some(Boolean) ? "" : `${s.name} has no moves yet.`).find(Boolean) || twice(sets.map(s => s.item)) || "";

  // the empty places: the most used Pokémon that aren't in the team yet
  const rest = sets => { for (const m of dex.mons) { if (sets.length > 5) break; if (!sets.some(s => s.name.split("-")[0] == m.n.split("-")[0])) sets.push(usual(m.n, sets)) } };
  // draw(sets, who, changed, spreads): the editor; `changed(focus)` saves and draws again, with the focus on the field of that name
  function draw(sets, who, changed, spreads) {
    const grid = $("div", { className:"mons" }), field = (key, el) => { el.dataset.key = key; return el };
    sets.forEach((s, i) => { const m = by.get(s.name), taken = new Set(sets.filter(x => x !== s).map(x => x.item)), at = i + "-", set = (k, f) => v => { f(v); changed(at + k) };
      const stones = new Set(dex.stones), first = m ? m.i : [], items = () => { const mine = new Set(first); return [...first.map(v => ({ v, also:taken.has(v) ? "already used" : stones.has(v) ? "Mega Stone" : "often used" })), { v:"" }, ...dex.items.filter(v => !mine.has(v)).map(v => ({ v, also:taken.has(v) ? "already used" : stones.has(v) ? "Mega Stone of another Pokémon" : "" }))] };
      const moves = k => () => [...(m ? m.m.map((x, j) => ({ v:dex.moves[x], also:j < m.k ? "often used" : "" })) : dex.moves.map(v => ({ v }))).filter(x => !s.moves.some((y, j) => j != k && y == x.v)), { v:"" }];
      const total = s.sp.reduce((a, b) => a + b, 0), ability = $("select"), nature = $("select"); ability.setAttribute("aria-label", s.name + ": ability"); nature.setAttribute("aria-label", s.name + ": nature");
      for (const a of m && m.a.includes(s.ability) ? m.a : [s.ability, ...(m ? m.a : [])]) ability.append($("option", { value:a, textContent:a })); ability.value = s.ability; ability.onchange = () => { s.ability = ability.value; changed(at + "ability") };
      for (const n of dex.natures) nature.append($("option", { value:n[0], textContent:say({ nature:n[0] }) })); nature.value = s.nature; nature.onchange = () => { s.nature = nature.value; changed(at + "nature") };
      const more = $("details", { className:"more", open:!!s.open }, $("summary", { textContent:`${say(s)}, ${KEYS.map((k, j) => s.sp[j] ? s.sp[j] + " " + k : "").filter(Boolean).join(" / ") || "no stat points"}` }),
        $("label", { className:"wide" }, "Nature", field(at + "nature", nature)), $("div", { className:"points" }, ...KEYS.map((k, j) => { const n = field(at + "sp" + j, $("input", { type:"number", min:0, max:32, value:s.sp[j] })); n.onchange = () => { s.sp[j] = Math.max(0, Math.min(32, Math.round(+n.value) || 0)); changed(at + "sp" + (j + 1)) }; return $("label", {}, k, n) })),
        $("p", { className:total > 66 ? "err" : "dim", textContent:`${total} of 66 stat points` })); more.ontoggle = () => { s.open = more.open };
      const drop = $("button", { textContent:"Remove", onclick:() => { sets.splice(i, 1); changed("add") } }); drop.setAttribute("aria-label", "Remove " + s.name);
      grid.append($("div", { className:"mon" }, $("div", { className:"top" }, $("b", { textContent:s.name }), drop),
        $("label", { className:"wide" }, "Item", field(at + "item", search(s.name + ": item", s.item, items, set("item", v => s.item = v), "No item"))), $("label", { className:"wide" }, "Ability", field(at + "ability", ability)),
        $("div", { className:"wide" }, "Moves", ...s.moves.map((x, k) => field(at + "move" + k, search(`${s.name}: move ${k + 1}`, x, moves(k), set("move" + k, v => s.moves[k] = v), "Move " + (k + 1))))), spreads ? more : "")) });
    const add = sets.length < 6 ? field("add", search(who + ": add a Pokémon", "", () => dex.mons.filter(m => !sets.some(s => s.name == m.n)).map(m => ({ v:m.n, also:m.t.join(", ") })), v => { sets.push(usual(v, sets)); changed("add") }, HINT, { read:q => several(q, sets), add:l => { for (const x of l) { const u = usual(x.name, sets); if (x.item) u.item = x.item; sets.push(u) } changed("add") } })) : "";
    return [grid, add] }
  return { get:name => by.get(name), load, draw, rest, guessed, unseen, stonesOf, suppose, drawSeen, adder, pack, unpack, wrong, usual, find, get dex() { return dex } };
})();
