// The team builder's lists for the web board (web/board/dex.json): what is allowed in Champions, from
// Showdown's rules, and what tournament teams use, from data/teams_tournament.packed.
//   node scripts/export_builder.js ../vgc_deps/pokemon-showdown web/board/dex.json
const fs = require("fs"), path = require("path"), [showdown, out] = process.argv.slice(2);
const { Dex, TeamValidator, Teams } = require(path.resolve(showdown, "dist/sim"));
const FORMAT = "gen9championsvgc2026regmd", dex = Dex.forFormat(FORMAT), v = TeamValidator.get(FORMAT);
const used = {}, count = (o, k) => { if (k) o[k] = (o[k] || 0) + 1 };
for (const l of fs.readFileSync(path.join(__dirname, "../data/teams_tournament.packed"), "utf8").split("\n").filter(Boolean)) for (const s of Teams.unpack(l) || []) {
  const sp = dex.species.get(s.species || s.name), u = used[sp.name] ||= { n:0, items:{}, moves:{}, abilities:{}, spreads:{}, sets:{} }; u.n++;
  count(u.items, dex.items.get(s.item).name); count(u.abilities, dex.abilities.get(s.ability).name); for (const m of s.moves) count(u.moves, dex.moves.get(m).name);
  const spread = s.nature + "|" + ["hp","atk","def","spa","spd","spe"].map(k => s.evs?.[k] || "").join(","); count(u.spreads, spread);
  // whole sets, for closed team sheets: an item goes with its moves and its spread
  const key = [dex.items.get(s.item).name, dex.abilities.get(s.ability).name, ...s.moves.map(m => dex.moves.get(m).name).sort()].join("/"), g = u.sets[key] ||= { n:0, item:dex.items.get(s.item).name, ability:dex.abilities.get(s.ability).name, moves:s.moves.map(m => dex.moves.get(m).name), spreads:{} }; g.n++; count(g.spreads, spread) }
const top = o => Object.entries(o || {}).sort((a, b) => b[1] - a[1]).map(x => x[0]);
const ok = (kind, x) => { const set = { species:"", name:"", moves:[], ability:"", item:"", evs:{}, ivs:{} };
  return kind == "species" ? !v.checkSpecies(set, x, x, {}) : kind == "item" ? !v.checkItem(set, x, {}) : !v.checkMove(set, x, {}) };
const items = dex.items.all().filter(i => i.exists && !i.isNonstandard && ok("item", i)), moves = dex.moves.all().filter(m => m.exists && !m.isNonstandard && ok("move", m)).map(m => m.name).sort();
const at = new Map(moves.map((m, i) => [m, i])), mons = [], itemUse = {};
for (const s of dex.species.all()) {
  if (!s.exists || s.isNonstandard || s.battleOnly || s.isMega || !ok("species", s)) continue;
  const learn = new Set(); for (const l of dex.species.getFullLearnset(s.id)) for (const m of Object.keys(l.learnset || {})) learn.add(dex.moves.get(m).name);
  const u = used[s.name], list = [...new Set([...top(u?.moves).filter(m => learn.has(m)), ...[...learn].sort()])].filter(m => at.has(m)); if (!list.length) continue;
  for (const [i, n] of Object.entries(u?.items || {})) itemUse[i] = (itemUse[i] || 0) + n;
  const stones = items.filter(i => i.megaStone && (typeof i.megaStone == "object" ? Object.keys(i.megaStone).includes(s.name) : i.megaEvolves == s.name)).map(i => i.name);
  mons.push({ n:s.name, h:s.baseStats.hp, t:s.types, u:u?.n || 0, a:[...new Set([...top(u?.abilities), ...Object.values(s.abilities)])].filter(a => Object.values(s.abilities).includes(a)),
    i:[...new Set([...top(u?.items), ...stones])], m:list.map(m => at.get(m)), k:top(u?.moves).filter(m => learn.has(m)).length, s:top(u?.spreads)[0] || (s.baseStats.atk > s.baseStats.spa ? "Adamant|2,32,,,,32" : "Modest|2,,,32,,32"),
    ...(u ? { g:Object.values(u.sets).sort((a, b) => b.n - a.n).filter(g => g.moves.every(m => at.has(m))).slice(0, 16).map(g => [g.n, g.item, g.ability, g.moves.map(m => at.get(m)), top(g.spreads)[0]]) } : {}) }) }
mons.sort((a, b) => b.u - a.u || (a.n < b.n ? -1 : 1));
const names = items.map(i => i.name).sort((a, b) => (itemUse[b] || 0) - (itemUse[a] || 0) || (a < b ? -1 : 1));
fs.writeFileSync(out, JSON.stringify({ mons, items:names, stones:items.filter(i => i.megaStone).map(i => i.name), moves, natures:dex.natures.all().map(n => [n.name, n.plus || "", n.minus || ""]) }));
const unknown = Object.keys(used).filter(n => !mons.some(m => m.n == n)); console.log(mons.length, "Pokémon,", names.length, "items,", moves.length, "moves; in teams but not listed:", unknown.map(n => n + " " + used[n].n).join(", ") || "none");
