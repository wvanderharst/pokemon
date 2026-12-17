// Exports what the Rust engine needs from Showdown's data for one format.
//
// Usage (from a built pokemon-showdown checkout):
//   node gen_engine_data.js <showdown_dir> <format> <team_pool.packed> <out_dir>
// Example:
//   node scripts/gen_engine_data.js $SHOWDOWN_DIR gen9championsvgc2026regmd \
//        data/teams_regmd.packed engine/data
//
// Writes:
//   dex.json    types and type chart, natures, and every species, move, item and
//               ability of the format's dex (Champions changes already applied),
//               as plain data. Effects that Showdown implements as code are listed
//               by name in "handlers" so the engine knows what it must implement.
//   teams.json  the team pool as sets (ids, stat points, nature, level).
//   usage.json  how often each species, move, item and ability appears in the pool.
//   stats_cases.json   Showdown's own stats for every set in the pool (and its Mega
//               forme), to check the engine's stat formula.

const fs = require('fs');
const path = require('path');

const [showdownDir, format, poolFile, outDir] = process.argv.slice(2);
if (!showdownDir || !format || !poolFile || !outDir) {
  console.error('usage: node gen_engine_data.js <showdown_dir> <format> <team_pool.packed> <out_dir>');
  process.exit(2);
}
const {Dex, Teams, Battle} = require(path.resolve(showdownDir, 'dist', 'sim'));
const dex = Dex.forFormat(format);
const toID = Dex.toID;
fs.mkdirSync(outDir, {recursive: true});

const STATS = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'];
const TYPES = dex.types.all().filter(t => t.exists && !t.isNonstandard && t.name !== 'Stellar').map(t => t.name);

function handlers(obj) {
  return Object.keys(obj).filter(k => typeof obj[k] === 'function').sort();
}

function conditionHandlers(obj) {
  return obj && typeof obj === 'object' ? handlers(obj) : [];
}

// ----------------------------------------------------------------- type chart
// eff[attacking][defending]: 0 neutral, 1 super effective, -1 resisted, -9 immune
const typeChart = TYPES.map(atk => TYPES.map(def => {
  const taken = dex.types.get(def).damageTaken[atk];
  return taken === 1 ? 1 : taken === 2 ? -1 : taken === 3 ? -9 : 0;
}));

// -------------------------------------------------------------------- natures
const natures = {};
for (const n of dex.natures.all()) natures[n.id] = [n.plus || null, n.minus || null];

// -------------------------------------------------------------------- species
const species = [];
for (const s of dex.species.all()) {
  if (!s.exists || s.isNonstandard === 'CAP' || s.isNonstandard === 'Custom') continue;
  species.push({
    id: s.id,
    name: s.name,
    num: s.num,
    base_species: toID(s.baseSpecies),
    forme: s.forme || '',
    types: s.types,
    base_stats: STATS.map(k => s.baseStats[k]),
    abilities: Object.values(s.abilities).map(toID),
    weight_hg: s.weighthg,
    is_mega: !!s.isMega,
    required_item: s.requiredItem ? toID(s.requiredItem) : null,
    battle_only: s.battleOnly ? [].concat(s.battleOnly).map(toID) : null,
    nonstandard: s.isNonstandard || null,
  });
}

// ---------------------------------------------------------------------- moves
function secondaryData(sec) {
  if (!sec) return null;
  return {
    chance: sec.chance || 100,
    status: sec.status || null,
    volatile: sec.volatileStatus || null,
    boosts: sec.boosts || null,
    self_boosts: sec.self && sec.self.boosts ? sec.self.boosts : null,
    handlers: handlers(sec),
  };
}

const moves = [];
for (const m of dex.moves.all()) {
  if (!m.exists || m.isZ || m.isMax || m.isNonstandard === 'CAP') continue;
  moves.push({
    id: m.id,
    name: m.name,
    num: m.num,
    type: m.type,
    category: m.category,
    base_power: m.basePower,
    accuracy: m.accuracy === true ? null : m.accuracy,
    priority: m.priority,
    pp: m.pp,
    target: m.target,
    flags: Object.keys(m.flags).filter(k => m.flags[k]).sort(),
    crit_ratio: m.critRatio || 1,
    will_crit: !!m.willCrit,
    multihit: m.multihit === undefined ? null : [].concat(m.multihit),
    multiaccuracy: !!m.multiaccuracy,
    drain: m.drain || null,
    recoil: m.recoil || null,
    struggle_recoil: !!m.struggleRecoil,
    mindblown_recoil: !!m.mindBlownRecoil,
    heal: m.heal || null,
    damage: m.damage === undefined ? null : m.damage,
    ohko: !!m.ohko,
    status: m.status || null,
    boosts: m.boosts || null,
    volatile: m.volatileStatus || null,
    side_condition: m.sideCondition || null,
    slot_condition: m.slotCondition || null,
    pseudo_weather: m.pseudoWeather || null,
    weather: m.weather || null,
    terrain: m.terrain || null,
    self_switch: m.selfSwitch || null,
    force_switch: !!m.forceSwitch,
    self_destruct: m.selfdestruct || null,
    breaks_protect: !!m.breaksProtect,
    stalling_move: !!m.stallingMove,
    ignore_immunity: m.ignoreImmunity === true ? true : (m.ignoreImmunity || null),
    ignore_ability: !!m.ignoreAbility,
    ignore_defensive: !!m.ignoreDefensive,
    ignore_evasion: !!m.ignoreEvasion,
    override_offensive_stat: m.overrideOffensiveStat || null,
    override_offensive_pokemon: m.overrideOffensivePokemon || null,
    override_defensive_stat: m.overrideDefensiveStat || null,
    has_crash_damage: !!m.hasCrashDamage,
    self: m.self ? {
      boosts: m.self.boosts || null,
      volatile: m.self.volatileStatus || null,
      side_condition: m.self.sideCondition || null,
      pseudo_weather: m.self.pseudoWeather || null,
      handlers: handlers(m.self),
    } : null,
    self_boost: m.selfBoost && m.selfBoost.boosts ? m.selfBoost.boosts : null,
    secondaries: (m.secondaries || []).map(secondaryData),
    has_sheer_force_boost: !!m.hasSheerForceBoost,
    handlers: handlers(m),
    condition_handlers: conditionHandlers(m.condition),
    condition_duration: m.condition && m.condition.duration ? m.condition.duration : null,
    nonstandard: m.isNonstandard || null,
  });
}

// ---------------------------------------------------------------------- items
const items = [];
for (const it of dex.items.all()) {
  if (!it.exists) continue;
  items.push({
    id: it.id,
    name: it.name,
    num: it.num,
    mega_stone: it.megaStone ? Object.fromEntries(Object.entries(it.megaStone).map(([a, b]) => [toID(a), toID(b)])) : null,
    is_berry: !!it.isBerry,
    is_choice: !!it.isChoice,
    fling_power: it.fling && it.fling.basePower ? it.fling.basePower : null,
    on_plate: it.onPlate || null,
    handlers: handlers(it),
    nonstandard: it.isNonstandard || null,
  });
}

// ------------------------------------------------------------------ abilities
const abilities = [];
for (const a of dex.abilities.all()) {
  if (!a.exists) continue;
  abilities.push({
    id: a.id,
    name: a.name,
    num: a.num,
    flags: Object.keys(a.flags || {}).filter(k => a.flags[k]).sort(),
    handlers: handlers(a),
    nonstandard: a.isNonstandard || null,
  });
}

const dexOut = {
  format,
  mod: dex.currentMod,
  gen: dex.gen,
  stats: STATS,
  types: TYPES,
  type_chart: typeChart,
  natures,
  species,
  moves,
  items,
  abilities,
};
fs.writeFileSync(path.join(outDir, 'dex.json'), JSON.stringify(dexOut));

// --------------------------------------------------------------------- teams
const pool = fs.readFileSync(poolFile, 'utf8').split('\n').filter(Boolean).map(l => Teams.unpack(l));
const usage = {species: {}, moves: {}, items: {}, abilities: {}};
const inc = (t, k) => { t[k] = (t[k] || 0) + 1; };

function setData(s) {
  return {
    species: toID(s.species),
    item: toID(s.item),
    ability: toID(s.ability),
    moves: s.moves.map(toID),
    nature: toID(s.nature || 'serious'),
    stat_points: STATS.map(k => (s.evs && s.evs[k]) || 0),
    level: s.level || 50,
    gender: s.gender || '',
  };
}

const teams = pool.map(team => team.map(s => {
  const d = setData(s);
  inc(usage.species, d.species);
  inc(usage.items, d.item);
  inc(usage.abilities, d.ability);
  for (const m of d.moves) inc(usage.moves, m);
  return d;
}));
fs.writeFileSync(path.join(outDir, 'teams.json'), JSON.stringify(teams));
const sorted = t => Object.fromEntries(Object.entries(t).sort((a, b) => b[1] - a[1]));
fs.writeFileSync(path.join(outDir, 'usage.json'), JSON.stringify({
  species: sorted(usage.species), moves: sorted(usage.moves),
  items: sorted(usage.items), abilities: sorted(usage.abilities),
}, null, 1));

// ---------------------------------------------------------------- stat cases
// Showdown's own stat calculation (the format's mod applies) for every set, and for
// its Mega forme when it holds a Mega Stone.
const battle = new Battle({formatid: format, seed: [1, 2, 3, 4]});
const cases = [];
for (const team of pool) {
  for (const s of team) {
    const set = {...s, level: 50, ivs: s.ivs || {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31}};
    const sp = dex.species.get(s.species);
    const forms = [sp];
    const item = dex.items.get(s.item);
    if (item.megaStone && item.megaStone[sp.name]) forms.push(dex.species.get(item.megaStone[sp.name]));
    for (const f of forms) {
      const st = battle.spreadModify(f.baseStats, set);
      cases.push({
        species: f.id, nature: toID(s.nature || 'serious'), level: 50,
        stat_points: STATS.map(k => (s.evs && s.evs[k]) || 0),
        stats: STATS.map(k => st[k]),
      });
    }
  }
}
fs.writeFileSync(path.join(outDir, 'stats_cases.json'), JSON.stringify(cases));

console.error(`dex: ${species.length} species, ${moves.length} moves, ${items.length} items, ${abilities.length} abilities; ` +
  `${teams.length} teams; ${cases.length} stat cases`);
