// Builds a pool of legal VGC teams for a Showdown format.
//
// Sets come from Showdown's own random doubles generator for the same game
// (so every set is a plausible doubles set), teams are put together with
// Species Clause and Item Clause, and every team is checked with Showdown's
// team validator for the target format. Only teams that pass are written.
//
// Usage (from a pokemon-showdown checkout that has been built with `node build`):
//   node gen_teams.js <showdown_dir> <format> <random_format> <n_teams> <seed> [packed|export] > teams.txt
// Example:
//   node gen_teams.js ../pokemon-showdown gen9championsvgc2026regmd \
//        gen9championsrandomdoublesbattle 500 1 packed > data/teams_regmd.packed
//
// Output: "packed" (default) writes one team per line in Showdown's packed
// format, which is what the bot sends to the server. "export" writes the
// human-readable export format, teams separated by a line "===".

const path = require('path');

const [showdownDir, format, randomFormat, nTeamsArg, seedArg, modeArg] = process.argv.slice(2);
const mode = modeArg || 'packed';
if (!showdownDir || !format || !randomFormat) {
  console.error('usage: node gen_teams.js <showdown_dir> <format> <random_format> [n_teams] [seed]');
  process.exit(2);
}
const nTeams = parseInt(nTeamsArg || '200', 10);
let seed = parseInt(seedArg || '1', 10);

const {Teams, TeamValidator, Dex} = require(path.resolve(showdownDir, 'dist', 'sim'));
const validator = TeamValidator.get(format);
const dex = Dex.forFormat(format);

// Small deterministic PRNG so the pool is reproducible for a given seed.
function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rand = mulberry32(seed);

// 1. A pool of sets: many random doubles teams, every set checked alone.
const pool = [];
const seenSets = new Set();
for (let i = 0; pool.length < Math.max(400, nTeams * 3) && i < nTeams * 40; i++) {
  const team = Teams.generate(randomFormat, {seed: [seed, i + 1, 7, 13]});
  for (const set of team) {
    set.level = 50;
    const key = `${set.species}|${set.item}|${set.ability}|${[...set.moves].sort().join(',')}`;
    if (seenSets.has(key)) continue;
    seenSets.add(key);
    const problems = validator.validateSet(set, {});
    if (!problems || problems.length === 0) pool.push(set);
  }
}

function baseSpecies(set) {
  return dex.species.get(set.species).baseSpecies;
}
function isMegaStone(set) {
  const item = dex.items.get(set.item);
  return !!(item && item.megaStone);
}

// 2. Teams of six: unique base species, unique items, at most two Mega Stones.
const out = [];
const seenTeams = new Set();
let attempts = 0;
while (out.length < nTeams && attempts < nTeams * 200) {
  attempts++;
  const team = [];
  const species = new Set();
  const items = new Set();
  let megas = 0;
  let tries = 0;
  while (team.length < 6 && tries < 300) {
    tries++;
    const set = pool[Math.floor(rand() * pool.length)];
    const sp = baseSpecies(set);
    if (species.has(sp)) continue;
    if (set.item && items.has(set.item)) continue;
    if (isMegaStone(set) && megas >= 2) continue;
    team.push(JSON.parse(JSON.stringify(set)));
    species.add(sp);
    if (set.item) items.add(set.item);
    if (isMegaStone(set)) megas++;
  }
  if (team.length < 6) continue;
  const key = team.map(s => s.species).sort().join(',');
  if (seenTeams.has(key)) continue;
  const problems = validator.validateTeam(team);
  if (problems && problems.length) continue;
  seenTeams.add(key);
  out.push(mode === 'export' ? Teams.export(team).trim() : Teams.pack(team));
}

process.stdout.write(out.join(mode === 'export' ? '\n===\n' : '\n') + '\n');
console.error(`pool sets: ${pool.length}, teams written: ${out.length}, attempts: ${attempts}`);
