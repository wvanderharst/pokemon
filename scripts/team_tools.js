// Showdown data for scripts/meta_teams.py, and a team validator.
//   node scripts/team_tools.js SHOWDOWN_DIR megastones        stone id -> species it Mega Evolves (JSON)
//   node scripts/team_tools.js SHOWDOWN_DIR movecats          move id -> Physical/Special/Status (JSON)
//   node scripts/team_tools.js SHOWDOWN_DIR validate FORMAT   packed teams on stdin, one per line:
//                                                             prints OK or the problems for each
//   node scripts/team_tools.js SHOWDOWN_DIR championsmoves   the Champions mod's move changes (JSON: id -> fields)
//   node scripts/team_tools.js SHOWDOWN_DIR canon             {"species": [...], "items": [...], ...} on stdin:
//                                                             each name or id -> Showdown's name ("" if unknown)
const [dir, cmd, format] = process.argv.slice(2);
const {Dex, Teams, TeamValidator} = require(require('path').resolve(dir, 'dist/sim'));
if (cmd === 'megastones') {
  console.log(JSON.stringify(Object.fromEntries(Dex.items.all().filter(i => i.megaStone).map(i =>
    [i.id, typeof i.megaStone === 'string' ? i.megaEvolves : Object.keys(i.megaStone)[0]]))));
} else if (cmd === 'championsmoves') {
  // data/mods/champions/moves.js overrides fields of the base moves ("inherit": true);
  // the JSON keeps its data fields (functions drop out)
  const mod = require(require('path').resolve(dir, 'dist/data/mods/champions/moves.js')).Moves;
  const out = {};
  for (const [id, entry] of Object.entries(mod)) {
    const fields = JSON.parse(JSON.stringify(entry));
    delete fields.inherit;
    if (Object.keys(fields).length) out[id] = fields;
  }
  console.log(JSON.stringify(out, null, 1));
} else if (cmd === 'movecats') {
  console.log(JSON.stringify(Object.fromEntries(Dex.moves.all().map(m => [m.id, m.category]))));
} else if (cmd === 'validate') {
  const v = TeamValidator.get(format);
  for (const line of require('fs').readFileSync(0, 'utf8').split('\n').filter(Boolean)) {
    const problems = v.validateTeam(Teams.unpack(line));
    console.log(problems ? JSON.stringify(problems) : 'OK');
  }
} else if (cmd === 'canon') {
  const req = JSON.parse(require('fs').readFileSync(0, 'utf8'));
  const tables = {species: Dex.species, items: Dex.items, abilities: Dex.abilities, moves: Dex.moves, natures: Dex.natures};
  const out = {};
  for (const [kind, names] of Object.entries(req)) {
    out[kind] = Object.fromEntries(names.map(n => {
      const e = tables[kind].get(n);
      return [n, e && e.exists ? e.name : ''];
    }));
  }
  console.log(JSON.stringify(out));
} else {
  console.error('usage: node scripts/team_tools.js SHOWDOWN_DIR megastones|movecats|validate FORMAT|canon');
  process.exit(2);
}
