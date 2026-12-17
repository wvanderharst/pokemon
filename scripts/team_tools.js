// Showdown data for scripts/meta_teams.py, and a team validator.
//   node scripts/team_tools.js SHOWDOWN_DIR megastones        stone id -> species it Mega Evolves (JSON)
//   node scripts/team_tools.js SHOWDOWN_DIR movecats          move id -> Physical/Special/Status (JSON)
//   node scripts/team_tools.js SHOWDOWN_DIR validate FORMAT   packed teams on stdin, one per line:
//                                                             prints OK or the problems for each
const [dir, cmd, format] = process.argv.slice(2);
const {Dex, Teams, TeamValidator} = require(require('path').resolve(dir, 'dist/sim'));
if (cmd === 'megastones') {
  console.log(JSON.stringify(Object.fromEntries(Dex.items.all().filter(i => i.megaStone).map(i =>
    [i.id, typeof i.megaStone === 'string' ? i.megaEvolves : Object.keys(i.megaStone)[0]]))));
} else if (cmd === 'movecats') {
  console.log(JSON.stringify(Object.fromEntries(Dex.moves.all().map(m => [m.id, m.category]))));
} else if (cmd === 'validate') {
  const v = TeamValidator.get(format);
  for (const line of require('fs').readFileSync(0, 'utf8').split('\n').filter(Boolean)) {
    const problems = v.validateTeam(Teams.unpack(line));
    console.log(problems ? JSON.stringify(problems) : 'OK');
  }
} else {
  console.error('usage: node scripts/team_tools.js SHOWDOWN_DIR megastones|movecats|validate FORMAT');
  process.exit(2);
}
