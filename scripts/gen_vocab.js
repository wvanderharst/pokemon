// Writes the bot's vocabularies (species, moves, items, abilities) from a
// Pokémon Showdown checkout, so ids are stable and cover the Champions mod.
//
// Usage: node gen_vocab.js <showdown_dir> > data/vocab.json

const path = require('path');
const showdownDir = process.argv[2];
if (!showdownDir) {
  console.error('usage: node gen_vocab.js <showdown_dir>');
  process.exit(2);
}
const {Dex} = require(path.resolve(showdownDir, 'dist', 'sim'));

const dexes = [Dex.mod('gen9'), Dex.mod('champions')];
function collect(kind) {
  const ids = new Set();
  for (const dex of dexes) {
    for (const entry of dex[kind].all()) {
      if (entry.isNonstandard === 'CAP' || entry.isNonstandard === 'Custom') continue;
      ids.add(entry.id);
    }
  }
  return [...ids].sort();
}

const megaStones = new Set();
for (const dex of dexes) {
  for (const item of dex.items.all()) if (item.megaStone) megaStones.add(item.id);
}

const vocab = {
  species: collect('species'),
  moves: collect('moves'),
  items: collect('items'),
  abilities: collect('abilities'),
  mega_stones: [...megaStones].sort(),
};
process.stdout.write(JSON.stringify(vocab) + '\n');
console.error(Object.entries(vocab).map(([k, v]) => `${k}: ${v.length}`).join(', '));
