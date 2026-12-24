// A battle from Showdown, read back into boards: one per turn. It takes the log of a replay (lines with "|", exact)
// or the text of the chat, copied from the page (damage in percent; what heals or burns has no number there, so that
// is worked out and marked as "about"). Chat.read(text) -> { exact, players, turns:[{ turn, sides, field, played }], ... }
const Chat = (() => {
  const STATS = { attack:"atk", defense:"def", "sp. atk":"spa", "sp. def":"spd", "special attack":"spa", "special defense":"spd", speed:"spe", accuracy:"accuracy", evasiveness:"evasion", evasion:"evasion" };
  const WEATHER = { sunnyday:"sun", desolateland:"sun", raindance:"rain", primordialsea:"rain", sandstorm:"sand", snowscape:"snow", snow:"snow", hail:"snow" };
  const TERRAIN = { electricterrain:"electric", grassyterrain:"grassy", mistyterrain:"misty", psychicterrain:"psychic" };
  const SIDE = { tailwind:"tailwind", reflect:"reflect", lightscreen:"lightscreen", auroraveil:"auroraveil" };
  const LONG = { sun:"Heat Rock", rain:"Damp Rock", sand:"Smooth Rock", snow:"Icy Rock", terrain:"Terrain Extender", reflect:"Light Clay", lightscreen:"Light Clay", auroraveil:"Light Clay" };
  const id = x => String(x || "").toLowerCase().replace(/[^a-z0-9]/g, ""), bare = x => String(x || "").replace(/^(move|item|ability): /, "");
  // the board's name of a species: "Charizard-Mega-Y" is Charizard, "Urshifu-*" Urshifu
  let names; const known = n => { names ||= new Map(Builder.dex.mons.map(m => [id(m.n), m.n])); return names.get(id(n)) };  // also Sirfetch’d with another apostrophe
  function species(n) { n = n.trim().replace(/-\*$/, "").replace(/^Mega (.+?)( [XYZ])?$/, "$1").replace(/-Mega(-[XYZ])?$/, ""); let x = n; while (!known(x) && x.includes("-")) x = x.slice(0, x.lastIndexOf("-")); if (known(x)) return known(x); const form = Builder.dex.mons.find(m => m.n.startsWith(x + "-")); return form ? form.n : n }
  const same = (a, b) => a == b || a.split("-")[0] == b.split("-")[0];

  function game() {
    const G = { turn:0, late:false, sides:[0,1].map(() => ({ player:"", team:[], sheet:null, active:[null, null], mega:false })), spans:[], open:{}, turns:[], played:[], over:false, rated:false };
    const now = () => Math.max(1, G.turn + (G.late ? 1 : 0));
    const blank = name => ({ name, nick:"", hp:100, about:false, status:"", boosts:{}, item:"", first:"", has:true, mega:false, seen:false, came:-1, last:"", moved:-1, encore:null, disable:null, perish:0, other:new Set(), moves:[], ability:"" });
    const add = (s, name) => { const m = blank(species(name)); G.sides[s].team.push(m); return m };
    const at = (s, k) => G.sides[s].active[k];
    const reset = m => Object.assign(m, { boosts:{}, encore:null, disable:null, perish:0, last:"", moved:-1, other:new Set() });
    const say = (s, m) => (s ? "Their " : "Your ") + m.name;  // turned round by the page when you were the other player
    const holds = (m, item, has) => { item = bare(item); if (!m || !item) return; m.item = item; if (!m.first) m.first = item; m.has = has };
    // lasting effects: when each began and ended, so that its length is known afterwards
    const close = (key, natural) => { const x = G.open[key]; if (!x) return; x.end = now(); x.closed = G.turn; x.natural = natural; delete G.open[key] };
    const start = (key, kind, by, std, long) => { close(key, false); const x = { key, kind, from:now(), began:G.turn, std, long, known:!!(by && by.item && by.item == LONG[key.startsWith("terrain") ? "terrain" : kind]) }; G.open[key] = x; G.spans.push(x) };
    const g = { G, now, add, at, holds,
      find:(s, nick) => G.sides[s].team.find(m => m.nick == nick && m.seen) || null,
      enter(s, k, nick, name, hp) { const S = G.sides[s], old = S.active[k]; name = species(name);
        const m = S.team.find(x => x.nick == nick && same(x.name, name)) || S.team.find(x => !x.seen && x.name == name) || S.team.find(x => !x.seen && same(x.name, name)) || add(s, name);
        if (m === old && G.turn) return m; const pass = old && old.hp > 0 && old.passing; if (old) { S.active[k] = null; if (pass) reset(m).boosts = { ...old.boosts }; reset(old).passing = false } if (!pass) reset(m);
        if (old && old.hp <= 0 && G.turn) G.late = true;  // someone fainted: replacements come after the turn
        if (S.team.some(x => x !== m && x.name == name && x.seen) === false && Builder.get(name)) m.name = name; m.nick = nick; m.seen = true; m.came = G.turn; m.before = [m.hp, m.status]; S.active[k] = m; if (hp) g.hp(m, hp);
        if (G.turn) G.played.push([s, old && old.hp > 0 ? `${old.name} went out, ${m.name} came in` : `${m.name} came in`]); return m },
      hp(m, text) { const [a, st] = text.split(" "), [x, y] = a.split("/"); m.hp = st == "fnt" || +x == 0 ? 0 : Math.max(.1, Math.round(1000 * parseFloat(x) / (parseFloat(y) || 100)) / 10); m.about = false; if (st != "fnt") m.status = st || ""; if (!m.hp) m.status = "" },
      lose(m, part, about) { m.hp = Math.max(.1, Math.round(10 * (m.hp - part)) / 10); if (about) m.about = true }, gain(m, part) { m.hp = Math.min(100, Math.round(10 * (m.hp + part)) / 10); m.about = m.hp < 100 },
      faint(s, m) { m.hp = 0; m.about = false; m.status = ""; reset(m); G.played.push([s, `${m.name} fainted`]) },
      move(s, m, name, real, goal) { G.played.push([s, `${m.name} used ${name}` + (goal && goal[1] !== m ? ` on ${goal[0] == s ? "its partner" : goal[1].name}` : "")]); m.moved = G.turn; if (!real || id(name) == "struggle") return; m.last = name; if (!m.moves.includes(name) && m.moves.length < 4) m.moves.push(name) },
      boost(m, stat, n) { if (stat) m.boosts[stat] = Math.max(-6, Math.min(6, (m.boosts[stat] || 0) + n)) },
      mega(s, m, stone) { m.mega = true; G.played.push([s, `${m.name} Mega Evolved`]); if (stone) holds(m, stone, true) },
      weather(w, by) { if (!w) close("weather", true); else start("weather", w, by, 5, 8) }, terrain(t, by) { if (!t) close("terrain", true); else start("terrain", t, by, 5, 8) },
      room(on) { on ? start("trickroom", "trickroom", null, 5, 5) : close("trickroom", now() - (G.open.trickroom || { from:0 }).from >= 4) },
      side(s, c, on, by) { on ? start(c + s, c, by, c == "tailwind" ? 4 : 5, c == "tailwind" ? 4 : 8) : close(c + s, true) },
      encore(m, move) { m.encore = { move:move || m.last, from:G.turn, n:m.moved == G.turn ? 4 : 3 } }, disable(m, move, own) { m.disable = { move, from:G.turn, n:m.moved == G.turn && !own ? 5 : 4 } },
      swap(s) { G.sides[s].active.reverse() },
      next(n) { const last = G.turns.at(-1); if (last) last.played = G.played; G.played = []; G.turn = n; G.late = false;
        G.turns.push({ turn:n, played:[], sides:[] }); g.recast(G.turns.at(-1)) },
      recast(T) { const n = T.turn, left = x => x ? Math.max(1, x.n - (n - x.from)) : 0;
        T.sides = G.sides.map(S => ({ active:S.active.map(m => m && m.hp > 0 ? S.team.indexOf(m) : null), mons:S.team.map(m => ({ hp:m.hp, about:m.about, status:m.status, boosts:Object.fromEntries(Object.entries(m.boosts).filter(e => e[1])), has:m.has, item:m.item, mega:m.mega, seen:m.seen, fresh:n > 1 && m.came == n - 1, last:m.last, encore:m.encore && m.encore.move ? [m.encore.move, Math.min(3, left(m.encore))] : null, disable:m.disable ? [m.disable.move, Math.min(4, left(m.disable))] : null, perish:m.perish, other:[...m.other] })) })) },
      done(exact, live) { const last = G.turns.at(-1); if (last) last.played = G.played; if (!G.over && G.rated) throw Error("This is a rated battle that isn't over yet. The board is for studying those afterwards, so copy the chat again when it has ended.");
        if (!G.over && !live) throw Error("This battle isn't over yet: I look for the line that says who won. Copy the chat again when it has ended, or tick the box if your opponent is a bot or knows you're using this.");
        if (live && !G.over && !G.turns.length && G.sides.every(S => S.team.length > 3)) return { exact, over:false, players:G.sides.map(S => S.player), teams:G.sides.map(S => S.team.map(m => ({ name:m.name, item:m.first, ability:m.ability, moves:m.moves }))), sheets:G.sides.map(S => S.sheet), turns:[] };
        if (!G.turns.length) throw Error("I can't find a turn in this text (I look for lines like \"Turn 1\"). Copy the battle's chat, from the teams to the end.");
        if (G.sides.some(S => !S.team.some(m => m.seen))) throw Error(`I see ${G.turns.length} turns, but not who was on the field. Copy from the start of the battle, where the Pokémon are sent out ("Go! ...").`);
        // an effect that went on for longer than usual, or whose setter has the item for it, lasts 8 turns
        for (const x of G.spans) { const lasted = (x.end ?? G.turn) - x.from + (x.end ? x.natural ? 1 : 0 : 0); x.n = x.known || lasted > x.std ? x.long : x.std }
        for (const T of G.turns) { T.weather = ["", 5]; T.terrain = ["", 5]; T.trickroom = 0; T.sides.forEach(S => S.conditions = {});
          for (const x of G.spans) if (x.began < T.turn && !(x.closed < T.turn)) { const n = Math.max(1, x.n - (T.turn - x.from)); if (x.key == "weather" || x.key == "terrain") T[x.key] = [x.kind, n]; else if (x.key == "trickroom") T.trickroom = n; else T.sides[+x.key.at(-1)].conditions[x.kind] = n } }
        return { exact, over:G.over, players:G.sides.map(S => S.player), teams:G.sides.map(S => S.team.map(m => ({ name:m.name, item:m.first, ability:m.ability, moves:m.moves }))), sheets:G.sides.map(S => S.sheet), turns:G.turns } } };
    return g }

  // ---- a replay's log
  function log(text, live) {
    const g = game(), { G } = g, who = x => { const m = /^p([12])([abc]?): ?(.*)$/.exec(x || ""); if (!m) return null; const s = +m[1] - 1, k = m[2] ? "ab".indexOf(m[2]) : -1, mon = k >= 0 && G.sides[s].active[k] && G.sides[s].active[k].nick == m[3] ? G.sides[s].active[k] : g.find(s, m[3]); return { s, k, mon, nick:m[3] } };
    let past = 0;
    for (const l of text.split("\n")) { if (l[0] != "|") continue; const all = l.slice(1).split("|"), t = all[0], kw = {}, a = all.slice(1).filter(x => { const m = /^\[(\w+)\] ?(.*)$/.exec(x); if (m) kw[m[1]] = m[2]; return !m }), w = who(a[0]), m = w && w.mon, of = who(kw.of), src = (of && of.mon) || m;
      if (kw.from) { const holder = t == "-heal" ? m : /^(item: )?(Rocky Helmet|Jaboca Berry|Rowap Berry)$/.test(kw.from) ? of && of.mon : m; if (/^item: /.test(kw.from) && holder && t != "-item" && t != "-enditem") g.holds(holder, kw.from, holder.item == bare(kw.from) ? holder.has : true);
        if (/^ability: /.test(kw.from) && src) { const ab = bare(kw.from), b = Builder.get(src.name); if (b && b.a.includes(ab)) src.ability = ab } }
      if (t == "rated") G.rated = true;
      if (t == "player") { const s = a[0] == "p1" ? 0 : a[0] == "p2" ? 1 : -1; if (s >= 0 && a[1]) G.sides[s].player = a[1] }
      else if (t == "gametype" && a[0] != "doubles") throw Error("This board is for doubles; that was another kind of battle.");
      else if (t == "poke") g.add(a[0] == "p1" ? 0 : 1, a[1].split(",")[0]);
      else if (t == "showteam") G.sides[a[0] == "p1" ? 0 : 1].sheet = l.split("|").slice(3).join("|");
      else if (t == "switch" || t == "drag") { if (kw.from && /Baton Pass/.test(kw.from) && G.sides[w.s].active[w.k]) G.sides[w.s].active[w.k].passing = true; g.enter(w.s, w.k, w.nick, a[1].split(",")[0], a[2]) }
      else if (t == "replace") { const S = G.sides[w.s], old = S.active[w.k], hp = old && [old.hp, old.status, old.boosts, old.came, old.moves.slice(), old.last]; if (old) { [old.hp, old.status] = old.before; S.active[w.k] = null; const n = g.enter(w.s, w.k, w.nick, a[1].split(",")[0], ""); [n.hp, n.status, n.boosts, n.came] = hp; old.boosts = {}; n.last = hp[5] } }
      else if (t == "swap" && w) { if (a[1] != String(w.k)) g.swap(w.s) }
      else if (t == "turn") { g.next(+a[0]) } else if (t == "upkeep") G.late = true; else if (t == "win" || t == "tie") G.over = true;
      else if (t == "move" && m) { const goal = who(a[2]); g.move(w.s, m, a[1], !kw.from || /lockedmove/i.test(kw.from), goal && goal.mon ? [goal.s, goal.mon] : null) }
      else if (t == "cant" && m) m.moved = G.turn;
      else if (t == "faint" && m) g.faint(w.s, m);
      else if ((t == "-damage" || t == "-heal" || t == "-sethp") && m) g.hp(m, a[1]);
      else if (t == "-status" && m) m.status = a[1]; else if (t == "-curestatus" && m) m.status = ""; else if (t == "-cureteam" && w) G.sides[w.s].team.forEach(x => x.status = "");
      else if (t == "-boost" && m) g.boost(m, a[1], +a[2]); else if (t == "-unboost" && m) g.boost(m, a[1], -a[2]); else if (t == "-setboost" && m) m.boosts[a[1]] = +a[2];
      else if (t == "-clearboost" && m) m.boosts = {}; else if (t == "-clearallboost") G.sides.forEach(S => S.active.forEach(x => x && (x.boosts = {})));
      else if (t == "-clearnegativeboost" && m) for (const k in m.boosts) m.boosts[k] = Math.max(0, m.boosts[k]); else if (t == "-clearpositiveboost" && m) for (const k in m.boosts) m.boosts[k] = Math.min(0, m.boosts[k]);
      else if (t == "-invertboost" && m) for (const k in m.boosts) m.boosts[k] = -m.boosts[k];
      else if (t == "-copyboost" && m && who(a[1])?.mon) m.boosts = { ...who(a[1]).mon.boosts };
      else if (t == "-swapboost" && m && who(a[1])?.mon) { const o = who(a[1]).mon, ks = (a[2] || "atk,def,spa,spd,spe,accuracy,evasion").split(",").map(x => x.trim()); for (const k of ks) [m.boosts[k], o.boosts[k]] = [o.boosts[k] || 0, m.boosts[k] || 0] }
      else if (t == "-item" && m) { if (/Frisk/.test(kw.from || "") || !/Trick|Switcheroo|Thief|Covet|Magician|Pickpocket|Bestow|Symbiosis/.test(kw.from || "")) g.holds(m, a[1], true); else { m.item = a[1]; m.has = true; if (/Thief|Covet|Magician|Pickpocket|Symbiosis/.test(kw.from) && of && of.mon) of.mon.has = false } }
      else if (t == "-enditem" && m) g.holds(m, a[1], false);
      else if (t == "-ability" && m) { const b = Builder.get(m.name); if (b && b.a.includes(a[1])) m.ability = a[1] }
      else if (t == "-mega" && m) g.mega(w.s, m, a[2]);
      else if (t == "-weather") { if (kw.upkeep === undefined) g.weather(a[0] == "none" ? "" : WEATHER[id(a[0])], (of && of.mon) || past) }
      else if (t == "-fieldstart" || t == "-fieldend") { const f = id(bare(a[0])), on = t == "-fieldstart"; if (TERRAIN[f]) g.terrain(on ? TERRAIN[f] : "", (of && of.mon) || past); else if (f == "trickroom") g.room(on) }
      else if (t == "-sidestart" || t == "-sideend") { const c = SIDE[id(bare(a[1]))]; if (c) g.side(a[0][1] == "1" ? 0 : 1, c, t == "-sidestart", past) }
      else if (t == "-swapsideconditions") { const flip = {}; for (const c of Object.values(SIDE)) for (const s of [0,1]) if (G.open[c + s]) { const x = G.open[c + s]; delete G.open[c + s]; x.end = g.now(); x.closed = G.turn; x.natural = false; const y = { ...x, key:c + (1 - s), end:undefined, closed:undefined, began:G.turn }; flip[y.key] = y; G.spans.push(y) } Object.assign(G.open, flip) }
      else if ((t == "-start" || t == "-end") && m) { const e = id(bare(a[1])), on = t == "-start"; if (e == "encore") on ? g.encore(m) : m.encore = null; else if (e == "disable") on ? g.disable(m, a[2], /Cursed Body/.test(kw.from || "")) : m.disable = null; else if (/^perish\d$/.test(e)) m.perish = +e[6]; else if (on) m.other.add(e == "typechange" ? "changed type" : bare(a[1])); else m.other.delete(bare(a[1])) }
      if (t == "move") past = m }
    return g.done(true, live) }

  // ---- the chat, as text
  const HEAL = { sitrusberry:25, oranberry:6, leftovers:6.25, blacksludge:6.25, shellbell:6, waterabsorb:25, voltabsorb:25, eartheater:25, poisonheal:12.5, dryskin:12.5, raindish:6.25, icebody:6.25, cheekpouch:33.3, figyberry:33.3, wikiberry:33.3, magoberry:33.3, aguavberry:33.3, iapapaberry:33.3, lifedew:25, junglehealing:25, lunarblessing:25, hospitality:25 };
  const THIRD = new Set(["flareblitz","bravebird","woodhammer","wavecrash","doubleedge","volttackle"]), HALF = new Set(["headsmash","lightofruin"]);
  const bulk = m => { const b = Builder.get(m.name); return (b ? b.h : 85) + 90 };
  function chat(text, live) {
    text = text.replace(/[\u00a0\u202f]/g, " ").replace(/[\u200b-\u200f\u2060\ufeff]/g, "").replace(/[\u2018\u2019\u02bc]/g, "'").replace(/\s*\n\s*\/ +| +\/\s*\n\s*/g, " / ");
    // copied without its line breaks: a line ends with ! . ) or ], and turns and teams have lines of their own
    if (!/^\s*(\[[\d:]+\] *)?(== *)?Turn \d+/mi.test(text) || text.split("\n").some(l => l.length > 600)) text = text.replace(/((?:== *)?\bTurn \d+(?: *==)?)(?!\d|\))/g, "\n$1\n").replace(/(Battle started between)/g, "\n$1").replace(/'s team: *((?:[^\/\n]+ \/ ){5})([^\n]+)/g, (all, five, rest) => { let n = Math.min(rest.length, 30); while (n > 2 && !known(rest.slice(0, n).trim())) n--; return n > 2 ? `'s team:\n${five}${rest.slice(0, n)}\n${rest.slice(n)}` : all })
      .replace(/'s team: *((?:[^\/\n]+ \/ ){5})([^\n]+)/g, (all, five, rest) => { let n = Math.min(rest.length, 30); while (n > 2 && !known(rest.slice(0, n).trim())) n--; return n > 2 ? `'s team:\n${five}${rest.slice(0, n)}\n${rest.slice(n)}` : all }).replace(/(?<!\bSp|\bMr|\bJr)([!.)\]]) *(?=[[(A-Z\u2606])/g, "$1\n");
    const g = game(), { G } = g, lines = text.split("\n").map(x => x.replace(/^\s*\[\d\d?:\d\d(:\d\d)?\] */, "")).map(x => x.replace(/\*\*/g, "").replace(/\|\|[^|]*\|\|([\d.]+%)\|\|/g, "$1").trim()).filter(Boolean);
    G.rated = lines.some(l => /^(Rated|Tournament) battle$/i.test(l));
    const theirs = (lines.map(l => /^(.+) sent out .+!$/.exec(l)).find(Boolean) || [])[1] || "", teams = [];
    lines.forEach((l, i) => { const m = /^(.+)'s team:\s*(.*)$/.exec(l), list = m && (m[2] || lines[i + 1] || ""); if (m && list.includes(" / ")) teams.push([m[1], list.replace(/^\[|\]$/g, "").split(" / ")]) });
    teams.forEach(([name, list], i) => { const s = theirs ? name.replace(/^☆/, "") == theirs.replace(/^☆/, "") ? 1 : 0 : i; if (G.sides[s].team.length) return; G.sides[s].player = name; list.forEach(n => g.add(s, n)) }); if (!G.sides[1].player) G.sides[1].player = theirs;
    // an open team sheet, if it was unfolded when the chat was copied
    for (let i = 0; i < lines.length; i++) { const m = /^Open team sheet for (.+)$/i.exec(lines[i]); if (!m) continue; const s = m[1].trim() == G.sides[1].player.trim() || m[1].trim() == theirs ? 1 : 0, sets = []; let j = i + 1;
      for (; j < lines.length && !/^(Open team sheet for|Battle started|(== )?Turn \d|Go! |\u2606)/i.test(lines[j]); j++) { const l = lines[j], mv = /^- (.+?)\s*$/.exec(l), ab = /^Ability: (.+?)\s*$/.exec(l), last = sets.at(-1); if (mv && last) last.moves.push(mv[1]); else if (ab && last) last.ability = ab[1]; else { const h = /^(?:.*\()?([^()@]+?)\)?(?: @ (.+?))?\s*$/.exec(l.replace(/ \([MF]\)/, "")); if (h && Builder.get(species(h[1])) && (!last || last.moves.length)) sets.push({ name:species(h[1]), item:h[2] || "", ability:"", moves:[], nature:"Serious", sp:[0,0,0,0,0,0] }) } }
      if (sets.length == 6 && sets.every(x => x.moves.length)) G.sides[s].sheet = Builder.pack(sets.map(x => ({ ...x, ability:x.ability || Builder.usual(x.name, []).ability }))); i = j - 1 }
    const P = "((?:[Tt]he opposing )?.+?)", T = "([Yy]our|[Tt]he opposing) (?:team|Pokémon|ally Pokémon)", rules = [], on = (re, f) => rules.push([RegExp("^" + re.replace(/\{P\}/g, P).replace(/\{T\}/g, T) + "$"), f]);
    const who = x => { const s = /^the opposing /i.test(x) ? 1 : 0, nick = s ? x.slice(13) : x, m = G.sides[s].active.find(a => a && a.nick == nick) || g.find(s, nick); if (m) return { s, m };
      // a chat that begins halfway: whoever does something was there already
      const k = G.sides[s].active.indexOf(null); if (k < 0 || G.turn == 0 && !G.sides[s].active.every(a => !a) || !known(nick)) return null; const n = g.enter(s, k, nick, nick, ""); n.came = -1; G.played.pop(); halfway = true; const T = G.turns.at(-1); if (T) g.recast(T); return { s, m:n } }, team = x => /your/i.test(x) ? 0 : 1;
    let halfway = false, act = null, hit = 0, seen = null, ability = "";  // the move going on, what it took away, the last damaged, the last ability shown
    const mon = f => (a, ...rest) => { const w = who(a); return w ? (f(w.m, w.s, ...rest), true) : false }, lost = part => mon(m => g.lose(m, part, true));
    const came = s => (nick, name) => { const S = G.sides[s]; let k = S.active.findIndex(m => m && m.leaving); if (k < 0) k = S.active.findIndex(m => !m); if (k < 0) k = S.active.findIndex(m => m && m.hp <= 0); if (k < 0) return false; const old = S.active[k]; if (old) old.leaving = false; g.enter(s, k, nick, name || nick, ""); return true };
    const sent = s => full => { const m = /^(.+) \(([^()]+)\)$/.exec(full); return m && Builder.get(species(m[2])) ? came(s)(m[1], m[2]) : Builder.get(species(full)) ? came(s)(full, full) : false };
    const leave = m => { m.leaving = true; m.passing = id(m.last) == "batonpass" && m.moved == G.turn; const b = Builder.get(m.name); if ((m.ability || (b && b.a[0])) == "Regenerator" && !m.mega && m.hp > 0 && m.hp < 100) g.gain(m, 33.3) };
    on("(?:== ?)?[Tt](?:urn|URN) (\\d+)(?: ?==)?", n => { if (+n > G.turn) { g.next(+n); act = null } return true });
    on("Go! (.+)!", sent(0)); on(".+ sent out (.+)!", sent(1)); on("(.+), come back!", mon(leave)); on("(.+) went back to .+!", mon(leave));
    on(".+? withdrew (.+)!", n => { const m = G.sides[1].active.find(a => a && a.nick == n); return m ? (leave(m), true) : false });
    on("(.+) was dragged out!", full => { const n = full.replace(/^the opposing /i, "").replace(/ \([^()]+\)$/, ""), s = act && act.s == 0 ? 1 : 0; const S = G.sides[s], k = S.active.indexOf(act && act.goal); if (S.active[k < 0 ? 0 : k]) S.active[k < 0 ? 0 : k].leaving = true; const f = / \(([^()]+)\)$/.exec(full); return came(s)(n, f ? f[1] : n) });
    on("{P} and (.+) switched places!", mon((m, s) => g.swap(s)));
    on("{P} used (.+)!", mon((m, s, v) => { const b = Builder.get(m.name), ok = Builder.dex.moves.includes(v); if (!ok) return; act = { m, s, v }; hit = 0; seen = null; ability = ""; g.move(s, m, v, !b || b.m.some(i => Builder.dex.moves[i] == v)) }));
    on("{P} fainted!", mon((m, s) => g.faint(s, m)));
    on("\\({P} lost ([\\d.]+)% of its health!\\)", mon((m, s, n) => { g.lose(m, +n); if (act && m !== act.m) { hit += +n * bulk(m) / 100; seen = m; act.goal = m } }));
    on("\\[{P}'s (.+)\\]", mon((m, s, a) => { ability = a; const b = Builder.get(m.name); if (b && b.a.includes(a)) m.ability = a; G.by = m }));
    // damage and healing without a number: worked out
    on("{P} was hurt by its burn!", lost(6.25)); on("{P} was hurt by poison!", mon(m => { m.tox = m.status == "tox" ? (m.toxAt == G.turn - 1 ? m.tox + 1 : 1) : 2; m.toxAt = G.turn; g.lose(m, 6.25 * m.tox, true) }));
    on("{P} is buffeted by the (?:sandstorm|hail)!", lost(6.25)); on("{P} lost some of its HP!", mon(m => { g.holds(m, "Life Orb", true); g.lose(m, 10, true) })); on("{P} was hurt by the Rocky Helmet!", lost(16.7)); on("{P} was hurt!", lost(12.5)); on("\\({P} was hurt!\\)", lost(12.5));
    on("{P} was damaged by the recoil!", mon(m => { const v = id(act && act.v); g.lose(m, Math.min(99, 100 * hit * (HALF.has(v) ? .5 : THIRD.has(v) ? .33 : .25) / bulk(m)), true) })); on("\\({P} cut its own HP to power up its move!\\)", lost(50)); on("{P} kept going and crashed!", lost(50));
    on("{P}'s health is sapped by Leech Seed!", lost(12.5)); on("{P} is hurt by Salt Cure!", lost(12.5)); on("{P} is hurt by (?!Salt).+!", lost(12.5)); on("Pointed stones dug into {P}!", lost(12.5)); on("{P} was hurt by the spikes!", lost(12.5)); on("{P} is afflicted by the curse!", lost(25)); on("{P} is tormented!", lost(12.5));
    on("{P} put in a substitute!", mon(m => { m.other.add("Substitute"); g.lose(m, 25, true) })); on("{P}'s substitute faded!", mon(m => m.other.delete("Substitute")));
    on("{P} had its energy drained!", mon(m => { if (act) g.gain(act.m, 100 * hit * (/^(drainingkiss|oblivionwing)$/.test(id(act.v)) ? .75 : .5) / bulk(act.m)) }));
    on("{P} restored a little HP using its (.+)!", mon((m, s, i) => { g.holds(m, i, true); g.gain(m, HEAL[id(i)] || 6.25) }));
    on("{P} restored HP using its (.+)!", mon((m, s, i) => { if (Builder.dex.items.includes(i)) g.holds(m, i, false); g.gain(m, HEAL[id(i)] || 25) })); on("{P}'s HP was restored\\.", mon(m => g.gain(m, 6.25)));
    on("{P} had its HP restored\\.", mon(m => { const v = id(act && act.v), sun = G.open.weather && G.open.weather.kind == "sun"; g.gain(m, HEAL[id(ability)] || HEAL[v] || (/^(moonlight|synthesis|morningsun)$/.test(v) && G.open.weather ? sun ? 66.7 : 25 : 50)); ability = "" })); on("{P} drank down all the matcha that .+ made!", mon(m => g.gain(m, 25))); on("(.+)'s wish came true!", () => true); on("(?:.+ won the battle|Tie between .+)!", () => { G.over = true; return true });
    // status
    on("{P} was burned(?: by the (.+))?!", mon(m => m.status = "brn")); on("{P} was frozen solid!", mon(m => m.status = "frz")); on("{P} is paralyzed, so it may be unable to move!", mon(m => m.status = "par")); on("{P} was poisoned!", mon(m => m.status = "psn")); on("{P} was badly poisoned(?: by the (.+))?!", mon((m, s, i) => { m.status = "tox"; if (i) g.holds(m, i, true) })); on("{P} fell asleep!", mon(m => m.status = "slp"));
    on("{P} slept and became healthy!", mon(m => { m.status = "slp"; m.hp = 100; m.about = false })); on("{P}'s burn was healed!", mon(m => m.status = "")); on("{P} (?:thawed out|was cured of paralysis|was cured of its poisoning|woke up)!", mon(m => m.status = "")); on("{P}'s (.+) (?:healed its burn|defrosted it|cured its paralysis|cured its poison|woke it up|melted the ice)!", mon((m, s, i) => { m.status = ""; if (Builder.dex.items.includes(i)) g.holds(m, i, false) })); on("\\({P} is cured by its Natural Cure!\\)", mon(m => { m.status = ""; m.ability = "Natural Cure" })); on("A (?:bell chimed|soothing aroma wafted through the area)!", () => { if (act) G.sides[act.s].team.forEach(m => m.status = ""); return true });
    // stat stages
    const STAT = "(Attack|Defense|Sp\\. Atk|Sp\\. Def|Special Attack|Special Defense|Speed|accuracy|evasiveness)", up = w => !w ? 1 : /drastically|severely/.test(w) ? 3 : 2;
    on(`{P}'s ${STAT} rose(?: (sharply|drastically))?!`, mon((m, s, st, w) => g.boost(m, STATS[st.toLowerCase()], up(w)))); on(`{P}'s ${STAT} (?:(harshly|severely) )?fell!`, mon((m, s, st, w) => g.boost(m, STATS[st.toLowerCase()], -up(w))));
    on(`The (.+?) (?:(sharply|drastically) )?raised {P}'s ${STAT}!`, (i, w, p, st) => { const x = who(p); if (!x) return false; g.boost(x.m, STATS[st.toLowerCase()], up(w)); g.holds(x.m, i, false); return true }); on(`The (.+?) (?:(harshly|drastically) )?lowered {P}'s ${STAT}!`, (i, w, p, st) => { const x = who(p); if (!x) return false; g.boost(x.m, STATS[st.toLowerCase()], -up(w)); return true });
    on("{P} cut its own HP and maximized its Attack!", mon(m => { m.boosts.atk = 6; g.lose(m, 50, true) })); on("{P} maxed its Attack!", mon(m => m.boosts.atk = 6)); on("{P} returned its stats to normal using its White Herb!", mon(m => { for (const k in m.boosts) m.boosts[k] = Math.max(0, m.boosts[k]); g.holds(m, "White Herb", false) })); on("{P}'s stat changes were removed!", mon(m => m.boosts = {})); on("All stat changes were eliminated!", () => { G.sides.forEach(S => S.active.forEach(m => m && (m.boosts = {}))); return true }); on("All stat changes on {P} were inverted!", mon(m => { for (const k in m.boosts) m.boosts[k] = -m.boosts[k] })); on("{P} copied {P}'s stat changes!", (a, b) => { const x = who(a), y = who(b); if (!x || !y) return false; x.m.boosts = { ...y.m.boosts }; return true });
    // items
    on("\\({P} (?:ate|used) its (.+)!\\)", mon((m, s, i) => g.holds(m, i, false))); on("{P}'s (.+) lessened the damage it took!", mon((m, s, i) => g.holds(m, i, false))); on("{P} hung on using its Focus Sash!", mon(m => g.holds(m, "Focus Sash", false))); on("{P} hung on using its (.+)!", mon((m, s, i) => g.holds(m, i, true))); on("{P}'s Air Balloon popped!", mon(m => g.holds(m, "Air Balloon", false))); on("{P} floats in the air with its Air Balloon!", mon(m => g.holds(m, "Air Balloon", true))); on("{P} (?:cured its infatuation|became fully charged|is switched out) (?:using its|due to its|with the|by the) (.+)!", mon((m, s, i) => g.holds(m, i, false)));
    on("{P} (?:knocked off|corroded) {P}'s (.+)!", (a, b, i) => { const x = who(b); if (!x) return false; g.holds(x.m, i, false); return true }); on("{P}'s (.+) was burned up!", mon((m, s, i) => g.holds(m, i, false))); on("{P} flung its (.+)!", mon((m, s, i) => g.holds(m, i, false))); on("{P} lost its (.+)!", mon((m, s, i) => g.holds(m, i, false))); on("{P} stole {P}'s (.+)!", (a, b, i) => { const x = who(a), y = who(b); if (!y) return false; g.holds(y.m, i, false); if (x) { x.m.item = i; x.m.has = true } return true }); on("{P} stole and ate its target's (.+)!", mon((m, s, i) => { if (seen) g.holds(seen, i, false) })); on("{P} obtained (.+)\\.", mon((m, s, i) => { m.item = i; m.has = true })); on("{P} (?:found|harvested) one (.+)!", mon((m, s, i) => g.holds(m, i, true))); on("{P} frisked {P} and found its (.+)!", (a, b, i) => { const x = who(b); if (!x) return false; g.holds(x.m, i, true); return true }); on("{P} is about to be attacked by its (.+)!", mon((m, s, i) => g.holds(m, i, true)));
    on("{P}'s (.+) is reacting to .+!", mon((m, s, i) => g.holds(m, i, true))); on("{P} has Mega Evolved into Mega (.+)!", mon((m, s) => g.mega(s, m, "")));
    // the field
    for (const [re, w] of [["The sunlight turned (?:extremely )?harsh!", "sun"], ["It started to rain!", "rain"], ["A sandstorm kicked up!", "sand"], ["It started to (?:snow|hail)!", "snow"]]) on(re, () => { g.weather(w, G.by || (act && act.m)); return true });
    on("(?:The (?:extremely )?harsh sunlight faded|The rain stopped|The sandstorm subsided|The (?:snow|hail) stopped)[.!]", () => { g.weather(""); return true });
    for (const [re, t] of [["An electric current ran across the battlefield!", "electric"], ["Grass grew to cover the battlefield!", "grassy"], ["Mist swirled around the battlefield!", "misty"], ["The battlefield got weird!", "psychic"]]) on(re, () => { g.terrain(t, G.by || (act && act.m)); return true }); on("The (?:electricity|grass|mist|weirdness) disappeared from the battlefield[.!]", () => { g.terrain(""); return true });
    on("{P} twisted the dimensions!", () => { g.room(true); return true }); on("The twisted dimensions returned to normal!", () => { g.room(false); return true });
    on("The Tailwind blew from behind {T}!", x => { g.side(team(x), "tailwind", true); return true }); on("{T}'s Tailwind petered out!", x => { g.side(team(x), "tailwind", false); return true });
    for (const [n, c] of [["Reflect", "reflect"], ["Light Screen", "lightscreen"], ["Aurora Veil", "auroraveil"]]) { on(`${n} made {T} stronger against .+!`, x => { g.side(team(x), c, true, act && act.m); return true }); on(`{T}'s ${n} wore off!`, x => { g.side(team(x), c, false); return true }) } on("{P} shattered {T}'s protections!", (a, x) => { for (const c of ["reflect","lightscreen","auroraveil"]) g.side(team(x), c, false); return true });
    // on one Pokémon
    on("{P} must do an encore!", mon(m => g.encore(m))); on("{P}'s encore ended!", mon(m => m.encore = null)); on("{P}'s (.+) was disabled!", mon((m, s, v) => g.disable(m, v, ability == "Cursed Body"))); on("{P}'s move is no longer disabled!", mon(m => m.disable = null)); on("{P}'s perish count fell to (\\d)[.!]", mon((m, s, n) => m.perish = +n));
    for (const [re, e] of [["{P} became confused(?: due to fatigue)?!", "confusion"], ["{P} fell for the taunt!", "Taunt"], ["{P} was seeded!", "Leech Seed"], ["{P} grew drowsy!", "Yawn"], ["{P} is being salt cured!", "Salt Cure"]]) on(re, mon(m => m.other.add(e))); on("{P} snapped out of its confusion!", mon(m => m.other.delete("confusion"))); on("{P} shook off the taunt!", mon(m => m.other.delete("Taunt"))); on("{P} was freed from Leech Seed!", mon(m => m.other.delete("Leech Seed")));
    on("{P} (?:flinched and couldn't move|is paralyzed! It can't move|must recharge|is immobilized by love)!", mon(m => m.moved = G.turn)); on("{P} is (?:fast asleep\\.|frozen solid!)", mon(m => m.moved = G.turn));
    for (const l of lines) { G.sides.forEach(S => {}); for (const [re, f] of rules) { const m = re.exec(l); if (m && f(...m.slice(1)) !== false) break } if (!/^\[/.test(l)) { if (!/^(The sunlight|It started|A sandstorm|An electric|Grass grew|Mist swirled|The battlefield)/.test(l)) G.by = null } }
    const d = g.done(false, live); d.halfway = halfway; return d }

  // live: the opponent is a bot, or knows; then a battle that is still going on may be read too, unless it is rated
  function read(text, live = false) {
    text = text.replace(/\r/g, ""); const html = /<script[^>]*class="battle-log-data"[^>]*>([\s\S]*?)<\/script>/.exec(text); if (html) text = html[1].replace(/\\\//g, "/");
    if (/^\s*https?:\/\/\S+\s*$/.test(text)) throw Error(/replay/.test(text) ? "This page can't open links. Open the replay with .log behind its address, copy everything and paste that." : "This page can't open links. Copy the text of the battle and paste that.");
    if (!text.trim()) throw Error("Paste the battle first.");
    return /^\|(switch|turn|move|player)\|/m.test(text) ? log(text, live) : chat(text, live) }
  return { read, species, same };
})();
