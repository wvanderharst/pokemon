//! The analysis board's engine: battles kept by number, driven by one text call (`run`).
//! A call is words split by tabs, the answer is JSON or, after `!`, what went wrong.

use std::cell::RefCell;
use std::fmt::Write;

use pikapro::rng::BattleRng;
use pikapro::state::{Boosts, SideCondition, Status, Terrain, Volatiles, Weather};
use pikapro::{Battle, Choice, Format, Request, Seed, SideId, SlotAction, Target};
use pikapro_protocol::js::json_string as js;
use pikapro_protocol::{Perspective, pack_team};
use pikapro_py::game::{Game, format_by_id, parse_team};
use pikapro_py::vgcbot_net::Brain;
use pikapro_rl::baselines::SimpleHeuristicsPolicy;
use pikapro_rl::policy::Policy;
use pikapro_view::{OwnOverlay, OwnTeam, PlayerView, PublicTracker, ViewConfig};

const FORMAT: &str = "championsvgc";
type Res = Result<String, String>;

thread_local!(static BRAIN: RefCell<Option<Brain>> = const { RefCell::new(None) });
thread_local!(static GAMES: RefCell<Vec<Option<Game>>> = const { RefCell::new(Vec::new()) });

fn format() -> Result<Format, String> {
    format_by_id(FORMAT)
}

fn side(x: &str) -> Result<SideId, String> {
    SideId::BOTH.get(x.parse::<usize>().unwrap_or(9)).copied().ok_or_else(|| format!("no side {x}"))
}

fn n<T: std::str::FromStr>(x: &str) -> Result<T, String> {
    x.parse().map_err(|_| format!("not a number: {x}"))
}

fn keep(g: Game) -> Res {
    GAMES.with_borrow_mut(|v| {
        if v.is_empty() {
            v.push(None); // the page counts from 1
        }
        v.push(Some(g));
        Ok((v.len() - 1).to_string())
    })
}

fn kind(b: &Battle, s: SideId) -> &'static str {
    match b.request(s) {
        Request::Wait => "wait",
        Request::TeamPreview { .. } => "team_preview",
        Request::Move => "move",
        _ => "force_switch",
    }
}

fn status(s: Status) -> &'static str {
    match s {
        Status::None => "",
        Status::Burn => "brn",
        Status::Paralysis => "par",
        Status::Poison => "psn",
        Status::Toxic { .. } => "tox",
        Status::Sleep { .. } => "slp",
        Status::Freeze { .. } => "frz",
    }
}

fn weather(w: &str) -> Option<Weather> {
    Some(match w {
        "sun" => Weather::Sun,
        "rain" => Weather::Rain,
        "sand" => Weather::Sand,
        "snow" => Weather::Snow,
        _ => return None,
    })
}

fn terrain(t: &str) -> Option<Terrain> {
    Some(match t {
        "electric" => Terrain::Electric,
        "grassy" => Terrain::Grassy,
        "misty" => Terrain::Misty,
        "psychic" => Terrain::Psychic,
        _ => return None,
    })
}

/// All the page shows of a battle.
fn info(g: &Game) -> String {
    let (b, st) = (&g.battle, g.battle.state());
    let dex = b.format().dex;
    let mut o = format!("{{\"turn\":{},\"over\":{},\"events\":{}", b.turn(), b.is_over(), b.events().len());
    let winner = b.result().and_then(|r| r.winner).map_or("null".into(), |w| w.index().to_string());
    let f = &st.field;
    let _ = write!(
        o,
        ",\"winner\":{winner},\"weather\":[{},{}],\"terrain\":[{},{}],\"trickroom\":{},\"sides\":[",
        js(&f.weather.map_or(String::new(), |w| format!("{w:?}").to_lowercase())),
        f.weather_turns,
        js(&f.terrain.map_or(String::new(), |t| format!("{t:?}").to_lowercase())),
        f.terrain_turns,
        f.trick_room_turns
    );
    for s in SideId::BOTH {
        let x = st.side(s);
        let active: Vec<String> = x.active[..2]
            .iter()
            .map(|p| p.map(|p| &x.team[p as usize]).filter(|m| m.hp > 0).map_or("null".into(), |m| m.id.to_string()))
            .collect();
        let c = &x.conditions;
        let _ = write!(
            o,
            "{}{{\"kind\":\"{}\",\"active\":[{}],\"conditions\":{{\"tailwind\":{},\"reflect\":{},\"lightscreen\":{},\"auroraveil\":{}}},\"team\":[",
            if s.index() == 1 { "," } else { "" },
            kind(b, s),
            active.join(","),
            c.tailwind,
            c.reflect,
            c.light_screen,
            c.aurora_veil
        );
        for (k, m) in x.team.iter().enumerate() {
            let slot = |id| m.moves.iter().position(|v| v.id == id).map_or("null".into(), |k| k.to_string());
            let v = &m.volatile_counters;
            let lock = |id, turns: u8| if turns > 0 { format!("[{},{turns}]", slot(id)) } else { "null".into() };
            let q = &m.boosts;
            let _ = write!(
                o,
                "{}{{\"id\":{},\"name\":{},\"hp\":{},\"max\":{},\"status\":\"{}\",\"item\":{},\"turns\":{},\"last\":{},\"encore\":{},\"disable\":{},\"perish\":{},\"boosts\":{{\"atk\":{},\"def\":{},\"spa\":{},\"spd\":{},\"spe\":{},\"accuracy\":{},\"evasion\":{}}}}}",
                if k > 0 { "," } else { "" },
                m.id,
                js(dex.species(m.species).name),
                m.hp,
                m.max_hp(),
                status(m.status),
                m.item.is_some(),
                m.active_turns,
                m.last_move.map_or("null".into(), slot),
                lock(v.encore_move, v.encore),
                lock(v.disable_move, v.disable),
                v.perish_song,
                q.atk,
                q.def,
                q.spa,
                q.spd,
                q.spe,
                q.accuracy,
                q.evasion
            );
        }
        o.push_str("]}");
    }
    o.push_str("]}");
    o
}

fn name(g: &Game, s: SideId, slot: usize) -> &'static str {
    g.battle.state().side(s).active(slot).map_or("?", |m| g.battle.format().dex.species(m.species).name)
}

/// One slot's action as Showdown writes it.
fn text(a: &SlotAction) -> String {
    pikapro_protocol::format_choice(&Choice::single(*a), 2).split(',').next().unwrap_or("pass").trim().to_string()
}

fn label(g: &Game, s: SideId, slot: usize, a: &SlotAction) -> String {
    let (st, dex) = (g.battle.state().side(s), g.battle.format().dex);
    let gone = st.active(slot).is_none_or(|m| m.hp == 0);
    match *a {
        SlotAction::Pass => "Nothing".into(),
        SlotAction::Switch(p) => {
            let to = dex.species(st.team[p as usize].species).name;
            if gone { format!("{to} comes in") } else { format!("{} switches to {to}", name(g, s, slot)) }
        }
        SlotAction::Move { index, target, gimmick } => {
            let m = st.active(slot).and_then(|m| m.moves.get(index as usize)).map_or("?", |v| dex.move_(v.id).name);
            let mut o = format!("{} {m}{}", name(g, s, slot), if gimmick.is_some() { " (Mega)" } else { "" });
            match target {
                Some(Target::Foe(k)) => { let _ = write!(o, " on {}", name(g, SideId::BOTH[1 - s.index()], k as usize)); }
                Some(Target::Ally(k)) if k as usize != slot => { let _ = write!(o, " on its partner {}", name(g, s, k as usize)); }
                _ => {}
            }
            o
        }
    }
}

/// The heuristic's reading of a battle, kept up to date as it goes on.
struct Watch {
    tracker: PublicTracker,
    seen: usize,
    team: [OwnTeam; 2],
}

impl Watch {
    fn new(g: &Game) -> Watch {
        Watch { tracker: PublicTracker::new(ViewConfig::new(g.battle.format())), seen: 0, team: g.team }
    }

    fn choose(&mut self, b: &Battle, s: SideId, rng: &mut BattleRng) -> Choice {
        let events = b.events();
        self.tracker.apply_all(&events[self.seen..]);
        self.seen = events.len();
        let own = OwnOverlay::from_battle(b, s);
        let team = &mut self.team[s.index()];
        team.observe(&own);
        let view = PlayerView::new(s, &self.tracker, &own).with_team(team);
        SimpleHeuristicsPolicy::new().choose(&view, b.legal_actions(s), rng)
    }
}

/// How many of `games` the first side wins when both sides go on as the heuristic does; ties are half.
/// `hidden`: benched Pokémon of the second side that are only a guess, drawn again in each.
fn playouts(g: &Game, games: u64, seed: u64, hidden: &[u8]) -> f64 {
    let mut won = 0.0;
    let foe = &g.sheets[1].team.sets;
    for k in 0..games {
        let mut rng = BattleRng::new(Seed::fast(seed ^ (k + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let mut b = g.battle.fork(Seed::fast(((rng.next_u32() as u64) << 32) | rng.next_u32() as u64));
        let known: Vec<u8> = b.state().side(SideId::P2).team.iter().map(|m| m.id).filter(|i| !hidden.contains(i)).collect();
        let mut pool: Vec<u8> = (0..foe.len() as u8).filter(|i| !known.contains(i)).collect();
        rng.shuffle(&mut pool);
        pool.truncate(hidden.len());
        let (out, new): (Vec<u8>, Vec<u8>) =
            (hidden.iter().copied().filter(|i| !pool.contains(i)).collect(), pool.iter().copied().filter(|i| !hidden.contains(i)).collect());
        for (&o, &i) in out.iter().zip(&new) {
            b.swap_member(SideId::P2, o, &foe[i as usize], i);
        }
        won += finish(g, b, &mut rng).0;
    }
    won / games.max(1) as f64
}

/// Plays `b` (of game `g`) to its end as the heuristic does: 1 if the first side wins, 0.5 for a tie; and the last turn.
fn finish(g: &Game, mut b: Battle, rng: &mut BattleRng) -> (f64, u32) {
        let mut w = Watch::new(g);
        for _ in 0..400 {
            if b.is_over() {
                break;
            }
            for s in SideId::BOTH {
                if !b.is_over() && b.request(s) != Request::Wait {
                    let c = w.choose(&b, s, rng);
                    if b.submit(s, c).is_err() {
                        let c = b.legal_actions(s).sample(rng);
                        let _ = b.submit(s, c);
                    }
                }
            }
        }
        let won = match b.result().and_then(|r| r.winner) {
            Some(SideId::P1) => 1.0,
            Some(_) => 0.0,
            None => 0.5,
        };
        (won, b.turn().into())
}

/// Late in a battle: how it ends when both sides go on as the heuristic does, and how much that counts against
/// the network's estimate. The weights are measured (456 games of the network against itself): with two
/// or more Pokémon against the last one the side ahead won 99%, where the network says 94%. A win counts a little
/// less for every turn it takes, so that of two sure wins the quick one is taken.
fn late(g: &Game, games: u64) -> Option<(f64, f64)> {
    let left = SideId::BOTH.map(|s| g.battle.state().side(s).team.iter().filter(|m| m.hp > 0).count());
    let (few, gap) = (left[0].min(left[1]), left[0].abs_diff(left[1]));
    let weight = match (few, gap) { (1, 2..) => 0.9, (1, _) => 0.5, (2, _) => 0.25, _ => return None };
    let (mut won, turn) = (0.0, u32::from(g.battle.turn()));
    for k in 0..games {
        let mut rng = BattleRng::new(Seed::fast((k + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let mut b = g.battle.fork(Seed::fast(rng.next_u32() as u64));
        b.set_average(false); // and none of the search's arranged luck
        let (p, end) = finish(g, b, &mut rng);
        won += 0.5 + (p - 0.5) * (1.0 - 0.004 * f64::from(end.saturating_sub(turn).min(25)));
    }
    Some((won / games as f64, weight))
}

/// At team preview: for each of the first side's orders ("1, 2, 3, 4") and each of the second's, the games of
/// `games` that the first side wins, row by row.
fn leads(g: &Game, ours: &[&str], theirs: &[&str], games: usize, seed: u64) -> Result<Vec<f64>, String> {
    let parse = |s: SideId, x: &[&str]| x.iter().map(|o| g.parse_choice(s, &format!("team {o}"))).collect::<Result<Vec<_>, _>>();
    let (ours, theirs) = (parse(SideId::P1, ours)?, parse(SideId::P2, theirs)?);
    let mut rng = BattleRng::new(Seed::fast(seed));
    let mut out = Vec::with_capacity(ours.len() * theirs.len());
    for &a in &ours {
        for &c in &theirs {
            let mut won = 0.0;
            for _ in 0..games {
                let mut b = g.battle.fork(Seed::fast(((rng.next_u32() as u64) << 32) | rng.next_u32() as u64));
                b.submit(SideId::P1, a).map_err(|e| e.to_string())?;
                b.submit(SideId::P2, c).map_err(|e| e.to_string())?;
                won += finish(g, b, &mut rng).0;
            }
            out.push(won);
        }
    }
    Ok(out)
}

fn grid<T: Copy + Default>(x: &str, f: impl Fn(u8) -> T) -> Result<[[T; 6]; 2], String> {
    let mut o = [[T::default(); 6]; 2];
    for (k, v) in x.split(',').enumerate().take(12) {
        o[k / 6][k % 6] = f(n(v)?);
    }
    Ok(o)
}

pub fn run(call: &str) -> Res {
    let a: Vec<&str> = call.split('\t').collect();
    let at = |k: usize| a.get(k).copied().unwrap_or("");
    match at(0) {
        "team" => {
            let f = format()?;
            let sheet = parse_team(at(1), &f)?;
            let mons: Vec<String> = sheet
                .team
                .sets
                .iter()
                .map(|s| {
                    let item = s.item.map(|i| f.dex.item(i));
                    let moves: Vec<String> = s.moves.iter().map(|&m| js(f.dex.move_(m).name)).collect();
                    format!(
                        "{{\"name\":{},\"item\":{},\"mega\":{},\"moves\":[{}]}}",
                        js(f.dex.species(s.species).name),
                        js(item.map_or("", |i| i.name)),
                        item.is_some_and(|i| i.mega.iter().any(|&(x, _)| x == s.species)),
                        moves.join(",")
                    )
                })
                .collect();
            return Ok(format!("{{\"packed\":{},\"mons\":[{}]}}", js(&pack_team(&sheet, &f)), mons.join(",")));
        }
        "new" => {
            let f = format()?;
            let sheets = [parse_team(at(1), &f)?, parse_team(at(2), &f)?];
            return keep(Game::new(f, sheets, Seed::fast(n(at(3))?), true)?);
        }
        _ => {}
    }
    let id: usize = n(at(1))?;
    if at(0) == "fork" {
        let g = GAMES.with_borrow(|v| v.get(id).cloned().flatten()).ok_or("gone")?;
        let mut g = g;
        g.battle = g.battle.fork(Seed::fast(n(at(2))?));
        return keep(g);
    }
    GAMES.with_borrow_mut(|v| {
        let slot = v.get_mut(id).ok_or("gone")?;
        if at(0) == "drop" {
            *slot = None;
            return Ok(String::new());
        }
        let g = slot.as_mut().ok_or("gone")?;
        let b = &mut g.battle;
        let ok = |x: bool| Ok(x.to_string());
        match at(0) {
            "info" => Ok(info(g)),
            "submit" => g.submit_text(side(at(2))?, at(3)).map(|p| (p == pikapro::Progress::Resolved).to_string()),
            "request" => Ok(g.request_json(side(at(2))?)),
            "log" => {
                let lines: Vec<String> = g.log(Perspective::Omniscient, n(at(2))?).iter().map(|l| js(l)).collect();
                Ok(format!("[{}]", lines.join(",")))
            }
            "options" => {
                let s = side(at(2))?;
                let rows: Vec<String> = (0..2)
                    .map(|k| {
                        let acts = g.battle.legal_actions(s).slot(k);
                        let x: Vec<String> = acts
                            .iter()
                            .map(|x| format!("{{\"id\":{},\"label\":{}}}", js(&text(x)), js(&label(g, s, k, x))))
                            .collect();
                        format!("[{}]", x.join(","))
                    })
                    .collect();
                Ok(format!("[{}]", rows.join(",")))
            }
            "heuristic" => {
                let (s, seed) = (side(at(2))?, n(at(3))?);
                let c = Watch::new(g).choose(&g.battle, s, &mut BattleRng::new(Seed::fast(seed)));
                let Choice::Actions(x) = c else { return Err("no moves to choose here".into()) };
                let o: Vec<String> = (0..2)
                    .map(|k| {
                        let a = x[k];
                        format!("{{\"id\":{},\"label\":{}}}", js(&text(&a)), js(&label(g, s, k, &a)))
                    })
                    .collect();
                Ok(format!("[{}]", o.join(",")))
            }
            "playouts" => {
                let hidden: Vec<u8> = at(4).split(',').filter_map(|x| x.parse().ok()).collect();
                Ok(playouts(g, n(at(2))?, n(at(3))?, &hidden).to_string())
            }
            "leads" => {
                let orders = |k: usize| at(k).split(';').filter(|x| !x.is_empty()).collect::<Vec<_>>();
                let w = leads(g, &orders(2), &orders(3), n(at(4))?, n(at(5))?)?;
                Ok(format!("[{}]", w.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")))
            }
            "think" => with_brain(|n| {
                let s = side(at(2))?;
                let (win, list) = n.options(g, s.index())?;
                let rows: Vec<String> = list
                    .iter()
                    .map(|o| {
                        let slots: Vec<String> = match g.parse_choice(s, &o.text) {
                            Ok(Choice::Actions(x)) => {
                                (0..2).map(|k| format!("{{\"id\":{},\"label\":{}}}", js(&text(&x[k])), js(&label(g, s, k, &x[k])))).collect()
                            }
                            _ => Vec::new(), // the engine refuses it
                        };
                        format!(
                            "{{\"acts\":[{},{}],\"chance\":{},\"text\":{},\"ownGoal\":{},\"slots\":[{}]}}",
                            o.acts[0], o.acts[1], o.chance, js(&o.text), o.own_goal, slots.join(",")
                        )
                    })
                    .collect();
                Ok(format!("{{\"win\":{win},\"moves\":[{}]}}", rows.join(",")))
            }),
            "lineups" => with_brain(|n| {
                let (win, list) = n.lineups(g, side(at(2))?.index())?;
                let rows: Vec<String> = list.iter().map(|(p, c)| format!("{{\"four\":{p:?},\"chance\":{c}}}")).collect();
                Ok(format!("{{\"win\":{win},\"list\":[{}]}}", rows.join(",")))
            }),
            "cells" => with_brain(|n_| {
                // side, our choices, theirs, how (scan, count, dice), seed
                let list = |k: usize| at(k).split(';').filter(|x| !x.is_empty()).collect::<Vec<_>>();
                let v = n_.cells(g, side(at(2))?.index(), &list(3), &list(4), at(5) == "count", at(5) == "scan", n(at(6))?, &|g| if at(7) == "late" { late(g, 24) } else { None })?;
                Ok(format!("[{}]", v.iter().map(|x| if x.is_nan() { "null".into() } else { x.to_string() }).collect::<Vec<_>>().join(",")))
            }),
            "show" => {
                // side, id, hp or "", status or "-", seven stages or "", item: "" none, "-" as it is
                let (s, m): (_, u8) = (side(at(2))?, n(at(3))?);
                let now = b.state().side(s).team.iter().find(|x| x.id == m).map(|x| status(x.status));
                let st = match at(5) {
                    "-" => None,
                    x if Some(x) == now => None,
                    "" => Some(Status::None),
                    "brn" => Some(Status::Burn),
                    "par" => Some(Status::Paralysis),
                    "psn" => Some(Status::Poison),
                    "tox" => Some(Status::Toxic { counter: 0 }),
                    "slp" => Some(Status::Sleep { turns: 2 }),
                    "frz" => Some(Status::Freeze { turns: 3 }),
                    x => return Err(format!("unknown status {x}")),
                };
                let q: Vec<i8> = at(6).split(',').filter_map(|x| x.parse().ok()).collect();
                let q = (q.len() == 7).then(|| Boosts { atk: q[0], def: q[1], spa: q[2], spd: q[3], spe: q[4], accuracy: q[5], evasion: q[6] });
                let item = match at(7) {
                    "-" => None,
                    "" => Some(None),
                    "own" => Some(g.sheets[s.index()].team.sets.get(m as usize).and_then(|x| x.item)),
                    x => return Err(format!("unknown item {x}")),
                };
                ok(b.show_mon(s, m, at(4).parse().ok(), st, q, item))
            }
            "weather" => { b.set_weather(weather(at(2)).map(|w| (w, n(at(3)).unwrap_or(0)))); ok(true) }
            "terrain" => { b.set_terrain(terrain(at(2)).map(|t| (t, n(at(3)).unwrap_or(0)))); ok(true) }
            "trickroom" => { b.set_trick_room(n(at(2))?); ok(true) }
            "condition" => {
                let c = match at(3) {
                    "tailwind" => SideCondition::Tailwind,
                    "reflect" => SideCondition::Reflect,
                    "lightscreen" => SideCondition::LightScreen,
                    "auroraveil" => SideCondition::AuroraVeil,
                    x => return Err(format!("unknown condition {x}")),
                };
                b.set_side_condition(side(at(2))?, c, n(at(4))?);
                ok(true)
            }
            "volatile" => {
                let (s, m): (_, u8) = (side(at(2))?, n(at(3))?);
                let what = match at(4) {
                    "encore" => Volatiles::ENCORE,
                    "disable" => Volatiles::DISABLE,
                    _ => Volatiles::PERISH_SONG,
                };
                let mv = at(6).parse::<usize>().ok().and_then(|k| b.state().side(s).team.iter().find(|x| x.id == m)?.moves.get(k).map(|v| v.id));
                ok(b.set_volatile(s, m, what, mv, n(at(5))?))
            }
            "average" => { b.set_average(at(2) == "1"); ok(true) }
            "quiet" => { b.set_fate((at(2) == "1").then_some([[2; 6]; 2])); ok(true) }
            "doom" => { b.set_fate_doom(grid(at(2), |x| x > 0)?); ok(true) }
            "act" => { b.set_fate_act(grid(at(2), |x| x)?); ok(true) }
            "swap" => {
                let (s, out, new): (_, u8, usize) = (side(at(2))?, n(at(3))?, n(at(4))?);
                let set = g.sheets[s.index()].team.sets.get(new).cloned().ok_or("no such Pokémon")?;
                ok(g.battle.swap_member(s, out, &set, new as u8))
            }
            x => Err(format!("unknown call {x}")),
        }
    })
}

fn with_brain(f: impl FnOnce(&Brain) -> Res) -> Res {
    BRAIN.with_borrow(|b| f(b.as_ref().ok_or("the network is not loaded")?))
}

/// Reads the network's file, written at `p` (from `room(len)`, given back here): 1 if it could be used.
///
/// # Safety
/// `p` is `room(len)`'s, and used once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brain(p: *mut u8, len: usize) -> i32 {
    // SAFETY: the caller's promise.
    let file = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, len)) };
    match Brain::load(&file) {
        Ok(b) => { BRAIN.set(Some(b)); 1 }
        Err(_) => 0,
    }
}

/// Memory for a call's text.
#[unsafe(no_mangle)]
pub extern "C" fn room(len: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; len].into_boxed_slice()).cast()
}

/// Runs the call written at `p` (from `room(len)`, given back here); the answer: its length (4 bytes), then
/// its text, good until the next call.
///
/// # Safety
/// `p` is `room(len)`'s, and used once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn call(p: *mut u8, len: usize) -> *const u8 {
    thread_local!(static OUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) });
    // SAFETY: the caller's promise.
    let text = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, len)) };
    let out = run(&String::from_utf8_lossy(&text)).unwrap_or_else(|e| format!("!{e}"));
    OUT.with_borrow_mut(|o| {
        o.clear();
        o.extend((out.len() as u32).to_le_bytes());
        o.extend(out.as_bytes());
        o.as_ptr()
    })
}
