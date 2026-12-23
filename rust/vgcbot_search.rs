//! vgcbot's counted search (`vgcbot/counted.py`) between two calls of the network.
//!
//! The search plays every pairing of our options and the opponent's in copies of the
//! battle. Python asks the network; everything else happens here, on several threads:
//! copying the battle, submitting the choices, reading the log, counting the chance
//! that a hit knocks out (`Tracker::faint_chances`), starting the copies those chances
//! ask for, and writing the network's inputs.
//!
//!     s = VgcSearch(tables, threads)
//!     s.add(battle, belief_p1, belief_p2, side, our choices, their choices, seeds)
//!     batch = s.step()                 # the positions where the network must choose, stacked
//!     while batch is not None:
//!         batch = s.step(a1, a2)       # its choices, in the same order
//!     s.leaves()                       # [(node, ours, theirs, weight, result or None)]
//!     s.values(both)                   # the unfinished battles' inputs for the value head
//!
//! Built into pikapro's Python module by `scripts/build_pikapro.sh` (this file goes in
//! `crates/pikapro-py/src/`). tests/test_rust_search.py holds it against the Python search.

#[cfg(feature = "python")]
use std::sync::{Arc, Mutex};

#[cfg(feature = "python")]
use numpy::{Element, PyArray1, PyArrayMethods, PyReadonlyArray2};
use pikapro::{Progress, Request, Seed, SideId};
use pikapro_protocol::Perspective;
#[cfg(feature = "python")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyDict;

use crate::game::Game;
#[cfg(feature = "python")]
use crate::python::PyBattle;
use crate::vgcbot_belief::{DMG_F, EST_F, Key, Names, ObsView, Tracker};
#[cfg(feature = "python")]
use crate::vgcbot_belief::VgcBelief;
use crate::vgcbot_obs::{N_MOVES, Obs, Shown, VgcTables};
#[cfg(feature = "python")]
use crate::vgcbot_obs::{FIELD_F, MON_F, MOVE_F, N_ACTIONS, N_TOKENS};

const LOW: f64 = 0.03;
const HIGH: f64 = 0.97;
const MAX_ROUNDS: usize = 200;

const SIDES: [SideId; 2] = SideId::BOTH;

/// What the network reads: the observation, est_x and dmg_x.
pub(crate) struct Input {
    pub(crate) obs: Obs,
    pub(crate) est: Vec<[f32; EST_F]>,
    pub(crate) dmg: Vec<[[f32; DMG_F]; N_MOVES]>,
}

/// A battle with what both players know of it.
#[derive(Clone)]
pub(crate) struct Known {
    pub(crate) game: Game,
    pub(crate) shown: Shown,
    pub(crate) belief: [Tracker; 2],
    pub(crate) read: [usize; 2], // events each belief has read
}

impl Known {
    /// Brings seat `s`'s belief up to date: only when its input is asked for.
    fn learn(&mut self, s: usize) {
        let n = self.game.battle.events().len();
        if n > self.read[s] {
            self.belief[s].extend(&self.game.log(Perspective::Player(SIDES[s]), self.read[s]));
            self.read[s] = n;
        }
    }

    pub(crate) fn input(&mut self, s: usize, t: &VgcTables) -> Input {
        self.shown.sync(&self.game, t);
        self.learn(s);
        let obs = self.shown.observe(&self.game, SIDES[s], t);
        let tera = self.belief[s].tera();
        let (est, dmg) = self.belief[s].derive(&ObsView::of(&obs, tera));
        Input { obs, est, dmg }
    }

    fn turn(&self) -> u16 {
        self.game.battle.turn()
    }
}

/// vgcbot.fast.choice: the Showdown choice for the network's actions.
pub(crate) fn choice(o: &Obs, a: [i64; 2]) -> String {
    let slot = |pos: usize| -> String {
        let a = a[pos];
        if a <= 0 {
            return "pass".into();
        }
        if a <= 6 {
            let p = o.switch_pos[a as usize - 1];
            return if p > 0 { format!("switch {p}") } else { "pass".into() };
        }
        let r = a - 7;
        let (gimmick, mv, target) = (r / 20, ((r % 20) / 5) as usize, r % 5 - 2);
        if o.locked[pos] {
            return if gimmick == 4 { "move 1 terastallize".into() } else { "move 1".into() };
        }
        let mut out = format!("move {}", o.move_slot[pos][mv].max(1));
        let target = if target != 0 { target } else { o.default_target[pos][mv] };
        if target != 0 {
            out += &format!(" {target}");
        }
        match gimmick {
            1 => out += " mega",
            4 => out += " terastallize",
            _ => {}
        }
        out
    };
    format!("{}, {}", slot(0), slot(1))
}

/// One copy, played until `side`'s next turn decision or the end.
pub(crate) struct Job {
    pub(crate) k: Known,
    pub(crate) side: usize,
    pub(crate) start: u16,
    pub(crate) first: [Option<String>; 2],
    pub(crate) need: [bool; 2],
    pub(crate) resolved: bool,
    pub(crate) done: bool,
    pub(crate) failed: bool,
    pub(crate) rounds: usize,
    pub(crate) asks: Vec<(usize, Input)>, // what the network must choose before it goes on
}

impl Job {
    fn new(node: &Node, ours: &str, theirs: &str, seed: u64, fate: Option<[[u8; 6]; 2]>) -> Job {
        let mut k = node.k.clone();
        k.game.battle = node.k.game.battle.fork(Seed::fast(seed));
        if fate.is_some() {
            k.game.battle.set_fate(fate);
        }
        let mut first = [None, None];
        first[node.side] = Some(ours.to_string());
        first[1 - node.side] = Some(theirs.to_string());
        let mut j = Job {
            start: k.turn(),
            k,
            side: node.side,
            first,
            need: [false; 2],
            resolved: false,
            done: false,
            failed: false,
            rounds: 0,
            asks: Vec::new(),
        };
        j.owed();
        j
    }

    fn request(&self, s: usize) -> Request {
        self.k.game.battle.request(SIDES[s])
    }

    fn owed(&mut self) {
        for s in 0..2 {
            self.need[s] = !self.k.game.battle.is_over() && !matches!(self.request(s), Request::Wait);
        }
    }

    fn submit(&mut self, s: usize, text: &str) -> bool {
        match self.k.game.submit_text(SIDES[s], text) {
            Ok(p) => {
                self.resolved |= p == Progress::Resolved;
                true
            }
            Err(_) => false,
        }
    }

    fn fail(&mut self) {
        self.failed = true;
        self.done = true;
    }

    /// The end of a round: whoever has to choose next.
    fn advance(&mut self) {
        if self.resolved {
            self.resolved = false;
            self.owed();
        }
        self.done |= self.k.game.battle.is_over();
        self.rounds += 1;
        if self.rounds >= MAX_ROUNDS && !self.done {
            self.fail();
        }
    }

    /// The network's choices for `asks`, then on to the next ones.
    pub(crate) fn answer(&mut self, actions: &[[i64; 2]]) {
        for ((s, input), a) in std::mem::take(&mut self.asks).into_iter().zip(actions) {
            if self.k.game.battle.is_over() {
                break;
            }
            // the engine refusing it plays `default` instead, as sim._Match.submit_fast
            if !self.submit(s, &choice(&input.obs, *a)) && !self.submit(s, "default") {
                return self.fail();
            }
        }
        self.advance();
    }

    fn run(&mut self, t: &VgcTables) {
        while !self.done && self.asks.is_empty() {
            let mut acted = false;
            for s in 0..2 {
                if !self.need[s] || self.k.game.battle.is_over() {
                    continue;
                }
                if let Some(text) = self.first[s].take() {
                    self.need[s] = false;
                    acted = true;
                    if !self.submit(s, &text) {
                        return self.fail();
                    }
                    continue;
                }
                if s == self.side && matches!(self.request(s), Request::Move) && self.k.turn() > self.start {
                    self.done = true;
                    self.asks.clear();
                    return;
                }
                self.need[s] = false;
                acted = true;
                let input = self.k.input(s, t);
                self.asks.push((s, input));
            }
            if !self.asks.is_empty() {
                return;
            }
            if !acted && !self.resolved {
                // no one had a decision but the battle waits (sim._Match.unstick)
                match (0..2).find(|&s| !matches!(self.request(s), Request::Wait)) {
                    Some(s) if self.submit(s, "default") => {}
                    _ => return self.fail(),
                }
            }
            self.advance();
        }
    }
}

/// A position to search and the options of both sides there.
pub(crate) struct Node {
    pub(crate) k: Known,
    pub(crate) side: usize,
    pub(crate) view: Option<Obs>, // the searching side's; None: play every pairing once, count nothing
    pub(crate) ours: Vec<String>,
    pub(crate) theirs: Vec<String>,
    pub(crate) seeds: Vec<u64>,
    pub(crate) uncertain: usize,
    pub(crate) min_weight: f64,
    pub(crate) average: bool, // without counting: average damage and no luck, instead of the seed's dice
}

impl Node {
    fn seed(&self, c: usize, o: usize) -> u64 {
        self.seeds[(c * self.theirs.len() + o) % self.seeds.len()]
    }

    /// The team index of a Pokémon seen in the log, and whether it has fainted in `game`.
    fn member(&self, game: &Game, names: &Names, key: &Key) -> Option<(usize, usize, bool)> {
        let base = names.get(key)?;
        let side = usize::from(key.0 == 2);
        let dex = game.battle.format().dex;
        game.battle
            .state()
            .side(SIDES[side])
            .team
            .iter()
            .find(|p| self.k.belief[side].base_id(dex.species(p.species).name) == *base)
            .map(|p| (side, p.id as usize, p.hp == 0))
    }

    /// vgcbot.counted.Counted._fates: None if the neutral copy stands for every outcome,
    /// else the outcomes worth playing: (chance, fate).
    fn fates(&self, probe: &Job) -> Option<Vec<(f64, [[u8; 6]; 2])>> {
        let view = self.view.as_ref()?;
        if probe.failed {
            return None;
        }
        let me = &self.k.belief[self.side];
        let lines = probe.k.game.log(Perspective::Player(SIDES[self.side]), self.k.read[self.side]);
        let names = &me.names(&lines);
        let chances = me.faint_chances(&ObsView::of(view, me.tera()), &lines, names)?;
        let mut base = [[0u8; 6]; 2];
        let mut as_counted = true;
        let mut unsure: Vec<(Option<(usize, usize)>, f64)> = Vec::new();
        for (key, p) in &chances {
            let at = self.member(&self.k.game, names, key).map(|(s, i, _)| (s, i));
            if *p > LOW && *p < HIGH {
                unsure.push((at, *p));
                continue;
            }
            let faints = *p >= HIGH;
            as_counted &= self.member(&probe.k.game, names, key).is_some_and(|m| m.2) == faints;
            if let Some((s, i)) = at {
                base[s][i] = if faints { 1 } else { 2 };
            }
        }
        if unsure.is_empty() && as_counted {
            return None;
        }
        unsure.sort_by(|a, b| (a.1 - 0.5).abs().total_cmp(&(b.1 - 0.5).abs()));
        unsure.truncate(self.uncertain);
        let mut out = vec![(1.0, base)];
        for (at, p) in &unsure {
            out = out
                .into_iter()
                .flat_map(|(w, fate)| {
                    [(1u8, *p), (2, 1.0 - p)].map(|(v, q)| {
                        let mut f = fate;
                        if let Some((s, i)) = *at {
                            f[s][i] = v;
                        }
                        (w * q, f)
                    })
                })
                .collect();
        }
        let kept: Vec<_> = out.iter().copied().filter(|x| x.0 >= self.min_weight).collect();
        if kept.is_empty() {
            let mut best = out[0];
            for x in out {
                if x.0 > best.0 {
                    best = x;
                }
            }
            return Some(vec![best]);
        }
        Some(kept)
    }
}

/// One of our options against one of theirs.
pub(crate) struct Pairing {
    pub(crate) node: usize,
    pub(crate) ours: usize,
    pub(crate) theirs: usize,
    pub(crate) counted: bool,
    pub(crate) jobs: Vec<(f64, Job)>, // the neutral copy, then the outcomes it is replaced by
    pub(crate) copies: usize,
}

impl Pairing {
    pub(crate) fn go(&mut self, nodes: &[Node], t: &VgcTables) {
        let n = &nodes[self.node];
        if self.jobs.is_empty() {
            let fate = (n.view.is_some() || n.average).then_some([[0; 6]; 2]);
            let j = Job::new(n, &n.ours[self.ours], &n.theirs[self.theirs], n.seed(self.ours, self.theirs), fate);
            self.jobs.push((1.0, j));
            self.copies += 1;
        }
        for (_, j) in &mut self.jobs {
            j.run(t);
        }
        if self.counted || !self.jobs[0].1.done {
            return;
        }
        self.counted = true;
        if let Some(fates) = n.fates(&self.jobs[0].1) {
            self.jobs = fates
                .into_iter()
                .map(|(w, fate)| {
                    let seed = n.seed(self.ours, self.theirs);
                    let mut j = Job::new(n, &n.ours[self.ours], &n.theirs[self.theirs], seed, Some(fate));
                    j.run(t);
                    (w, j)
                })
                .collect();
            self.copies += self.jobs.len();
        }
    }

}

#[cfg(feature = "python")]
/// `f` on every item, on up to `threads` threads.
fn each<T: Send>(items: &mut [T], threads: usize, f: impl Fn(&mut T) + Sync) {
    let threads = threads.min(items.len());
    if threads <= 1 {
        items.iter_mut().for_each(f);
        return;
    }
    let queue = Mutex::new(items.iter_mut());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let next = queue.lock().unwrap().next();
                    match next {
                        Some(x) => f(x),
                        None => break,
                    }
                }
            });
        }
    });
}

#[cfg(feature = "python")]
fn put<T: Element + Copy>(
    d: &Bound<'_, PyDict>,
    key: &str,
    xs: &[&Input],
    shape: &[usize],
    row: impl Fn(&Input) -> &[T],
) -> PyResult<()> {
    let mut v: Vec<T> = Vec::with_capacity(xs.len() * shape.iter().product::<usize>());
    for x in xs {
        v.extend_from_slice(row(x));
    }
    let dims: Vec<usize> = std::iter::once(xs.len()).chain(shape.iter().copied()).collect();
    d.set_item(key, PyArray1::from_vec(d.py(), v).reshape(dims)?)
}

#[cfg(feature = "python")]
/// The inputs stacked, as vgcbot.encoder.collate stacks observations.
fn batch<'py>(py: Python<'py>, xs: &[&Input], tera: bool) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    put(&d, "species", xs, &[N_TOKENS], |x| &x.obs.species)?;
    put(&d, "items", xs, &[N_TOKENS], |x| &x.obs.items)?;
    put(&d, "abilities", xs, &[N_TOKENS], |x| &x.obs.abilities)?;
    put(&d, "moves", xs, &[N_TOKENS, N_MOVES], |x| x.obs.moves.as_flattened())?;
    put(&d, "mon_x", xs, &[N_TOKENS, MON_F], |x| x.obs.mon_x.as_flattened())?;
    put(&d, "move_x", xs, &[N_TOKENS, N_MOVES, MOVE_F], |x| x.obs.move_x.as_flattened().as_flattened())?;
    put(&d, "field_x", xs, &[FIELD_F], |x| &x.obs.field_x)?;
    put(&d, "present", xs, &[N_TOKENS], |x| &x.obs.present)?;
    put(&d, "own_active_idx", xs, &[2], |x| &x.obs.own_active_idx)?;
    put(&d, "target_idx", xs, &[5], |x| &x.obs.target_idx)?;
    put(&d, "mask", xs, &[2, N_ACTIONS], |x| x.obs.mask.as_flattened())?;
    put(&d, "preview_mask", xs, &[6], |x| &x.obs.preview_mask)?;
    put(&d, "est_x", xs, &[N_TOKENS, EST_F], |x| x.est.as_flattened())?;
    put(&d, "dmg_x", xs, &[N_TOKENS, N_MOVES, DMG_F], |x| x.dmg.as_flattened().as_flattened())?;
    if tera {
        put(&d, "tera", xs, &[N_TOKENS], |x| &x.obs.tera)?;
    }
    Ok(d)
}

#[cfg(feature = "python")]
/// The search's positions and copies (see the module's documentation).
#[allow(missing_debug_implementations)]
#[pyclass(module = "pikapro._pikapro", name = "VgcSearch")]
pub struct VgcSearch {
    tables: Py<VgcTables>,
    threads: usize,
    nodes: Arc<Vec<Node>>,
    pairings: Vec<Pairing>,
    tera: bool,
    started: bool,
}

#[cfg(feature = "python")]
impl VgcSearch {
    fn asks(&self) -> Vec<&Input> {
        self.pairings.iter().flat_map(|p| &p.jobs).flat_map(|(_, j)| &j.asks).map(|a| &a.1).collect()
    }

    /// The copies whose battle goes on, for the value head.
    fn open(&mut self) -> impl Iterator<Item = &mut Job> {
        self.pairings
            .iter_mut()
            .flat_map(|p| &mut p.jobs)
            .map(|x| &mut x.1)
            .filter(|j| !j.failed && !j.k.game.battle.is_over())
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl VgcSearch {
    #[new]
    #[pyo3(signature = (tables, threads = 1))]
    fn new(tables: Py<VgcTables>, threads: usize) -> VgcSearch {
        let threads = threads.max(1);
        VgcSearch { tables, threads, nodes: Arc::default(), pairings: Vec::new(), tera: false, started: false }
    }

    /// A position where `side` (0, 1) chooses among `ours` (choice strings) and the
    /// opponent among `theirs`. seeds: one, or one per pairing [ours x theirs]. count:
    /// play the outcomes the knockout chances ask for, instead of each pairing once
    /// (average: with average damage, every move hitting and no luck).
    #[pyo3(signature = (battle, belief1, belief2, side, ours, theirs, seeds, *, count = true, uncertain = 2, min_weight = 0.02, average = false))]
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        battle: PyRef<'_, PyBattle>,
        belief1: PyRef<'_, VgcBelief>,
        belief2: PyRef<'_, VgcBelief>,
        side: usize,
        ours: Vec<String>,
        theirs: Vec<String>,
        seeds: Vec<u64>,
        count: bool,
        uncertain: usize,
        min_weight: f64,
        average: bool,
    ) -> PyResult<usize> {
        if side > 1 || seeds.is_empty() || ours.is_empty() || theirs.is_empty() || self.started {
            return Err(PyValueError::new_err("side 0 or 1, options for both, a seed, and before the first step"));
        }
        let t = self.tables.get();
        let game = battle.game.clone();
        let mut belief = [belief1.tr.clone(), belief2.tr.clone()];
        for (s, b) in belief.iter_mut().enumerate() {
            b.update(&game.log(Perspective::Player(SIDES[s]), 0));
        }
        let mut shown = Shown::new(&game, true);
        shown.sync(&game, t);
        self.tera = belief[side].tera();
        let view = count.then(|| shown.observe(&game, SIDES[side], t));
        let read = game.battle.events().len();
        let node = Node { k: Known { game, shown, belief, read: [read; 2] }, side, view, ours, theirs, seeds, uncertain, min_weight, average };
        let i = self.nodes.len();
        for c in 0..node.ours.len() {
            for o in 0..node.theirs.len() {
                self.pairings.push(Pairing { node: i, ours: c, theirs: o, counted: !count, jobs: Vec::new(), copies: 0 });
            }
        }
        Arc::get_mut(&mut self.nodes).expect("not running").push(node);
        Ok(i)
    }

    /// Plays on until the network must choose: its inputs stacked, or None when every copy
    /// has arrived. a1, a2: its choices for the last ones.
    #[pyo3(signature = (a1 = None, a2 = None))]
    fn step<'py>(&mut self, py: Python<'py>, a1: Option<Vec<i64>>, a2: Option<Vec<i64>>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let n = self.asks().len();
        let (a1, a2) = (a1.unwrap_or_default(), a2.unwrap_or_default());
        if a1.len() != n || a2.len() != n {
            return Err(PyValueError::new_err(format!("{n} choices are owed, got {} and {}", a1.len(), a2.len())));
        }
        self.started = true;
        let mut answers = a1.into_iter().zip(a2).map(|(x, y)| [x, y]);
        let mut work: Vec<(&mut Pairing, Vec<Vec<[i64; 2]>>)> = self
            .pairings
            .iter_mut()
            .map(|p| {
                let a = p.jobs.iter().map(|(_, j)| answers.by_ref().take(j.asks.len()).collect()).collect();
                (p, a)
            })
            .collect();
        let (t, nodes, threads) = (self.tables.get(), &self.nodes, self.threads);
        py.detach(|| {
            each(&mut work, threads, |(p, answers)| {
                for ((_, j), a) in p.jobs.iter_mut().zip(answers.iter()) {
                    if !a.is_empty() {
                        j.answer(a);
                    }
                }
                p.go(nodes, t);
            });
        });
        let asks = self.asks();
        if asks.is_empty() { Ok(None) } else { batch(py, &asks, self.tera).map(Some) }
    }

    /// (node, our option, theirs, weight, result) per copy: the searching side's result
    /// (1 won, 0.5 tied, 0 lost), None for a battle that goes on, -1 for a copy that failed.
    fn leaves(&self) -> Vec<(usize, usize, usize, f64, Option<f64>)> {
        let mut out = Vec::new();
        for p in &self.pairings {
            for (w, j) in &p.jobs {
                let r = if j.failed {
                    Some(-1.0)
                } else {
                    j.k.game.battle.result().map(|r| match r.winner {
                        Some(s) if s.index() == j.side => 1.0,
                        Some(_) => 0.0,
                        None => 0.5,
                    })
                };
                out.push((p.node, p.ours, p.theirs, *w, r));
            }
        }
        out
    }

    /// The network's inputs for every battle that goes on, in the order of `leaves`: the
    /// searching side's view (both: then the opponent's, alternating). None if there is none.
    #[pyo3(signature = (both = false))]
    fn values<'py>(&mut self, py: Python<'py>, both: bool) -> PyResult<Option<Bound<'py, PyDict>>> {
        let (tables, threads, tera) = (self.tables.clone_ref(py), self.threads, self.tera);
        let t = tables.get();
        let mut work: Vec<(&mut Job, Vec<Input>)> = self.open().map(|j| (j, Vec::new())).collect();
        py.detach(|| {
            each(&mut work, threads, |(j, out)| {
                out.push(j.k.input(j.side, t));
                if both {
                    out.push(j.k.input(1 - j.side, t));
                }
            });
        });
        let xs: Vec<&Input> = work.iter().flat_map(|x| &x.1).collect();
        if xs.is_empty() { Ok(None) } else { batch(py, &xs, tera).map(Some) }
    }

    /// The battles that go on, in the order of `leaves`, with both beliefs: to search deeper.
    fn battles(&mut self) -> Vec<(PyBattle, VgcBelief, VgcBelief)> {
        self.open()
            .map(|j| {
                j.k.learn(0);
                j.k.learn(1);
                let mut game = j.k.game.clone();
                game.battle.set_fate(None);
                let [a, b] = j.k.belief.clone();
                (PyBattle { game }, VgcBelief { tr: a }, VgcBelief { tr: b })
            })
            .collect()
    }

    /// Copies of the battles played.
    #[getter]
    fn copies(&self) -> usize {
        self.pairings.iter().map(|p| p.copies).sum()
    }
}

#[cfg(feature = "python")]
/// vgcbot.counted.regret_matching for one table: both sides' average strategies.
#[pyfunction]
pub fn vgc_regret_matching<'py>(
    py: Python<'py>,
    p: PyReadonlyArray2<'py, f64>,
    iterations: usize,
) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
    fn play(r: &[f64], out: &mut [f64]) {
        let t: f64 = r.iter().sum();
        for (o, x) in out.iter_mut().zip(r) {
            *o = if t > 0.0 { x / t } else { 1.0 / r.len() as f64 };
        }
    }
    let p = p.as_array();
    let (n, m) = p.dim();
    let (mut rx, mut ry, mut sx, mut sy) = (vec![0.0; n], vec![0.0; m], vec![0.0; n], vec![0.0; m]);
    let (mut x, mut y, mut ux, mut uy) = (vec![0.0; n], vec![0.0; m], vec![0.0; n], vec![0.0; m]);
    for t in 1..=iterations {
        play(&rx, &mut x);
        play(&ry, &mut y);
        ux.fill(0.0);
        uy.fill(0.0);
        for i in 0..n {
            for j in 0..m {
                ux[i] += p[[i, j]] * y[j];
                uy[j] -= p[[i, j]] * x[i];
            }
        }
        let v: f64 = x.iter().zip(&ux).map(|(a, b)| a * b).sum();
        for i in 0..n {
            rx[i] = (rx[i] + ux[i] - v).max(0.0);
            sx[i] += t as f64 * x[i];
        }
        for j in 0..m {
            ry[j] = (ry[j] + uy[j] + v).max(0.0);
            sy[j] += t as f64 * y[j];
        }
    }
    let share = |s: Vec<f64>| {
        let t: f64 = s.iter().sum();
        PyArray1::from_vec(py, s.into_iter().map(|a| a / t).collect())
    };
    (share(sx), share(sy))
}
