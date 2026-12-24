//! vgcbot's network (`vgcbot/model.py`) and its searches in plain Rust, without PyTorch or
//! Python: for the analysis board in a web page (`web/engine`). Reads one file written by
//! `scripts/export_web_net.py` (weights as 8-bit numbers, and the tables of the observation
//! and the belief). PyTorch stays the reference: `tests/test_web_net.py` holds the two
//! against each other.

use std::collections::HashMap;

use pikapro::{Seed, SideId};
use pikapro_protocol::Perspective;

use crate::game::Game;
use crate::vgcbot_belief::{DMG_F, EST_F, ObsView, VgcBeliefTables};
use crate::vgcbot_obs::{FIELD_F, MON_F, MOVE_F, N_ACTIONS, N_MOVES, N_TOKENS as N_MONS, Obs, Shown, VgcTables};
use crate::vgcbot_search::{Input, Known, Node, Pairing, choice};

// ------------------------------------------------------------ the file
/// Named arrays: per entry its name, kind (f: 32-bit floats, q: 8-bit with a scale per row, i:
/// 32-bit integers, t: text), dimensions and data, little-endian. Read where they are used, so
/// that a phone never holds everything twice.
#[derive(Debug)]
pub struct File<'a> {
    entries: HashMap<String, (Vec<usize>, u8, &'a [u8])>,
}

fn word(x: &[u8]) -> u32 {
    u32::from_le_bytes([x[0], x[1], x[2], x[3]])
}

fn float(x: &[u8]) -> f32 {
    f32::from_bits(word(x))
}

impl<'a> File<'a> {
    pub fn read(b: &'a [u8]) -> Result<File<'a>, String> {
        let mut at = 0;
        let mut take = |n: usize| -> Result<&'a [u8], String> {
            let x = b.get(at..at + n).ok_or("the network's file is cut off")?;
            at += n;
            Ok(x)
        };
        if take(4)? != b"VGC1" {
            return Err("not a network file".into());
        }
        let n = word(take(4)?);
        let mut entries = HashMap::new();
        for _ in 0..n {
            let len = take(1)?[0] as usize;
            let name = String::from_utf8_lossy(take(len)?).into_owned();
            let kind = take(1)?[0];
            let nd = take(1)?[0] as usize;
            let dims: Vec<usize> = take(4 * nd)?.chunks_exact(4).map(|x| word(x) as usize).collect();
            let size: usize = dims.iter().product();
            let bytes = match kind {
                b'f' | b'i' => 4 * size,
                b'q' => 4 * dims[0] + size,
                b't' => size,
                _ => return Err(format!("{name}: unknown kind")),
            };
            entries.insert(name, (dims, kind, take(bytes)?));
        }
        Ok(File { entries })
    }

    fn get(&self, k: &str, kinds: &[u8]) -> Result<(&[usize], u8, &'a [u8]), String> {
        match self.entries.get(k) {
            Some((d, kind, x)) if kinds.contains(kind) => Ok((d, *kind, x)),
            _ => Err(format!("the network's file has no {k}")),
        }
    }

    pub(crate) fn floats(&self, k: &str) -> Result<Vec<f32>, String> {
        let (dims, kind, x) = self.get(k, b"fq")?;
        if kind == b'f' {
            return Ok(x.chunks_exact(4).map(float).collect());
        }
        let (scale, x) = x.split_at(4 * dims[0]);
        let row = x.len() / dims[0];
        Ok(x.chunks_exact(row).zip(scale.chunks_exact(4)).flat_map(|(r, s)| r.iter().map(move |&v| f32::from(v as i8) * float(s))).collect())
    }

    pub(crate) fn ints(&self, k: &str) -> Result<Vec<i64>, String> {
        Ok(self.get(k, b"i")?.2.chunks_exact(4).map(|x| i64::from(word(x) as i32)).collect())
    }

    pub(crate) fn flags(&self, k: &str) -> Result<Vec<bool>, String> {
        Ok(self.ints(k)?.into_iter().map(|x| x != 0).collect())
    }

    pub(crate) fn lines(&self, k: &str) -> Result<Vec<String>, String> {
        Ok(String::from_utf8_lossy(self.get(k, b"t")?.2).split('\n').map(String::from).collect())
    }
}

// ------------------------------------------------------------ the layers
const LANES: usize = 8;

/// A linear layer; the weights in strips of eight outputs.
#[derive(Debug)]
struct Linear {
    n_in: usize,
    n_out: usize,
    strips: Vec<[f32; LANES]>, // [strip][input]
    bias: Vec<f32>,
}

impl Linear {
    fn load(f: &File<'_>, name: &str) -> Result<Linear, String> {
        let k = format!("{name}.weight");
        let (dims, w) = (f.get(&k, b"fq")?.0, f.floats(&k)?);
        let (n_out, n_in) = (dims[0], dims[1]);
        let n = n_out.div_ceil(LANES);
        let mut strips = vec![[0.0; LANES]; n * n_in];
        for o in 0..n_out {
            for i in 0..n_in {
                strips[(o / LANES) * n_in + i][o % LANES] = w[o * n_in + i];
            }
        }
        let mut bias = f.floats(&format!("{name}.bias")).unwrap_or_else(|_| vec![0.0; n_out]);
        bias.resize(n * LANES, 0.0);
        Ok(Linear { n_in, n_out, strips, bias })
    }

    /// `R` rows at once.
    #[inline(always)]
    fn rows<const R: usize>(&self, x: &[f32], out: &mut [f32]) {
        let x: [&[f32]; R] = std::array::from_fn(|r| &x[r * self.n_in..(r + 1) * self.n_in]);
        for (s, strip) in self.strips.chunks_exact(self.n_in).enumerate() {
            let mut acc = [[0.0f32; LANES]; R];
            for (i, w) in strip.iter().enumerate() {
                for r in 0..R {
                    let v = x[r][i];
                    for l in 0..LANES {
                        acc[r][l] += v * w[l];
                    }
                }
            }
            let at = s * LANES;
            let n = LANES.min(self.n_out - at);
            for r in 0..R {
                for l in 0..n {
                    out[r * self.n_out + at + l] = acc[r][l] + self.bias[at + l];
                }
            }
        }
    }

    fn run(&self, x: &[f32]) -> Vec<f32> {
        let n = x.len() / self.n_in;
        let mut out = vec![0.0; n * self.n_out];
        let mut r = 0;
        while r + 4 <= n {
            self.rows::<4>(&x[r * self.n_in..], &mut out[r * self.n_out..]);
            r += 4;
        }
        while r < n {
            self.rows::<1>(&x[r * self.n_in..], &mut out[r * self.n_out..]);
            r += 1;
        }
        out
    }
}

/// x * Phi(x), from a table with linear steps in between.
#[derive(Debug)]
struct Gelu(Vec<f32>);

const GELU_MAX: f32 = 8.0;
const GELU_STEP: f32 = 512.0;

impl Gelu {
    fn new() -> Gelu {
        let n = (2.0 * GELU_MAX * GELU_STEP) as usize;
        // Phi by adding up the density (Simpson's rule); the table needs no better than 1e-7
        let density = |x: f64| (-x * x / 2.0).exp() / std::f64::consts::TAU.sqrt();
        let h = 1.0 / f64::from(GELU_STEP);
        let mut phi = 0.0;
        let mut v = Vec::with_capacity(n + 2);
        for i in 0..n + 2 {
            let x = -f64::from(GELU_MAX) + i as f64 * h;
            v.push((x * phi) as f32);
            phi += h / 6.0 * (density(x) + 4.0 * density(x + h / 2.0) + density(x + h));
        }
        Gelu(v)
    }

    fn run(&self, x: &mut [f32]) {
        for v in x {
            *v = if *v >= GELU_MAX {
                *v
            } else if *v <= -GELU_MAX {
                0.0
            } else {
                let t = (*v + GELU_MAX) * GELU_STEP;
                let i = t as usize;
                self.0[i] + (self.0[i + 1] - self.0[i]) * (t - i as f32)
            };
        }
    }
}

/// Linear, GELU, linear.
#[derive(Debug)]
struct Mlp(Linear, Linear);

impl Mlp {
    fn load(f: &File<'_>, name: &str) -> Result<Mlp, String> {
        Ok(Mlp(Linear::load(f, &format!("{name}.0"))?, Linear::load(f, &format!("{name}.2"))?))
    }

    fn run(&self, g: &Gelu, x: &[f32]) -> Vec<f32> {
        let mut h = self.0.run(x);
        g.run(&mut h);
        self.1.run(&h)
    }
}

/// RMSNorm over rows of `w.len()`.
fn norm(w: &[f32], x: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for r in x.chunks_exact(w.len()) {
        let m = r.iter().map(|v| v * v).sum::<f32>() / w.len() as f32;
        let s = 1.0 / (m + f32::EPSILON).sqrt();
        out.extend(r.iter().zip(w).map(|(v, w)| v * s * w));
    }
    out
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; LANES];
    let (x, y) = (a.chunks_exact(LANES), b.chunks_exact(LANES));
    let rest: f32 = x.remainder().iter().zip(y.remainder()).map(|(a, b)| a * b).sum();
    for (p, q) in x.zip(y) {
        for l in 0..LANES {
            acc[l] += p[l] * q[l];
        }
    }
    acc.iter().sum::<f32>() + rest
}

fn sigmoid(x: f32) -> f64 {
    1.0 / (1.0 + (-f64::from(x)).exp())
}

fn log_softmax(x: &[f32]) -> Vec<f64> {
    let top = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f64> = x.iter().map(|v| f64::from(v - top)).collect();
    let t = e.iter().map(|v| v.exp()).sum::<f64>().ln();
    e.into_iter().map(|v| v - t).collect()
}

/// A table of rows, by number.
#[derive(Debug)]
struct Rows {
    n: usize,
    v: Vec<f32>,
}

impl Rows {
    fn load(f: &File<'_>, name: &str) -> Result<Rows, String> {
        Ok(Rows { n: *f.get(name, b"fq")?.0.last().ok_or("no dimensions")?, v: f.floats(name)? })
    }

    fn at(&self, i: usize) -> &[f32] {
        &self.v[i * self.n..(i + 1) * self.n]
    }
}

// ------------------------------------------------------------ the network
// The tokens: four queries (two actors, the critic, team preview), twelve Pokémon, eight moves, the field.
const MON0: usize = 4;
const MOVE0: usize = MON0 + N_MONS;
const FIELD: usize = MOVE0 + 2 * N_MOVES;
const N: usize = FIELD + 1;
const GROUPS: [(usize, usize); 4] = [(0, MON0), (MON0, MOVE0), (MOVE0, FIELD), (FIELD, N)];
const CRITIC: usize = 2;
const PREVIEW: usize = 3;
const MEGA_USED: usize = FIELD_F - 7;
const N_TARGETS: usize = 5;

#[derive(Debug)]
struct Block {
    norm1: Vec<f32>,
    qkv: Linear,
    proj: Linear,
    norm2: Vec<f32>,
    ffs: Vec<Mlp>,
    // smolgen
    compress: Linear,
    gen_in: Linear,
    gen_norm: Vec<f32>,
    gen_out: Linear,
    code_norm: Vec<f32>,
}

#[derive(Debug)]
struct Net {
    d: usize,
    heads: usize,
    gelu: Gelu,
    species: Rows,
    items: Rows,
    abilities: Rows,
    moves: Rows,
    move_net: Mlp,
    mon_net: Mlp,
    move_tok_net: Mlp,
    move_pos: Rows,
    field_net: Mlp,
    side: Rows,
    query: Rows,
    form_net: Mlp,
    blocks: Vec<Block>,
    smolgen_out: Linear,
    out_norm: Vec<f32>,
    pass_head: Mlp,
    switch_q: Linear,
    switch_k: Linear,
    switch_bias: Mlp,
    move_head: Mlp,
    target_q: Linear,
    target_k: Linear,
    pair_q: [Linear; 2],
    pair_pass: Rows,
    pair_switch: Linear,
    pair_move: Linear,
    pair_target: Linear,
    pair_gimmick: Rows,
    pair_out: [Linear; 2],
    value_head: Mlp,
    preview_q: Linear,
    preview_k: Linear,
    preview_bias: Mlp,
    preview_update: Linear,
    preview_step: Rows,
    mega_stone: Vec<i64>,
    mega_species: Vec<i64>,
    mega_ability: Vec<i64>,
    mega_f: Rows,
}

type Pair = [i64; 2];

/// vgcbot.actions.pair_mask: the legal pairs of actions.
pub(crate) fn legal_pairs(o: &Obs) -> Vec<Pair> {
    let mut out = Vec::new();
    for a in (0..N_ACTIONS).filter(|&a| o.mask[0][a]) {
        let mut m = o.mask[1];
        if (1..7).contains(&a) {
            m[a] = false;
        }
        if a >= 27 {
            m[27..].fill(false);
        }
        if a == 0 && m[1..7].contains(&true) {
            m[0] = false;
        }
        if !m.contains(&true) {
            m[0] = true;
        }
        out.extend((0..N_ACTIONS).filter(|&b| m[b]).map(|b| [a as i64, b as i64]));
    }
    out
}

impl Net {
    fn load(f: &File<'_>) -> Result<Net, String> {
        let (lin, mlp, rows) = (|k: &str| Linear::load(f, k), |k: &str| Mlp::load(f, k), |k: &str| Rows::load(f, k));
        let cfg = f.ints("net")?; // width, layers, heads
        let blocks = (0..cfg[1])
            .map(|i| {
                let (b, s) = (format!("blocks.{i}"), format!("smolgen.{i}"));
                Ok(Block {
                    norm1: f.floats(&format!("{b}.norm1.weight"))?,
                    qkv: lin(&format!("{b}.qkv"))?,
                    proj: lin(&format!("{b}.proj"))?,
                    norm2: f.floats(&format!("{b}.norm2.weight"))?,
                    ffs: (0..4).map(|k| mlp(&format!("{b}.ffs.{k}"))).collect::<Result<_, _>>()?,
                    compress: lin(&format!("{s}.compress"))?,
                    gen_in: lin(&format!("{s}.net.0"))?,
                    gen_norm: f.floats(&format!("{s}.net.2.weight"))?,
                    gen_out: lin(&format!("{s}.net.3"))?,
                    code_norm: f.floats(&format!("{s}.norm.weight"))?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Net {
            d: cfg[0] as usize,
            heads: cfg[2] as usize,
            gelu: Gelu::new(),
            species: rows("species_emb.weight")?,
            items: rows("item_emb.weight")?,
            abilities: rows("ability_emb.weight")?,
            moves: rows("move_emb.weight")?,
            move_net: mlp("move_net")?,
            mon_net: mlp("mon_net")?,
            move_tok_net: mlp("move_tok_net")?,
            move_pos: rows("move_pos.weight")?,
            field_net: mlp("field_net")?,
            side: rows("side_emb.weight")?,
            query: rows("query")?,
            form_net: mlp("form_net")?,
            blocks,
            smolgen_out: lin("smolgen_out")?,
            out_norm: f.floats("out_norm.weight")?,
            pass_head: mlp("pass_head")?,
            switch_q: lin("switch_q")?,
            switch_k: lin("switch_k")?,
            switch_bias: mlp("switch_bias")?,
            move_head: mlp("move_head")?,
            target_q: lin("target_q")?,
            target_k: lin("target_k")?,
            pair_q: [lin("pair_q.0")?, lin("pair_q.1")?],
            pair_pass: rows("pair_pass")?,
            pair_switch: lin("pair_switch")?,
            pair_move: lin("pair_move")?,
            pair_target: lin("pair_target")?,
            pair_gimmick: rows("pair_gimmick")?,
            pair_out: [lin("pair_out.0")?, lin("pair_out.1")?],
            value_head: mlp("value_head")?,
            preview_q: lin("preview_q")?,
            preview_k: lin("preview_k")?,
            preview_bias: mlp("preview_bias")?,
            preview_update: lin("preview_update")?,
            preview_step: rows("preview_step.weight")?,
            mega_stone: f.ints("mega_stone")?,
            mega_species: f.ints("mega_species")?,
            mega_ability: f.ints("mega_ability")?,
            mega_f: rows("mega_f")?,
        })
    }

    /// VGCTransformer.encode: the 25 tokens, [N x d]; those of Pokémon and moves that are not there are not
    /// kept up, and with `win` only the critic's is right.
    fn encode(&self, x: &Input, win: bool) -> Vec<f32> {
        let (o, d) = (&x.obs, self.d);
        let mv = self.move_net.1.n_out;
        // every move of every Pokémon there is, then the Pokémon
        let there: Vec<usize> = (0..N_MONS).filter(|&k| o.present[k]).collect();
        let mut rows = Vec::with_capacity(there.len() * N_MOVES * self.move_net.0.n_in);
        for &k in &there {
            for m in 0..N_MOVES {
                rows.extend_from_slice(self.moves.at(o.moves[k][m] as usize));
                rows.extend_from_slice(&o.move_x[k][m] as &[f32; MOVE_F]);
                rows.extend_from_slice(&x.dmg[k][m] as &[f32; DMG_F]);
            }
        }
        let vecs = self.move_net.run(&self.gelu, &rows);
        let mut mons = Vec::with_capacity(there.len() * self.mon_net.0.n_in);
        for (i, &k) in there.iter().enumerate() {
            mons.extend_from_slice(self.species.at(o.species[k] as usize));
            mons.extend_from_slice(self.items.at(o.items[k] as usize));
            mons.extend_from_slice(self.abilities.at(o.abilities[k] as usize));
            mons.extend_from_slice(&o.mon_x[k] as &[f32; MON_F]);
            mons.extend_from_slice(&x.est[k] as &[f32; EST_F]);
            mons.extend_from_slice(&vecs[i * N_MOVES * mv..(i + 1) * N_MOVES * mv]);
        }
        let mons = self.mon_net.run(&self.gelu, &mons);
        let mut h = vec![0.0f32; N * d];
        let mut ok = [true; N];
        h[..MON0 * d].copy_from_slice(&self.query.v);
        for k in 0..N_MONS {
            ok[MON0 + k] = o.present[k];
        }
        let add = |to: &mut [f32], v: &[f32]| to.iter_mut().zip(v).for_each(|(a, b)| *a += b);
        for (i, &k) in there.iter().enumerate() {
            let t = &mut h[(MON0 + k) * d..(MON0 + k + 1) * d];
            t.copy_from_slice(&mons[i * d..(i + 1) * d]);
            add(t, self.side.at(k / 6));
            if o.field_x[MEGA_USED + k / 6] > 0.5 {
                continue;
            }
            let sp = o.species[k] as usize; // what it can still Mega Evolve into
            if let Some(j) = (0..3).map(|j| 3 * sp + j).find(|&j| self.mega_stone[j] == o.items[k]) {
                let mut e = self.species.at(self.mega_species[j] as usize).to_vec();
                e.extend_from_slice(self.abilities.at(self.mega_ability[j] as usize));
                e.extend_from_slice(self.mega_f.at(j));
                add(t, &self.form_net.run(&self.gelu, &e));
            }
        }
        for s in 0..2 {
            let k = o.own_active_idx[s];
            let i = there.iter().position(|&t| t as i64 == k);
            for m in 0..N_MOVES {
                let t = MOVE0 + s * N_MOVES + m;
                ok[t] = i.is_some_and(|_| o.moves[k as usize][m] != 0);
                if let (true, Some(i)) = (ok[t], i) {
                    let at = (i * N_MOVES + m) * mv;
                    let to = &mut h[t * d..(t + 1) * d];
                    to.copy_from_slice(&self.move_tok_net.run(&self.gelu, &vecs[at..at + mv]));
                    add(to, self.move_pos.at(s * N_MOVES + m));
                }
            }
        }
        h[FIELD * d..].copy_from_slice(&self.field_net.run(&self.gelu, &o.field_x));
        let live: Vec<usize> = (0..N).filter(|&t| ok[t]).collect();
        let (last, first) = self.blocks.split_last().expect("a layer");
        for b in first {
            self.block(b, &mut h, &ok, &live);
        }
        self.block(last, &mut h, &ok, if win { &[CRITIC] } else { &live });
        norm(&self.out_norm, &h)
    }

    fn block(&self, b: &Block, h: &mut [f32], ok: &[bool; N], live: &[usize]) {
        let (d, heads) = (self.d, self.heads);
        let w = d / heads;
        // smolgen: the whole position at once says who looks at whom
        let mut seen = b.compress.run(h);
        let c = b.compress.n_out;
        for t in (0..N).filter(|&t| !ok[t]) {
            seen[t * c..(t + 1) * c].fill(0.0);
        }
        let mut g = b.gen_in.run(&seen);
        self.gelu.run(&mut g);
        let mut g = b.gen_out.run(&norm(&b.gen_norm, &g));
        self.gelu.run(&mut g);
        let nudge = self.smolgen_out.run(&norm(&b.code_norm, &g)); // [heads x N x N]

        let qkv = b.qkv.run(&norm(&b.norm1, h));
        let part = |t: usize, p: usize, head: usize| &qkv[t * 3 * d + p * d + head * w..][..w];
        let scale = 1.0 / (w as f32).sqrt();
        let mut a = vec![0.0f32; live.len() * d];
        for head in 0..heads {
            for (i, &q) in live.iter().enumerate() {
                // queries see the board and themselves, the board only itself
                let mut s = [f32::NEG_INFINITY; N];
                for k in (0..N).filter(|&k| ok[k] && (k >= MON0 || k == q)) {
                    s[k] = dot(part(q, 0, head), part(k, 1, head)) * scale + nudge[(head * N + q) * N + k];
                }
                let top = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut total = 0.0;
                for v in &mut s {
                    *v = if *v == f32::NEG_INFINITY { 0.0 } else { (*v - top).exp() };
                    total += *v;
                }
                let to = &mut a[i * d + head * w..][..w];
                for (k, p) in s.iter().enumerate().filter(|x| *x.1 > 0.0) {
                    let p = p / total;
                    to.iter_mut().zip(part(k, 2, head)).for_each(|(t, v)| *t += p * v);
                }
            }
        }
        let add = |h: &mut [f32], rows: &[usize], y: &[f32]| {
            for (&t, y) in rows.iter().zip(y.chunks_exact(d)) {
                h[t * d..(t + 1) * d].iter_mut().zip(y).for_each(|(a, b)| *a += b);
            }
        };
        add(h, live, &b.proj.run(&a));
        for (ff, (from, to)) in b.ffs.iter().zip(GROUPS) {
            let rows: Vec<usize> = live.iter().copied().filter(|t| (from..to).contains(t)).collect();
            let x: Vec<f32> = rows.iter().flat_map(|&t| &h[t * d..(t + 1) * d]).copied().collect();
            add(h, &rows, &ff.run(&self.gelu, &norm(&b.norm2, &x)));
        }
    }

    fn token<'a>(&self, h: &'a [f32], t: usize) -> &'a [f32] {
        &h[t * self.d..(t + 1) * self.d]
    }

    /// The win chance of the player who sees this.
    fn value(&self, h: &[f32]) -> f64 {
        sigmoid(self.value_head.run(&self.gelu, self.token(h, CRITIC))[0])
    }

    /// The Pokémon each target stands for; zeros for none.
    fn targets(&self, h: &[f32], o: &Obs) -> Vec<f32> {
        let mut out = Vec::with_capacity(N_TARGETS * self.d);
        for &i in &o.target_idx {
            match usize::try_from(i) {
                Ok(i) => out.extend_from_slice(self.token(h, MON0 + i)),
                Err(_) => out.resize(out.len() + self.d, 0.0),
            }
        }
        out
    }

    /// slot_logits: one Pokémon's own score of each action (only the unmasked ones are right).
    fn slot(&self, h: &[f32], o: &Obs, slot: usize) -> [f32; N_ACTIONS] {
        let (d, g) = (self.d, &self.gelu);
        let root = (d as f32).sqrt();
        let q = self.token(h, slot);
        let mut out = [0.0; N_ACTIONS];
        out[0] = self.pass_head.run(g, q)[0];
        let own = &h[MON0 * d..(MON0 + 6) * d];
        let (sq, sk, sb) = (self.switch_q.run(q), self.switch_k.run(own), self.switch_bias.run(g, own));
        for i in 0..6 {
            out[1 + i] = dot(&sq, &sk[i * d..(i + 1) * d]) / root + sb[i];
        }
        let mut x = Vec::with_capacity(N_MOVES * 2 * d);
        for m in 0..N_MOVES {
            x.extend_from_slice(self.token(h, MOVE0 + slot * N_MOVES + m));
            x.extend_from_slice(q);
        }
        let base = self.move_head.run(g, &x);
        let (tq, tk) = (self.target_q.run(&x), self.target_k.run(&self.targets(h, o)));
        for m in 0..N_MOVES {
            for t in 0..N_TARGETS {
                let aim = dot(&tq[m * d..(m + 1) * d], &tk[t * d..(t + 1) * d]) / root;
                for k in 0..5 {
                    out[7 + 20 * k + 5 * m + t] = base[m * 25 + k * N_TARGETS + t] + aim;
                }
            }
        }
        out
    }

    /// action_embed through pair_out: each action's side of how well two go together.
    fn embed(&self, h: &[f32], o: &Obs, slot: usize) -> Vec<f32> {
        let d = self.d;
        let q = self.pair_q[slot].run(self.token(h, slot));
        let r = q.len();
        let mut e = vec![0.0f32; N_ACTIONS * r];
        e[..r].copy_from_slice(self.pair_pass.at(slot));
        e[r..7 * r].copy_from_slice(&self.pair_switch.run(&h[MON0 * d..(MON0 + 6) * d]));
        let from = MOVE0 + slot * N_MOVES;
        let (mv, tg) = (self.pair_move.run(&h[from * d..(from + N_MOVES) * d]), self.pair_target.run(&self.targets(h, o)));
        for k in 0..5 {
            for m in 0..N_MOVES {
                for t in 0..N_TARGETS {
                    let to = &mut e[(7 + 20 * k + 5 * m + t) * r..][..r];
                    for i in 0..r {
                        to[i] = mv[m * r + i] + self.pair_gimmick.at(k)[i] + tg[t * r + i];
                    }
                }
            }
        }
        for row in e.chunks_exact_mut(r) {
            row.iter_mut().zip(&q).for_each(|(a, b)| *a += b);
        }
        self.gelu.run(&mut e);
        self.pair_out[slot].run(&e)
    }

    /// The score of every legal pair of actions.
    fn pairs(&self, h: &[f32], o: &Obs) -> Vec<(Pair, f32)> {
        let (u1, u2, e1, e2) = (self.slot(h, o, 0), self.slot(h, o, 1), self.embed(h, o, 0), self.embed(h, o, 1));
        let r = e1.len() / N_ACTIONS;
        let root = (r as f32).sqrt();
        legal_pairs(o)
            .into_iter()
            .map(|p| {
                let (a, b) = (p[0] as usize, p[1] as usize);
                (p, u1[a] + u2[b] + dot(&e1[a * r..(a + 1) * r], &e2[b * r..(b + 1) * r]) / root)
            })
            .collect()
    }

    /// The likeliest pair.
    fn act(&self, x: &Input) -> Pair {
        let p = self.pairs(&self.encode(x, false), &x.obs);
        p.iter().skip(1).fold(p[0], |a, b| if b.1 > a.1 { *b } else { a }).0
    }

    /// preview_search.expand_previews: the likeliest choices of four (two lead; each in its likeliest
    /// order) with their probability, the network's own picks first.
    fn lineups(&self, h: &[f32], o: &Obs) -> Vec<([usize; 4], f64)> {
        let d = self.d;
        let own = &h[MON0 * d..(MON0 + 6) * d];
        let (key, bias) = (self.preview_k.run(own), self.preview_bias.run(&self.gelu, own));
        let after = self.preview_update.run(own);
        let mut orders: Vec<(Vec<usize>, Vec<f32>, f64)> = Vec::new();
        let mut q = self.preview_q.run(self.token(h, PREVIEW));
        q.iter_mut().zip(self.preview_step.at(0)).for_each(|(a, b)| *a += b);
        orders.push((Vec::new(), q, 0.0));
        for step in 0..4 {
            let mut next = Vec::new();
            for (picks, q, lp) in &orders {
                let free: Vec<usize> = (0..6).filter(|i| o.preview_mask[*i] && !picks.contains(i)).collect();
                let s: Vec<f32> = free.iter().map(|&i| dot(q, &key[i * d..(i + 1) * d]) / (d as f32).sqrt() + bias[i]).collect();
                for (&i, l) in free.iter().zip(log_softmax(&s)) {
                    let mut p = picks.clone();
                    p.push(i);
                    let mut q = q.clone();
                    if step < 3 {
                        let more = self.preview_step.at(step + 1);
                        q.iter_mut().enumerate().for_each(|(j, v)| *v += after[i * d + j] + more[j]);
                    }
                    next.push((p, q, lp + l));
                }
            }
            orders = next;
        }
        let mut out: Vec<([usize; 4], f64, f64)> = Vec::new(); // the likeliest order, its chance, the choice's
        for (p, _, lp) in &orders {
            let (p, x) = ([p[0], p[1], p[2], p[3]], lp.exp());
            let same = |a: &[usize; 4]| a[..2].contains(&p[0]) && a[..2].contains(&p[1]) && a[2..].contains(&p[2]) && a[2..].contains(&p[3]);
            match out.iter_mut().find(|y| same(&y.0)) {
                Some(y) => {
                    y.2 += x;
                    if x > y.1 {
                        (y.0, y.1) = (p, x);
                    }
                }
                None => out.push((p, x, x)),
            }
        }
        out.sort_by(|a, b| b.2.total_cmp(&a.2));
        out.into_iter().map(|(p, _, t)| (p, t)).collect()
    }
}

// ------------------------------------------------------------ what the page asks
/// The network and its tables.
#[derive(Debug)]
pub struct Brain {
    net: Net,
    obs: VgcTables,
    belief: VgcBeliefTables,
}

/// A pair of actions, the network's chance of it, Showdown's words for it, and whether it hits its own partner.
#[derive(Debug, Clone)]
pub struct Option2 {
    pub acts: Pair,
    pub chance: f64,
    pub text: String,
    pub own_goal: bool,
}

const SIDES: [SideId; 2] = SideId::BOTH;

impl Brain {
    pub fn load(b: &[u8]) -> Result<Brain, String> {
        let f = File::read(b)?;
        Ok(Brain { net: Net::load(&f)?, obs: VgcTables::from_file(&f)?, belief: VgcBeliefTables::from_file(&f)? })
    }

    /// A battle with what both players know of it (vgcbot.sim.engine_belief).
    fn know(&self, g: &Game) -> Result<Known, String> {
        let mut shown = Shown::new(g, true);
        let mut belief = [self.belief.tracker(1), self.belief.tracker(2)];
        if g.battle.turn() > 0 {
            // the first look, at team preview, tells what everyone holds
            let start = Game::new(g.battle.format().clone(), (*g.sheets).clone(), Seed::fast(0), true)?;
            let mut s = Shown::new(&start, true);
            s.sync(&start, &self.obs);
            for (i, b) in belief.iter_mut().enumerate() {
                b.update(&start.log(Perspective::Player(SIDES[i]), 0));
                let tera = b.tera();
                b.derive(&ObsView::of(&s.observe(&start, SIDES[i], &self.obs), tera));
            }
        }
        shown.sync(g, &self.obs);
        for (i, b) in belief.iter_mut().enumerate() {
            b.update(&g.log(Perspective::Player(SIDES[i]), 0));
        }
        let read = g.battle.events().len();
        Ok(Known { game: g.clone(), shown, belief, read: [read; 2] })
    }

    /// Every legal pair of actions, the likeliest first, and the win chance as this side sees it.
    pub fn options(&self, g: &Game, side: usize) -> Result<(f64, Vec<Option2>), String> {
        let x = self.know(g)?.input(side, &self.obs);
        let h = self.net.encode(&x, false);
        let p = self.net.pairs(&h, &x.obs);
        let chance = log_softmax(&p.iter().map(|x| x.1).collect::<Vec<_>>());
        let o = &x.obs;
        let own_goal = |a: i64, slot: usize| {
            let (r, mon) = (a - 7, o.own_active_idx[slot]);
            a >= 7 && mon >= 0 && r % 5 == slot as i64 && self.belief.damaging(o.moves[mon as usize][((r % 20) / 5) as usize])
        };
        let mut out: Vec<Option2> = p
            .iter()
            .zip(chance)
            .map(|(&(a, _), l)| Option2 { acts: a, chance: l.exp(), text: choice(o, a), own_goal: own_goal(a[0], 0) || own_goal(a[1], 1) })
            .collect();
        out.sort_by(|a, b| b.chance.total_cmp(&a.chance));
        Ok((self.net.value(&h), out))
    }

    /// At team preview: the choices of four with their chance, the likeliest first, and the win chance.
    pub fn lineups(&self, g: &Game, side: usize) -> Result<(f64, Vec<([usize; 4], f64)>), String> {
        let x = self.know(g)?.input(side, &self.obs);
        let h = self.net.encode(&x, false);
        Ok((self.net.value(&h), self.net.lineups(&h, &x.obs)))
    }

    /// `side`'s win chance for each of its choices against each of the other side's, row by row; NaN: can't be
    /// played. count: with the knockout chances counted (vgcbot.punish.count); average: average damage and no
    /// luck (punish.scan); neither: the seed's dice (preview_search).
    /// `rest`: a second opinion on an unfinished battle: the first side's win chance and how much it counts.
    #[allow(clippy::too_many_arguments)]
    pub fn cells(&self, g: &Game, side: usize, ours: &[&str], theirs: &[&str], count: bool, average: bool, seed: u64, rest: &dyn Fn(&Game) -> Option<(f64, f64)>) -> Result<Vec<f64>, String> {
        let k = self.know(g)?;
        let view = count.then(|| k.shown.observe(g, SIDES[side], &self.obs));
        let own = |x: &[&str]| x.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let (ours, theirs) = (own(ours), own(theirs));
        let seeds = if average || count { vec![seed] } else { (0..(ours.len() * theirs.len()) as u64).map(|i| seed + i).collect() };
        let nodes = [Node { k, side, view, ours, theirs, seeds, uncertain: 2, min_weight: 0.02, average }];
        let mut out = Vec::new();
        for ours in 0..nodes[0].ours.len() {
            for theirs in 0..nodes[0].theirs.len() {
                let mut p = Pairing { node: 0, ours, theirs, counted: !count, jobs: Vec::new(), copies: 0 };
                loop {
                    p.go(&nodes, &self.obs);
                    let mut asked = false;
                    for (_, j) in &mut p.jobs {
                        if !j.asks.is_empty() {
                            asked = true;
                            let acts: Vec<Pair> = j.asks.iter().map(|a| self.net.act(&a.1)).collect();
                            j.answer(&acts);
                        }
                    }
                    if !asked {
                        break;
                    }
                }
                let (mut won, mut total) = (0.0, 0.0);
                for (w, j) in &mut p.jobs {
                    if j.failed {
                        continue;
                    }
                    let v = match j.k.game.battle.result() {
                        Some(r) => r.winner.map_or(0.5, |s| f64::from(u8::from(s.index() == side))),
                        None => {
                            let mut see = |s: usize| { let x = j.k.input(s, &self.obs); self.net.value(&self.net.encode(&x, true)) };
                            let v = (see(side) + 1.0 - see(1 - side)) / 2.0;
                            rest(&j.k.game).map_or(v, |(p, w)| (1.0 - w) * v + w * if side == 0 { p } else { 1.0 - p })
                        }
                    };
                    won += *w * v;
                    total += *w;
                }
                out.push(if total > 0.0 { won / total } else { f64::NAN });
            }
        }
        Ok(out)
    }
}
