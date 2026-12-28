"""The entity-token transformer (version 2, after Jaxcalibur's design).

Tokens (25):
  * 4 query tokens: actor slot 1, actor slot 2, critic, team preview;
  * 12 Pokémon tokens: our six, then the opponent's six;
  * 8 move tokens: the four moves of each of our two active Pokémon, so
    every candidate move is its own position, as in Jaxcalibur (5 move
    tokens in singles) and Wisp (8 move tokens in doubles);
  * 1 field token.

The trunk is a pre-RMSNorm transformer in which each kind of token (query,
Pokémon, move, field) has its own feed-forward weights, the position-based
mixture of experts Jaxcalibur uses; attention is shared. Board tokens attend
only to the board; query tokens read the board and themselves. With `smolgen` (after
Leela Chess Zero's module of that name) every layer also reads the whole position at
once and adds to each head's attention, for every pair of tokens, how much more or
less the one should look at the other in this position.

Heads:
  * slot policy (107 actions per slot, poke-env's layout): pass from the
    actor token; switches as a pointer over our six; each move token scores
    its move for every gimmick (Mega or not) and target, with a term that
    looks at the token of the Pokémon being targeted. Slot 2 sees slot 1's
    action through an embedding on its actor token.
  * value: the critic token's win probability (Jaxcalibur's p(win)).
  * opponent action (auxiliary): for each opposing active Pokémon, which of
    its four moves it uses, or whether it switches. Jaxcalibur found this
    head made its bot much stronger.
  * team preview: a pointer network that picks 4 of our 6 in order; the
    first two lead.

Everything is batched and runs on any torch device; under autocast the heads
are computed in float32 so masking with large negatives stays safe.
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .actions import N_ACTIONS, N_GIMMICKS, N_MOVES, N_PICKS, N_TARGETS, move_logit_index
from .belief import BASE_OFF, DMG_F, EST_F
from .encoder import FIELD_F, MON_F, MOVE_F, N_OPP_CLASSES, N_TOKENS_MON, TYPES

ARCH = 3  # bump when checkpoints stop being compatible (3: one score per pair of actions)

PAIR_DIM = 64  # size of the action embeddings whose products score pairs of actions
N_QUERY = 4  # actor0, actor1, critic, preview
Q_ACTOR0, Q_ACTOR1, Q_CRITIC, Q_PREVIEW = range(N_QUERY)
MON0 = N_QUERY
MOVE0 = MON0 + N_TOKENS_MON
N_MOVE_TOKENS = 2 * N_MOVES
FIELD = MOVE0 + N_MOVE_TOKENS
N_TOKENS = FIELD + 1
# Contiguous token ranges that share feed-forward weights.
TOKEN_GROUPS = ((0, MON0), (MON0, MOVE0), (MOVE0, FIELD), (FIELD, N_TOKENS))
NEG = -1e9
SMOLGEN_TOKEN, SMOLGEN_CODE = 32, 64  # sizes inside Smolgen: a token compressed, a head's code


@dataclass
class ModelConfig:
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 512  # per token kind; four kinds
    d_species: int = 64
    d_item: int = 32
    d_ability: int = 32
    d_move: int = 48
    d_move_vec: int = 96
    dropout: float = 0.0
    smolgen: int = 0  # width of the module's hidden layer; 0: without it

    @classmethod
    def small(cls) -> "ModelConfig":
        """For CPU smoke tests."""
        return cls(d_model=128, n_layers=3, n_heads=4, d_ff=256, d_move_vec=64)

    @classmethod
    def large(cls) -> "ModelConfig":
        """For a GPU: about Wisp's reported size (width 256, 8 layers)."""
        return cls(n_layers=8)

    def to_dict(self) -> dict:
        out = asdict(self)
        if not self.smolgen:  # code from before it can read these checkpoints
            del out["smolgen"]
        return out


def mlp(d_in: int, d_hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


def _gather_tokens(tokens: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """tokens [B, N, D], idx [B, K] with -1 for "none" -> [B, K, D] (zeros for none)."""
    safe = idx.clamp(min=0)
    out = torch.gather(tokens, 1, safe.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))
    return out * (idx >= 0).unsqueeze(-1).to(out.dtype)


def _gather_mons(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x [B, 12, ...], idx [B, K] (-1 allowed) -> x at those Pokémon [B, K, ...]."""
    rows = torch.arange(x.shape[0], device=x.device).unsqueeze(1)
    return x[rows, idx.clamp(min=0)]


class Smolgen(nn.Module):
    """One layer's attention nudges, from all its tokens: [B, N, D] -> [B, heads, SMOLGEN_CODE],
    which a matrix shared by all layers turns into one number per head and pair of tokens."""

    def __init__(self, d: int, n_heads: int, hidden: int):
        super().__init__()
        self.n_heads = n_heads
        self.compress = nn.Linear(d, SMOLGEN_TOKEN, bias=False)
        self.net = nn.Sequential(nn.Linear(N_TOKENS * SMOLGEN_TOKEN, hidden), nn.GELU(), nn.RMSNorm(hidden),
                                 nn.Linear(hidden, n_heads * SMOLGEN_CODE), nn.GELU())
        self.norm = nn.RMSNorm(SMOLGEN_CODE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.net(self.compress(x).flatten(1)).view(x.shape[0], self.n_heads, SMOLGEN_CODE))


class Block(nn.Module):
    """Pre-RMSNorm block: shared attention, one feed-forward net per token kind."""

    def __init__(self, d: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.dropout = dropout
        self.norm1 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.norm2 = nn.RMSNorm(d)
        self.ffs = nn.ModuleList(mlp(d, d_ff, d) for _ in TOKEN_GROUPS)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, nudge: torch.Tensor | None = None) -> torch.Tensor:
        """mask [B, 1, N, N]: who may look at whom; nudge [B, heads, N, N]: added to the attention scores."""
        B, N, D = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, N, 3, self.n_heads, D // self.n_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        if nudge is not None:
            mask = nudge.to(q.dtype).masked_fill(~mask, float("-inf"))
        a = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0
        )
        x = x + self.proj(a.transpose(1, 2).reshape(B, N, D))
        h = self.norm2(x)
        return x + torch.cat([ff(h[:, a:b]) for ff, (a, b) in zip(self.ffs, TOKEN_GROUPS)], dim=1)

    def one(self, x: torch.Tensor, mask: torch.Tensor, nudge: torch.Tensor | None, i: int) -> torch.Tensor:
        """forward's token i alone (a query token, no dropout): [B, 1, D]. The last layer needs no more for the value."""
        B, N, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, N, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)
        q, mask = q[:, :, i : i + 1], mask[:, :, i : i + 1]
        if nudge is not None:
            mask = nudge[:, :, i : i + 1].to(q.dtype).masked_fill(~mask, float("-inf"))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = x[:, i : i + 1] + self.proj(a.transpose(1, 2).reshape(B, 1, D))
        return y + self.ffs[0](self.norm2(y))


# What a Pokémon could still turn into with its side's gimmick, in the order of the action
# space's gimmicks (actions.py). Champions has only Mega Evolution. Terastallization is read
# when the observation has a "tera" entry ([B, 12]: 1 + the Tera type's index, 0 for none or
# used up); Z-Moves (an item) and Dynamax have their place here but no inputs yet.
FORM_KINDS = ("mega", "zmove", "dynamax", "tera")
FORM_F = len(FORM_KINDS) + 6 + 6 + len(TYPES)  # kind; its base stats, their change; its types
MEGA_USED = FIELD_F - 7  # field_x: our side has used its Mega, then theirs


def mega_tables(vocab_sizes: dict[str, int]) -> dict[str, torch.Tensor]:
    """Per species up to three stones it can use, and each one's Mega form."""
    from . import damage as D
    from .vocab import default_vocab

    v = default_vocab()
    n = vocab_sizes["species"]
    out = {"mega_stone": torch.full((n, 3), -1), "mega_species": torch.zeros(n, 3, dtype=torch.long),
           "mega_ability": torch.zeros(n, 3, dtype=torch.long), "mega_f": torch.zeros(n, 3, FORM_F)}
    used: dict[int, int] = {}
    names = [t.name for t in TYPES]
    for (sp, stone), (form, ability) in sorted(D.megas().items()):
        s, i, f, a = v.species_id(sp), v.item_id(stone), v.species_id(form), v.ability_id(ability)
        if s < 2 or i < 2 or max(s, f) >= n or i >= vocab_sizes["items"] or a >= vocab_sizes["abilities"]:
            continue  # not in this vocabulary
        k = used.get(s, 0)
        used[s] = k + 1
        e, base = D.species_entry(form), D.species_entry(sp).get("baseStats") or {}
        new = [e["baseStats"].get(x, 0) / 200.0 for x in D.STATS]
        row = [0.0] * FORM_F
        row[FORM_KINDS.index("mega")] = 1.0
        at = len(FORM_KINDS)
        row[at : at + 6] = new
        row[at + 6 : at + 12] = [2 * (x - base.get(y, 0) / 200.0) for x, y in zip(new, D.STATS)]
        for t in e.get("types") or []:
            row[at + 12 + names.index(str(t).upper())] = 1.0
        out["mega_stone"][s, k], out["mega_species"][s, k], out["mega_ability"][s, k] = i, f, a
        out["mega_f"][s, k] = torch.tensor(row)
    return out


class VGCTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig, vocab_sizes: dict[str, int]):
        super().__init__()
        self.cfg = cfg
        self.vocab_sizes = dict(vocab_sizes)
        d = cfg.d_model

        self.species_emb = nn.Embedding(vocab_sizes["species"], cfg.d_species, padding_idx=0)
        self.item_emb = nn.Embedding(vocab_sizes["items"], cfg.d_item, padding_idx=0)
        self.ability_emb = nn.Embedding(vocab_sizes["abilities"], cfg.d_ability, padding_idx=0)
        self.move_emb = nn.Embedding(vocab_sizes["moves"], cfg.d_move, padding_idx=0)

        self.move_net = mlp(cfg.d_move + MOVE_F + DMG_F, cfg.d_move_vec, cfg.d_move_vec)
        mon_in = cfg.d_species + cfg.d_item + cfg.d_ability + MON_F + EST_F + N_MOVES * cfg.d_move_vec
        self.mon_net = mlp(mon_in, d, d)
        self.move_tok_net = mlp(cfg.d_move_vec, d, d)
        self.move_pos = nn.Embedding(N_MOVE_TOKENS, d)  # which active slot, which move slot
        self.field_net = mlp(FIELD_F, d, d)
        self.side_emb = nn.Embedding(2, d)
        self.query = nn.Parameter(torch.randn(N_QUERY, d) * 0.02)

        self.blocks = nn.ModuleList(Block(d, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers))
        self.out_norm = nn.RMSNorm(d)

        # Board tokens see only the board; each query token sees the board and itself.
        allowed = torch.zeros(N_TOKENS, N_TOKENS, dtype=torch.bool)
        allowed[MON0:, MON0:] = True
        allowed[:MON0, MON0:] = True
        allowed[range(MON0), range(MON0)] = True
        self.register_buffer("allowed", allowed, persistent=False)
        self.register_buffer("move_index", move_logit_index(), persistent=False)
        side = torch.cat([torch.zeros(6, dtype=torch.long), torch.ones(6, dtype=torch.long)])
        self.register_buffer("side", side, persistent=False)

        # Slot policy heads: each slot's own score for each of its actions ...
        self.pass_head = mlp(d, d, 1)
        self.switch_q = nn.Linear(d, d)
        self.switch_k = nn.Linear(d, d)
        self.switch_bias = mlp(d, d, 1)
        self.move_head = mlp(2 * d, d, N_GIMMICKS * N_TARGETS)
        self.target_q = nn.Linear(2 * d, d)
        self.target_k = nn.Linear(d, d)
        # ... and how well two actions go together: an embedding of every action of a
        # slot, the pair's score their scaled dot product (pair_logits)
        r = PAIR_DIM
        self.pair_q = nn.ModuleList(nn.Linear(d, r) for _ in range(2))
        self.pair_pass = nn.Parameter(torch.zeros(2, r))
        self.pair_switch = nn.Linear(d, r)
        self.pair_move = nn.Linear(d, r)
        self.pair_target = nn.Linear(d, r)
        self.pair_gimmick = nn.Parameter(torch.zeros(N_GIMMICKS, r))
        self.pair_out = nn.ModuleList(nn.Linear(r, r) for _ in range(2))
        nn.init.zeros_(self.pair_out[1].weight)  # pairs start out as the sum of the slots' scores
        nn.init.zeros_(self.pair_out[1].bias)

        # Value (win probability) and opponent-action heads.
        self.value_head = mlp(d, d, 1)
        self.opp_move_head = mlp(d + cfg.d_move_vec, d, 1)
        self.opp_switch_head = mlp(d, d, 1)

        # Team preview pointer network.
        self.preview_q = nn.Linear(d, d)
        self.preview_k = nn.Linear(d, d)
        self.preview_bias = mlp(d, d, 1)
        self.preview_update = nn.Linear(d, d)
        self.preview_step = nn.Embedding(N_PICKS, d)

        # The form each Pokémon could still take (Mega; Tera where the format has it), added
        # to its token. Last, and zero at first: a checkpoint from before it plays the same.
        self.form_net = mlp(cfg.d_species + cfg.d_ability + FORM_F, d, d)
        nn.init.zeros_(self.form_net[2].weight)
        nn.init.zeros_(self.form_net[2].bias)
        # After everything else and zero at first, like form_net: added to a trained network
        # (add_smolgen), it plays the same until training moves it.
        self.smolgen = self.smolgen_out = None
        if cfg.smolgen:
            self.smolgen = nn.ModuleList(Smolgen(d, cfg.n_heads, cfg.smolgen) for _ in range(cfg.n_layers))
            self.smolgen_out = nn.Linear(SMOLGEN_CODE, N_TOKENS * N_TOKENS, bias=False)
            nn.init.zeros_(self.smolgen_out.weight)
        for name, t in mega_tables(vocab_sizes).items():
            self.register_buffer(name, t, persistent=False)

    def forms(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """[B, 12, D]: what each Pokémon could still become this battle, zero for most."""
        sp = obs["species"]
        x = obs["mon_x"]
        hit = self.mega_stone[sp] == obs["items"].unsqueeze(-1)  # [B, 12, 3]
        k = hit.long().argmax(-1)
        used = obs["field_x"][:, MEGA_USED : MEGA_USED + 2] > 0.5  # ours, theirs
        can = hit.any(-1) & ~used[:, self.side]
        parts = [(can, self.mega_species[sp, k], self.mega_ability[sp, k], self.mega_f[sp, k])]
        if "tera" in obs:  # its stats and ability stay, its type changes
            tera = obs["tera"]
            f = x.new_zeros(*sp.shape, FORM_F)
            at = len(FORM_KINDS)
            f[..., FORM_KINDS.index("tera")] = 1.0
            f[..., at : at + 6] = x[..., BASE_OFF : BASE_OFF + 6]
            f[..., at + 12 :] = F.one_hot((tera - 1).clamp(min=0), len(TYPES)).to(f.dtype)
            parts.append((tera > 0, sp, obs["abilities"], f))
        out = 0.0
        for can, species, ability, f in parts:
            e = torch.cat([self.species_emb(species), self.ability_emb(ability), f.to(x.dtype)], -1)
            out = out + self.form_net(e) * can.unsqueeze(-1)
        return out

    # ------------------------------------------------------------------ trunk
    def encode(self, obs: dict[str, torch.Tensor], value_only: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (hidden [B, 25, D], move vectors [B, 12, 4, Dm]); value_only: hidden [B, 1, D], the critic's token."""
        B = obs["species"].shape[0]
        dmg = obs["dmg_x"]
        if dmg.shape[-1] < DMG_F:  # rows saved before the Mega damages
            dmg = F.pad(dmg, (0, DMG_F - dmg.shape[-1]))
        mv = torch.cat([self.move_emb(obs["moves"]), obs["move_x"], dmg], dim=-1)
        move_vec = self.move_net(mv)  # [B, 12, 4, Dm]
        mon = torch.cat(
            [
                self.species_emb(obs["species"]),
                self.item_emb(obs["items"]),
                self.ability_emb(obs["abilities"]),
                obs["mon_x"],
                obs["est_x"],
                move_vec.flatten(2),
            ],
            dim=-1,
        )
        mon_tok = self.mon_net(mon) + self.side_emb(self.side) + self.forms(obs)
        mon_tok = mon_tok * obs["present"].unsqueeze(-1).to(mon_tok.dtype)

        # The moves of our two active Pokémon, one token each.
        active = obs["own_active_idx"]  # [B, 2]
        act_moves = _gather_mons(move_vec, active)  # [B, 2, 4, Dm]
        move_present = (active >= 0).unsqueeze(-1) & (_gather_mons(obs["moves"], active) != 0)
        move_present = move_present.flatten(1)  # [B, 8]
        move_tok = self.move_tok_net(act_moves).flatten(1, 2) + self.move_pos.weight
        move_tok = move_tok * move_present.unsqueeze(-1).to(move_tok.dtype)

        field_tok = self.field_net(obs["field_x"]).unsqueeze(1)
        query = self.query.unsqueeze(0).expand(B, -1, -1).to(mon_tok.dtype)
        x = torch.cat([query, mon_tok, move_tok.to(mon_tok.dtype), field_tok.to(mon_tok.dtype)], dim=1)

        key_ok = torch.ones(B, N_TOKENS, dtype=torch.bool, device=x.device)
        key_ok[:, MON0:MOVE0] = obs["present"]
        key_ok[:, MOVE0:FIELD] = move_present
        mask = self.allowed.unsqueeze(0) & key_ok.unsqueeze(1)  # [B, N, N]
        mask = mask.unsqueeze(1)  # broadcast over heads
        # an absent token's own values must not reach the whole-position summary
        for i, blk in enumerate(self.blocks):
            nudge = None
            if self.smolgen is not None:
                seen = x * key_ok.unsqueeze(-1).to(x.dtype)
                nudge = self.smolgen_out(self.smolgen[i](seen)).view(B, -1, N_TOKENS, N_TOKENS)
            x = blk.one(x, mask, nudge, Q_CRITIC) if value_only and i == len(self.blocks) - 1 else blk(x, mask, nudge)
        return self.out_norm(x), move_vec

    # ----------------------------------------------------------------- heads
    @staticmethod
    def critic(h: torch.Tensor) -> torch.Tensor:
        """[B, D]: the critic's token, what the value head reads."""
        return h[:, Q_CRITIC if h.shape[1] > 1 else 0].float()

    def value_logit(self, h: torch.Tensor) -> torch.Tensor:
        return self.value_head(self.critic(h)).squeeze(-1)

    def value(self, h: torch.Tensor) -> torch.Tensor:
        """Win probability in [0, 1]."""
        return torch.sigmoid(self.value_logit(h))

    def slot_logits(
        self,
        h: torch.Tensor,
        move_vec: torch.Tensor,
        obs: dict[str, torch.Tensor],
        slot: int,
    ) -> torch.Tensor:
        """Unmasked logits [B, 107]: one active slot's own score for each action."""
        h = h.float()
        B, d = h.shape[0], h.shape[-1]
        q = h[:, Q_ACTOR0 + slot]
        mons = h[:, MON0:MOVE0]  # [B, 12, D]

        logits = torch.full((B, N_ACTIONS), NEG, device=h.device, dtype=torch.float32)
        logits[:, 0] = self.pass_head(q).squeeze(-1)
        own = mons[:, :6]
        logits[:, 1:7] = (
            torch.einsum("bd,bkd->bk", self.switch_q(q), self.switch_k(own)) / math.sqrt(d)
            + self.switch_bias(own).squeeze(-1)
        )

        moves = h[:, MOVE0 + N_MOVES * slot : MOVE0 + N_MOVES * (slot + 1)]  # [B, 4, D]
        x = torch.cat([moves, q.unsqueeze(1).expand(-1, N_MOVES, -1)], dim=-1)
        base = self.move_head(x).view(B, N_MOVES, N_GIMMICKS, N_TARGETS)
        targets = _gather_tokens(mons, obs["target_idx"])  # [B, 5, D]
        tgt = torch.einsum("bmd,btd->bmt", self.target_q(x), self.target_k(targets)) / math.sqrt(d)
        move_logits = base + tgt.unsqueeze(2)
        # .float(): under autocast the heads' Linear layers return bf16 (scatter needs one dtype)
        return logits.scatter(1, self.move_index.view(1, -1).expand(B, -1), move_logits.reshape(B, -1).float())

    def action_embed(self, h: torch.Tensor, obs: dict[str, torch.Tensor], slot: int) -> torch.Tensor:
        """[B, 107, PAIR_DIM]: each action of a slot, from what it involves (the Pokémon
        switched in; the move, its target and the gimmick) and the slot's query."""
        h = h.float()
        B = h.shape[0]
        mons = h[:, MON0:MOVE0]
        # .float(): under autocast the Linear layers return bf16 (scatter needs one dtype)
        q = self.pair_q[slot](h[:, Q_ACTOR0 + slot]).float()               # [B, r]
        r = q.shape[-1]
        e = q.new_zeros(B, N_ACTIONS, r)
        e[:, 0] = self.pair_pass[slot].float()
        e[:, 1:7] = self.pair_switch(mons[:, :6]).float()
        moves = self.pair_move(h[:, MOVE0 + N_MOVES * slot : MOVE0 + N_MOVES * (slot + 1)]).float()  # [B, 4, r]
        targets = self.pair_target(_gather_tokens(mons, obs["target_idx"])).float()                 # [B, 5, r]
        mv = moves[:, :, None, None] + self.pair_gimmick.float()[None, None, :, None] + targets[:, None, None]
        e = e.scatter(1, self.move_index.view(1, -1, 1).expand(B, -1, r), mv.reshape(B, -1, r))
        return F.gelu(e + q[:, None])

    def pair_logits(self, h: torch.Tensor, move_vec: torch.Tensor, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """[B, 107, 107] unmasked: the score of each pair (slot 1's action, slot 2's).
        Each slot's own score plus how well the two go together; both are chosen at once,
        from one softmax over the legal pairs (policy.act)."""
        u1 = self.slot_logits(h, move_vec, obs, 0)
        u2 = self.slot_logits(h, move_vec, obs, 1)
        e1 = self.pair_out[0](self.action_embed(h, obs, 0))
        e2 = self.pair_out[1](self.action_embed(h, obs, 1))
        inter = torch.bmm(e1.float(), e2.float().transpose(1, 2)) / math.sqrt(e1.shape[-1])
        return u1[:, :, None] + u2[:, None, :] + inter.float()

    def opp_action_logits(
        self, h: torch.Tensor, move_vec: torch.Tensor, obs: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """[B, 2, 5]: per opposing active slot, its four moves then "switch"."""
        h = h.float()
        mons = h[:, MON0:MOVE0]
        idx = obs["target_idx"][:, 3:5]  # opposing actives' tokens
        tok = _gather_tokens(mons, idx)  # [B, 2, D]
        their = _gather_mons(move_vec.float(), idx)  # [B, 2, 4, Dm]
        x = torch.cat([tok.unsqueeze(2).expand(-1, -1, N_MOVES, -1), their], dim=-1)
        move_logits = self.opp_move_head(x).squeeze(-1)  # [B, 2, 4]
        has_move = _gather_mons(obs["moves"], idx) != 0
        move_logits = move_logits.masked_fill(~has_move, NEG)
        return torch.cat([move_logits, self.opp_switch_head(tok)], dim=-1)

    def preview_scores(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Scores [B, 6] for picking each of our six, given the pointer state q."""
        own = h[:, MON0 : MON0 + 6].float()
        d = own.shape[-1]
        return (
            torch.einsum("bd,bkd->bk", q, self.preview_k(own)) / math.sqrt(d)
            + self.preview_bias(own).squeeze(-1)
        )

    def preview_start(self, h: torch.Tensor) -> torch.Tensor:
        return self.preview_q(h[:, Q_PREVIEW].float()) + self.preview_step.weight[0]

    def preview_next(self, h: torch.Tensor, q: torch.Tensor, pick: torch.Tensor, step: int) -> torch.Tensor:
        own = h[:, MON0 : MON0 + 6].float()
        chosen = own[torch.arange(own.shape[0], device=own.device), pick]
        return q + self.preview_update(chosen) + self.preview_step.weight[step]

    # ---------------------------------------------------------------- utils
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


assert N_OPP_CLASSES == N_MOVES + 1


def build_model(cfg: ModelConfig | None = None, vocab_sizes: dict[str, int] | None = None) -> VGCTransformer:
    from .vocab import default_vocab

    return VGCTransformer(cfg or ModelConfig(), vocab_sizes or default_vocab().sizes())


def atomic_save(obj, path) -> None:
    """torch.save that never leaves a half-written file: a run killed mid-save keeps the old one."""
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint(path, model: VGCTransformer, **extra) -> None:
    atomic_save(
        {
            "arch": ARCH,
            "config": model.cfg.to_dict(),
            "vocab_sizes": model.vocab_sizes,
            "state_dict": model.state_dict(),
            "features": {"move_f": MOVE_F, "mon_f": MON_F, "dmg_f": DMG_F, "est_f": EST_F},
            **extra,
        },
        path,
    )


def load_checkpoint(path, device: str | torch.device = "cpu") -> tuple[VGCTransformer, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    arch = ck.get("arch", 1)
    if arch not in (2, ARCH):
        raise ValueError(
            f"{path} holds a version {arch} model; this code builds version {ARCH}. "
            "Train a new one (train_bc / train_ppo)."
        )
    model = VGCTransformer(ModelConfig(**ck["config"]), ck["vocab_sizes"])
    sd = upgrade_state_dict(ck["state_dict"], model.cfg, ck.get("features"))
    if arch == 2:
        # Version 2 chose slot 2 after slot 1 (prev_action_emb). Everything else carries
        # over (encoder, each slot's own scores, value, preview, opponent heads); the
        # pair embeddings start fresh, adding nothing until training moves them.
        sd = {k: v for k, v in sd.items() if not k.startswith("prev_action_emb")}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not unexpected and all(k.startswith(("pair_", "form_net.")) for k in missing), (missing, unexpected)
    else:
        model.load_state_dict(with_forms(sd, model))
    return model.to(device), ck


def add_smolgen(model: VGCTransformer, hidden: int = 128) -> VGCTransformer:
    """The same network with the smolgen module, which adds nothing until it is trained."""
    if model.cfg.smolgen:
        return model
    new = VGCTransformer(replace(model.cfg, smolgen=hidden), model.vocab_sizes).to(next(model.parameters()).device)
    missing, unexpected = new.load_state_dict(model.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("smolgen") for k in missing), (missing, unexpected)
    return new


def resume_smolgen(sd: dict, opt_sd: dict, model: VGCTransformer) -> tuple[dict, dict]:
    """A saved run's weights and Adam state from before the smolgen module, for `model`, which
    has it: the module starts fresh (adding zero), without a state."""
    names = [k for k, _ in model.named_parameters()]
    old = [k for k in names if not k.startswith("smolgen")]
    if len(old) == len(names) or "smolgen_out.weight" in sd:
        return sd, opt_sd
    assert names[: len(old)] == old and len(opt_sd["param_groups"][0]["params"]) == len(old), "new parameters come last"
    fresh = {k: v for k, v in model.state_dict().items() if k.startswith("smolgen")}
    group = {**opt_sd["param_groups"][0], "params": list(range(len(names)))}
    return {**sd, **fresh}, {"state": opt_sd["state"], "param_groups": [group]}


def with_forms(sd: dict, model: VGCTransformer) -> dict:
    """A state dict from before form_net, with the model's own fresh one, which adds zero."""
    new = {k: v for k, v in model.state_dict().items() if k.startswith("form_net.") and k not in sd}
    return {**sd, **new} if new else sd


def upgrade_training(sd: dict, opt_sd: dict, model: VGCTransformer) -> tuple[dict, dict]:
    """A saved run's weights and Adam state from before the Mega inputs, for this code: the
    new input columns' weights and moments are zero, form_net starts fresh without a state."""
    new = {k for k, _ in model.named_parameters() if k.startswith("form_net.")}
    if not new - sd.keys():
        return sd, opt_sd
    cfg = model.cfg
    feats = {"move_f": MOVE_F, "mon_f": MON_F, "est_f": EST_F,
             "dmg_f": sd["move_net.0.weight"].shape[1] - cfg.d_move - MOVE_F}
    names = [k for k, _ in model.named_parameters() if not k.startswith("smolgen") or k in sd]
    old = [k for k in names if k not in new]
    assert len(opt_sd["param_groups"][0]["params"]) == len(old), "the optimizer's parameters are the network's"
    state = {i: dict(st) for i, st in opt_sd["state"].items()}
    for key in ("exp_avg", "exp_avg_sq"):
        got = upgrade_state_dict({old[i]: st[key] for i, st in state.items()}, cfg, feats)
        for i in state:
            state[i][key] = got[old[i]]
    at = {k: i for i, k in enumerate(names)}  # form_net stands before the smolgen module
    state = {at[old[i]]: st for i, st in state.items()}
    group = {**opt_sd["param_groups"][0], "params": list(range(len(names)))}
    return with_forms(upgrade_state_dict(sd, cfg, feats), model), {"state": state, "param_groups": [group]}


# Feature counts before move_extra was added.
OLD_FEATURES = {"move_f": 67, "mon_f": 129}


def upgrade_state_dict(sd: dict, cfg: ModelConfig, features: dict | None) -> dict:
    """A state dict saved with fewer input features (`features`, None for the
    first version), widened to this code's: the new inputs get zero weights,
    so the network computes exactly what it did until training moves them.
    New move features are appended after move_x (move_f, then dmg_f) and new
    Pokémon features after mon_x (mon_f, then est_f)."""
    features = {"dmg_f": 0, "est_f": 0, **(features or OLD_FEATURES)}
    old = [features[k] for k in ("move_f", "dmg_f", "mon_f", "est_f")]
    new = [MOVE_F, DMG_F, MON_F, EST_F]
    if old == new:
        return sd
    if any(o > n for o, n in zip(old, new)):
        raise ValueError(f"checkpoint has more input features ({features}) than this code")

    def widen(w, start, parts):
        # parts: (old, new) widths of consecutive column blocks starting at `start`
        cols, at = [w[:, :start]], start
        for o, n in parts:
            cols += [w[:, at : at + o], w.new_zeros(w.shape[0], n - o)]
            at += o
        cols.append(w[:, at:])
        return torch.cat(cols, dim=1)

    sd = dict(sd)
    sd["move_net.0.weight"] = widen(sd["move_net.0.weight"], cfg.d_move, [(old[0], new[0]), (old[1], new[1])])
    base = cfg.d_species + cfg.d_item + cfg.d_ability
    sd["mon_net.0.weight"] = widen(sd["mon_net.0.weight"], base, [(old[2], new[2]), (old[3], new[3])])
    return sd
