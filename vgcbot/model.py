"""The entity-token transformer.

Tokens (17): four query tokens [actor slot 1, actor slot 2, critic, preview],
twelve Pokémon tokens (ours, then theirs) and one field token. As in ps-ppo,
the board tokens only attend to each other, so they build one shared picture
of the position; the query tokens read from it and not from each other.

Heads:
  * slot policy (107 actions per slot, poke-env's layout): pass, a pointer
    over our six Pokémon for switches, and for every move slot of the active
    Pokémon a score per gimmick and target, plus a term that looks at the
    token of the Pokémon being targeted.
  * slot 2 is conditioned on slot 1's action (an embedding added to its
    query), so the two slots coordinate, as openVGCengine and MewsTruck do.
  * team preview: a pointer network that picks 4 of our 6 in order; the
    first two lead.
  * value: the critic token's estimate of the result in [-1, 1].

Everything is batched and runs on any torch device; under autocast the heads
are computed in float32 so masking with large negatives stays safe.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .actions import N_ACTIONS, N_GIMMICKS, N_MOVES, N_PICKS, N_TARGETS, move_logit_index
from .encoder import FIELD_F, MON_F, MOVE_F, N_TOKENS_MON

N_QUERY = 4  # actor0, actor1, critic, preview
Q_ACTOR0, Q_ACTOR1, Q_CRITIC, Q_PREVIEW = range(N_QUERY)
MON0 = N_QUERY
FIELD = N_QUERY + N_TOKENS_MON
N_TOKENS = FIELD + 1
NEG = -1e9


@dataclass
class ModelConfig:
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1024
    d_species: int = 64
    d_item: int = 32
    d_ability: int = 32
    d_move: int = 48
    d_move_vec: int = 96
    dropout: float = 0.0

    @classmethod
    def small(cls) -> "ModelConfig":
        """For CPU smoke tests."""
        return cls(d_model=128, n_layers=3, n_heads=4, d_ff=384, d_move_vec=64)

    def to_dict(self) -> dict:
        return asdict(self)


def mlp(d_in: int, d_hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


def _gather_tokens(tokens: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """tokens [B, N, D], idx [B, K] with -1 for "none" -> [B, K, D] (zeros for none)."""
    safe = idx.clamp(min=0)
    out = torch.gather(tokens, 1, safe.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))
    return out * (idx >= 0).unsqueeze(-1).to(out.dtype)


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

        self.move_net = mlp(cfg.d_move + MOVE_F, cfg.d_move_vec, cfg.d_move_vec)
        mon_in = cfg.d_species + cfg.d_item + cfg.d_ability + MON_F + N_MOVES * cfg.d_move_vec
        self.mon_net = mlp(mon_in, d, d)
        self.field_net = mlp(FIELD_F, d, d)
        self.side_emb = nn.Embedding(2, d)
        self.query = nn.Parameter(torch.randn(N_QUERY, d) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d, cfg.n_heads, cfg.d_ff, cfg.dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d)

        # Board tokens see only the board; each query token sees the board and itself.
        allowed = torch.zeros(N_TOKENS, N_TOKENS, dtype=torch.bool)
        allowed[N_QUERY:, N_QUERY:] = True
        allowed[:N_QUERY, N_QUERY:] = True
        allowed[range(N_QUERY), range(N_QUERY)] = True
        self.register_buffer("attn_mask", ~allowed, persistent=False)
        self.register_buffer("move_index", move_logit_index(), persistent=False)

        # Slot policy heads.
        self.prev_action_emb = nn.Embedding(N_ACTIONS + 1, d)  # index N_ACTIONS: "slot 1"
        self.pass_head = mlp(d, d, 1)
        self.switch_q = nn.Linear(d, d)
        self.switch_k = nn.Linear(d, d)
        self.move_head = mlp(2 * d + cfg.d_move_vec, d, N_GIMMICKS * N_TARGETS)
        self.target_q = nn.Linear(2 * d + cfg.d_move_vec, d)
        self.target_k = nn.Linear(d, d)

        # Value head.
        self.value_head = mlp(d, d, 1)

        # Team preview pointer network.
        self.preview_q = nn.Linear(d, d)
        self.preview_k = nn.Linear(d, d)
        self.preview_bias = mlp(d, d, 1)
        self.preview_update = nn.Linear(d, d)
        self.preview_step = nn.Embedding(N_PICKS, d)

    # ------------------------------------------------------------------ trunk
    def encode(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (hidden [B, 17, D], move vectors [B, 12, 4, Dm])."""
        B = obs["species"].shape[0]
        mv = torch.cat([self.move_emb(obs["moves"]), obs["move_x"]], dim=-1)
        move_vec = self.move_net(mv)  # [B, 12, 4, Dm]
        mon = torch.cat(
            [
                self.species_emb(obs["species"]),
                self.item_emb(obs["items"]),
                self.ability_emb(obs["abilities"]),
                obs["mon_x"],
                move_vec.flatten(2),
            ],
            dim=-1,
        )
        side = torch.cat(
            [torch.zeros(6, dtype=torch.long), torch.ones(6, dtype=torch.long)]
        ).to(mon.device)
        mon_tok = self.mon_net(mon) + self.side_emb(side)
        mon_tok = mon_tok * obs["present"].unsqueeze(-1).to(mon_tok.dtype)
        field_tok = self.field_net(obs["field_x"]).unsqueeze(1)
        query = self.query.unsqueeze(0).expand(B, -1, -1).to(mon_tok.dtype)
        x = torch.cat([query, mon_tok, field_tok], dim=1)

        pad = torch.zeros(B, N_TOKENS, dtype=torch.bool, device=x.device)
        pad[:, MON0:FIELD] = ~obs["present"]
        h = self.encoder(x, mask=self.attn_mask, src_key_padding_mask=pad)
        return self.out_norm(h), move_vec

    # ----------------------------------------------------------------- heads
    def value(self, h: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.value_head(h[:, Q_CRITIC].float()).squeeze(-1))

    def slot_logits(
        self,
        h: torch.Tensor,
        move_vec: torch.Tensor,
        obs: dict[str, torch.Tensor],
        slot: int,
        prev_action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Unmasked logits [B, 107] for one active slot."""
        h = h.float()
        move_vec = move_vec.float()
        B, d = h.shape[0], h.shape[-1]
        q = h[:, Q_ACTOR0 + slot]
        if prev_action is not None:
            q = q + self.prev_action_emb(prev_action)
        mons = h[:, MON0:FIELD]  # [B, 12, D]

        logits = torch.full((B, N_ACTIONS), NEG, device=h.device, dtype=torch.float32)
        logits[:, 0] = self.pass_head(q).squeeze(-1)
        own = mons[:, :6]
        logits[:, 1:7] = torch.einsum("bd,bkd->bk", self.switch_q(q), self.switch_k(own)) / math.sqrt(d)

        active_idx = obs["own_active_idx"][:, slot : slot + 1]  # token index in 0..11, -1 none
        active_tok = _gather_tokens(mons, active_idx)  # [B, 1, D]
        safe = active_idx.clamp(min=0).squeeze(1)
        mv = move_vec[torch.arange(B, device=h.device), safe]  # [B, 4, Dm]
        x = torch.cat([q.unsqueeze(1).expand(-1, N_MOVES, -1), active_tok.expand(-1, N_MOVES, -1), mv], dim=-1)
        base = self.move_head(x).view(B, N_MOVES, N_GIMMICKS, N_TARGETS)
        targets = _gather_tokens(mons, obs["target_idx"])  # [B, 5, D]
        tgt = torch.einsum("bmd,btd->bmt", self.target_q(x), self.target_k(targets)) / math.sqrt(d)
        move_logits = base + tgt.unsqueeze(2)
        logits = logits.scatter(1, self.move_index.view(1, -1).expand(B, -1), move_logits.reshape(B, -1))
        return logits

    def preview_scores(
        self, h: torch.Tensor, q: torch.Tensor
    ) -> torch.Tensor:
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


def build_model(cfg: ModelConfig | None = None, vocab_sizes: dict[str, int] | None = None) -> VGCTransformer:
    from .vocab import default_vocab

    return VGCTransformer(cfg or ModelConfig(), vocab_sizes or default_vocab().sizes())


def save_checkpoint(path, model: VGCTransformer, **extra) -> None:
    torch.save(
        {"config": model.cfg.to_dict(), "vocab_sizes": model.vocab_sizes, "state_dict": model.state_dict(), **extra},
        path,
    )


def load_checkpoint(path, device: str | torch.device = "cpu") -> tuple[VGCTransformer, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = VGCTransformer(ModelConfig(**ck["config"]), ck["vocab_sizes"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device), ck
