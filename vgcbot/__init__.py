"""A transformer bot for Pokémon VGC doubles (Pokémon Champions, Showdown).

Layout:
    vocab      ids for species, moves, items and abilities
    encoder    a poke-env DoubleBattle -> entity tokens + legal-action masks
    actions    the per-slot action space and the joint (two-slot) rules
    model      the entity-token transformer: Pokémon, move and field tokens; slot,
               preview, win-probability and opponent-action heads
    policy     sampling and log-probs for a batch, used by play and by PPO
    batcher    one queue that batches every live battle's decision for the GPU
    amp        mixed precision (bf16 on GPUs that have it; VGCBOT_AMP)
    player     poke-env players: the neural bot, and a recording teacher
    sim        battles in-process on pikapro (Showdown's simulator in Rust)
    workers    rollout processes that play pikapro battles for PPO
    teams      the team pool
    servers    local Showdown servers and server configurations
"""

__version__ = "0.3.0"
