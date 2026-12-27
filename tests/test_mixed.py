"""vgcbot.mixed: the calculated mix, and the habit-knower that is told it."""
import numpy as np
import pytest
import torch

pytest.importorskip("pikapro")

from vgcbot import abuser, counted, mixed, sim  # noqa: E402
from vgcbot.batcher import InferenceBatcher  # noqa: E402
from vgcbot.model import ModelConfig, build_model  # noqa: E402
from vgcbot.teams import load_pool  # noqa: E402

pytestmark = pytest.mark.skipif(not counted.available(), reason="pikapro without the search in Rust")
TINY = ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64)


def test_solve_mixes_where_one_option_is_punished():
    x, v = mixed.solve([[1, 0], [0, 1]], [0.9, 0.1], pull=0.0)
    assert np.allclose(x, 0.5, atol=0.02) and abs(v - 0.5) < 0.02
    x, v = mixed.solve([[1, 0], [0.4, 0.4]], [0.5, 0.5], pull=0.0, pure=True)
    assert x.tolist() == [0, 1] and v == 0.4
    x, _ = mixed.solve([[0.6, 0.7], [0.2, 0.3]], [0.5, 0.5])
    assert x.tolist() == [1, 0]  # nothing to mix: one option is always better


def test_it_plays_its_mix_and_the_abuser_hears_it(monkeypatch):
    torch.manual_seed(0)
    b = InferenceBatcher(build_model(TINY).eval())
    bot, bad = sim.make_agent("neural", b, name="bot"), sim.make_agent("neural", b, name="abuse")
    hook = mixed.Mixed(bot, options=3, other=1, replies=6, seed=1)
    ab = abuser.Abuser(bad, bot, options=8, replies=6, seed=1, known=hook.known)
    told = []
    plain = ab.after

    def after():
        told.append({k: v for k, v in hook.known.items()})
        plain()

    monkeypatch.setattr(ab, "after", after)
    teams = sim.usable_teams(load_pool("data/teams_tournament.packed")[:60])
    res, st = sim.play([sim.Game(bot, bad)] * 4, teams, concurrency=4, seed=2, hook=abuser.Hooks(hook, ab))
    assert st.errors == 0 and st.rejected == 0 and all(r.error is None for r in res)
    assert hook.turns > 4 and ab.turns > 4
    assert sum(len(t) for t in told) == hook.turns
    assert all(abs(sum(p for _, p in v) - 1) < 1e-9 for t in told for v in t.values())


def test_solve_near_keeps_the_networks_odds_between_equals_and_holds_up():
    prior = [0.7, 0.2, 0.1]
    x, _ = mixed.solve_near(np.full((3, 4), 0.6), prior)
    assert np.allclose(x, prior, atol=1e-3)
    x, _ = mixed.solve_near([[0.5, 0.5], [0.8, 0.8]], [0.9, 0.1])
    assert x[1] > 0.99
    rng = np.random.default_rng(0)
    for _ in range(20):
        t = rng.uniform(0.2, 0.8, (6, 14))
        best, _ = counted.regret_matching(t, 5000)
        x, v = mixed.solve_near(t, rng.dirichlet(np.ones(6) * 3))
        assert abs(x.sum() - 1) < 1e-9 and v > (best @ t).min() - 0.06


def test_workers_solve_turns_and_the_network_learns_them():
    from types import SimpleNamespace

    from vgcbot.train_ppo import teach_update
    from vgcbot.workers import RolloutWorkers

    torch.manual_seed(0)
    model = build_model(TINY).eval()
    teams = sim.usable_teams(load_pool("data/teams_tournament.packed")[:60])
    w = RolloutWorkers(1, model, teams, mix={"self": 0.5, "abuse": 0.5}, concurrency=8, threads=1, remote=True,
                       teach={"p": 0.5, "options": 4, "replies": 6})
    try:
        eps, res, _, _, (recs, bstats) = w.run(model.state_dict(), [], 12, [5], serve={"learner": InferenceBatcher(model)})
    finally:
        w.close()
    assert all(r.error is None for r in res) and not bstats and len(recs) > 10
    for r in recs:
        assert len(r["a1"]) == len(r["a2"]) == len(r["target"]) and abs(r["target"].sum() - 1) < 1e-5
        assert all(r["obs"]["mask"][0][a] for a in r["a1"])
    args = SimpleNamespace(teach_epochs=30, teach_minibatch=64, teach_coef=1.0, max_grad_norm=1.0)
    st = teach_update(model, torch.optim.Adam(model.parameters(), 3e-3), recs, args, torch.device("cpu"))
    assert st["teach/points"] == len(recs) and st["teach/kl"] < 0.8 * st["teach/kl_first"]


def test_it_plays_its_mix_in_training_and_both_heads_learn():
    from types import SimpleNamespace

    from vgcbot.actions import N_ACTIONS
    from vgcbot.encoder import collate
    from vgcbot.policy import joint_logits, to_torch
    from vgcbot.train_ppo import build_batches, ppo_update, teach_update
    from vgcbot.workers import RolloutWorkers

    torch.manual_seed(0)
    model = build_model(TINY).eval()
    teams = sim.usable_teams(load_pool("data/teams_tournament.packed")[:60])
    w = RolloutWorkers(1, model, teams, mix={"self": 0.3, "abuse": 0.7}, concurrency=8, threads=1, remote=True,
                       teach={"p": 1.0, "options": 4, "replies": 6, "play": True, "learn": True})
    try:
        eps, res, st, _, (recs, _) = w.run(model.state_dict(), [], 12, [5], serve={"learner": InferenceBatcher(model)})
    finally:
        w.close()
    assert all(r.error is None for r in res)
    steps = [s for e in eps for s in e["steps"]]
    mixed_steps = [s for s in steps if s.get("mixed")]
    assert len(mixed_steps) == len(recs) > 10 and len(mixed_steps) > 0.5 * sum(s["kind"] == "turn" for s in steps)
    for e in eps:  # in the order they were played
        turns = [s["turn"] for s in e["steps"] if s["kind"] == "turn"]
        assert turns == sorted(turns) and e["steps"][0]["kind"] == "preview"

    o = to_torch(collate([r["obs"] for r in recs]), torch.device("cpu"))

    def chances():
        with torch.no_grad():
            h, mv = model.encode(o)
            p = torch.softmax(joint_logits(model, h, mv, o)[0].float(), 1).numpy()
            v = model.value(h).numpy()
        return p, v, [p[i][r["a1"] * N_ACTIONS + r["a2"]] for i, r in enumerate(recs)]

    p, v, on = chances()
    for i, (s, r) in enumerate(zip(sorted(mixed_steps, key=lambda s: s["obs"]["mon_x"].tobytes()),
                                   sorted(recs, key=lambda r: r["obs"]["mon_x"].tobytes()))):
        assert (s["obs"]["mon_x"] == r["obs"]["mon_x"]).all()
        assert (s["a1"], s["a2"]) in set(zip(r["a1"].tolist(), r["a2"].tolist()))
    assert all(abs(r["mass"] - x.sum()) < 0.35 for r, x in zip(recs, on))  # of 128 pairs, of all here
    args = SimpleNamespace(teach_epochs=30, teach_minibatch=64, teach_coef=1.0, max_grad_norm=1.0, epochs=1, minibatch=64,
                           clip=0.2, za_coef=0.0, za_preview_coef=0.0, vf_coef=0.5, ent_coef=0.0, opp_coef=0.0)
    turns, _ = build_batches(eps, 1.0, 0.95, 0.0)
    assert int((turns["own"] == 0).sum()) == len(recs)

    # PPO leaves the policy's choice in those turns alone
    only = {k: ({a: b[turns["own"] == 0] for a, b in x.items()} if k == "obs" else x[turns["own"] == 0]) for k, x in turns.items()}
    got = ppo_update(model, torch.optim.Adam(model.parameters(), 1e-4), [("turn", only)], args, torch.device("cpu"))
    assert got["turn/pg"] == 0.0 and np.isfinite(got["turn/vloss"])
    st = teach_update(model, torch.optim.Adam(model.parameters(), 3e-3), recs, args, torch.device("cpu"))
    assert st["teach/kl"] < 0.8 * st["teach/kl_first"]
    _, _, on = chances()
    assert np.mean([abs(r["mass"] - x.sum()) for r, x in zip(recs, on)]) < 0.1  # the others keep their share


def test_the_value_alone_is_the_same_and_equal_positions_are_asked_once():
    from vgcbot.batcher import distinct
    from vgcbot.policy import to_torch

    torch.manual_seed(0)
    cfg = ModelConfig(d_model=32, n_layers=2, n_heads=2, d_ff=64, smolgen=16)
    model = build_model(cfg).eval()
    torch.nn.init.normal_(model.smolgen_out.weight, std=0.1)
    b = InferenceBatcher(model)
    bot, foe = sim.make_agent("neural", b, name="bot"), sim.make_agent("neural", b, name="foe")
    asked, run = [], b.run_arrays
    b.run_arrays = lambda kind, x: (asked.append(x) if kind == "value" else None, run(kind, x))[1]
    teams = sim.usable_teams(load_pool("data/teams_tournament.packed")[:60])
    sim.play([sim.Game(bot, foe)] * 2, teams, concurrency=2, seed=2, hook=mixed.Mixed(bot, options=3, other=1, replies=6))
    x = max(asked, key=lambda x: len(x["species"]))
    x = {k: np.concatenate([v, v[:3]]) for k, v in x.items()}
    first, place = distinct(x)
    assert len(first) <= len(place) - 3
    assert all((v[first][place] == v).all() for k, v in x.items() if k not in ("mask", "preview_mask", "target_idx"))
    with torch.no_grad():
        want = model.value(model.encode(to_torch(x, torch.device("cpu")))[0]).numpy()
    assert np.allclose(want, run("value", x), atol=1e-5)


def test_with_mix_learn_value_the_win_chances_learn_and_the_choices_stay():
    import copy
    from types import SimpleNamespace

    from vgcbot.policy import joint_logits, preview_evaluate, to_torch
    from vgcbot.train_ppo import build_batches, ppo_update
    from vgcbot.workers import RolloutWorkers

    torch.manual_seed(0)
    model = build_model(TINY).eval()
    teams = sim.usable_teams(load_pool("data/teams_tournament.packed")[:60])
    w = RolloutWorkers(1, model, teams, mix={"self": 0.5, "abuse": 0.5}, concurrency=6, threads=1, remote=True,
                       teach={"p": 1.0, "options": 4, "replies": 6, "play": True, "learn": True})
    try:
        eps, _, _, _, _ = w.run(model.state_dict(), [], 6, [5], serve={"learner": InferenceBatcher(model)})
    finally:
        w.close()
    turns, previews = build_batches(eps, 1.0, 0.95, 0.0)
    o = to_torch(turns["obs"], torch.device("cpu"))

    def look(m):
        with torch.no_grad():
            h, mv = m.encode({k: v.float() if v.is_floating_point() else v for k, v in o.items()})
            return torch.log_softmax(joint_logits(m, h, mv, o)[0].float(), 1), m.value(h)

    def preview_moved(m):
        x = {k: v.float() if v.is_floating_point() else v for k, v in to_torch(previews["obs"], torch.device("cpu")).items()}
        with torch.no_grad():
            p, q = (torch.log_softmax(preview_evaluate(z, x, torch.as_tensor(previews["picks"])).scores.float(), -1) for z in (start, m))
        return float((p.exp() * (p - q)).sum((1, 2)).mean())

    args = SimpleNamespace(epochs=15, minibatch=64, clip=0.2, max_grad_norm=1.0, vf_coef=0.5, opp_coef=0.0,
                           za_coef=1.0, za_preview_coef=1.0, ent_coef=1.0, hold_coef=1.0)
    start, moved, spread = copy.deepcopy(model), {}, {}
    ret = torch.as_tensor(turns["ret"]).clamp(0, 1)
    before = float(((look(start)[1] - ret) ** 2).mean())
    for coef in (0.0, 1.0):
        m = copy.deepcopy(start)
        args.hold_coef = coef
        got = ppo_update(m, torch.optim.Adam(m.parameters(), 2e-3), [("turn", turns), ("preview", previews)], args, torch.device("cpu"), hold=start)
        (p, _), (q, v) = look(start), look(m)
        moved[coef] = float((p.exp() * (p - q)).sum(1).mean())
        assert got["preview/hold_kl"] >= 0 and got["turn/hold_kl"] >= 0
        spread[coef] = preview_moved(m)
        assert float(((v - ret) ** 2).mean()) < 0.8 * before
    assert moved[1.0] < 0.02 and moved[1.0] < 0.3 * moved[0.0]
    assert spread[1.0] < 0.02 and spread[1.0] < 0.3 * spread[0.0]
