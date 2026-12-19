import sys, random
sys.path.insert(0, ".")
from vgcbot import sim
from vgcbot.teams import load_pool
import transcript_tx as tx

seed = int(sys.argv[1]) if len(sys.argv) > 1 else random.randrange(10**6)
teams = sim.usable_teams(load_pool("data/teams_tournament.packed"))
bot = sim._agent_from_spec("ckpt:runs/scratch4/ppo/latest.pt", "cpu", greedy=True)
heur = sim.make_agent("heuristic")
seen = {}
class Keep:
    def __call__(self, i, m): seen["m"] = m
    def after(self): pass
res, st = sim.play([sim.Game(bot, heur, "show")], teams, concurrency=1, seed=seed, hook=Keep())
m = seen["m"]
me = sim.ROLES[m.a_side]
labels = {me: "Bot", sim.ROLES[1 - m.a_side]: "Heuristic"}
log = [l.split("|") for l in m.b.log(me, 0)]
out = tx.convert({"log": log}, labels)
open(sys.argv[2], "w", encoding="utf-8").write(f"seed {seed}, bot plays {me}\n\n" + "\n".join(out))
print("seed", seed, "score", res[0].score, "turns", sum(1 for l in log if len(l) > 1 and l[1] == "turn"))
