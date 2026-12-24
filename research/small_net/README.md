# A small network that remembers (first try)

Judges a position like the big network (win chance only), for searches that look further ahead.
The work is per Pokémon and remembered between positions; only a small sum is done per position.

- `collect.py`: positions that searches ask about, with the big network's answer (as run: about 190,000 from 1,550 games)
- `train.py`, `nnet.py`: the networks; `s01.pt` 0.1M and `s03.pt` 0.3M numbers (without the name tables), of iteration 1830
- `test_moves.py`: the same searches with both networks, judged by the big one

The scripts are as they ran: paths point to a scratch folder, and train.py reads the collected files joined into one .npy per input.

| | big (10.9M) | s03 | s01 |
|---|---|---|---|
| positions a second, one core, with finding the repeats in Python | about 400 | 14,000 | 14,000 |
| of the search's gain over the network's instinct, kept | 100% | 83% | 70% |

From 93 to 117 turns each, so roughly. 0.1M, 0.3M and 1M learned equally well: more varied games come before more size.
