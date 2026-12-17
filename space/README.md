---
title: VGC bot
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Play VGC doubles against a transformer bot
---

A transformer bot for VGC doubles (Champions Reg M-D), trained with self-play.
Code and training: https://github.com/wvanderharst/pokemon

How to play:

1. Open this Space's own address, `https://USER-SPACENAME.hf.space` (the "Embed
   this Space" menu shows it). It forwards to Showdown's client, connected to the
   server in this Space.
2. Pick any name.
3. In the Teambuilder, import a team for "[Gen 9 Champions] VGC 2026 Reg M-D", for
   example one from `data/teams_regmd.txt` in the code repository.
4. Find the user `vgcbot`, challenge it, and accept the open team sheets.
