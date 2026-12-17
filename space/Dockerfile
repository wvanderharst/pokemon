# A Hugging Face Space (Docker, free CPU) that runs the bot on its own Showdown
# server: open the Space's address and play against it in the browser.
# Upload this file and space/README.md to a new Docker Space (see the README).
FROM node:22-bookworm-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends git python3 python3-venv ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Spaces run as user 1000; Showdown writes logs next to itself, so it owns the app.
RUN userdel -r node 2>/dev/null; useradd -m -u 1000 user
USER user
WORKDIR /home/user

# The bot, its trained weights, Showdown at the pinned commit, CPU-only torch.
# To pick up new commits, use "Factory rebuild" in the Space's settings.
RUN git clone --depth 1 https://github.com/wvanderharst/pokemon.git app \
 && cd app && TORCH_CUDA=cpu bash setup.sh \
 && rm -rf ~/.cache

WORKDIR /home/user/app
EXPOSE 7860
# Starts Showdown on 7860 (the Space's port), logs the bot in as "vgcbot" and
# accepts every challenge. --ckpt checkpoints/small.pt plays the smaller bot.
CMD [".venv/bin/python", "-m", "vgcbot.play", "--port", "7860"]
