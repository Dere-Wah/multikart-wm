---
name: local-demo
description: Play a course you trained with multikart-wm locally in the browser. Use when asked to run, play or try the demo, or to play a trained course.
---

# Play a trained course locally

One race on one course, in the browser: you drive any of the 8 karts, the bot drives the others, and every frame is
drawn by the renderer from the state the transition model predicts.

## Needs

- A course trained with [`train-a-course`](../train-a-course/SKILL.md): `DATA/TRACK/runs/long-play`, `runs/renderer` and
  `runs/autoencoder`.
- Linux x86_64 with an NVIDIA GPU (about 10 GB of memory). Without one, `DEVICE=cpu` runs a step every few seconds.
- Your own copy of Mario Kart DS (USA), as `roms/mkds.nds`: the demo records a short race from it to start from, and
  reads the course's route for the bot.

## Steps

```bash
export TRACK=waluigi_pinball DATA=/where/you/trained
mise run demo:record                         # the savestate if missing, then one short race: DATA/TRACK/start
mise run demo:weights                        # demo/weights/TRACK: your checkpoints, and that race laid out for them
mise run demo                                # http://localhost:8080
```

`PORT` and `DEVICE` change the server's. The first start compiles the models and captures their CUDA graphs, about a
minute. Other checkpoints than the runs' last: `uv run python -m demo.model.weights --help`.

## Playing

Pick a racer and press Start race. Arrows or X/Z to accelerate, brake and steer, Space to hop and drift, C to use an
item, 1-8 to take another kart. Watch follows a kart the bot drives.
