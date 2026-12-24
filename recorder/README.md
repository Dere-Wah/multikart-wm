# Recorder

The real game, in DeSmuME, from your own copy of Mario Kart DS (USA): reading its race state from memory, driving it,
and recording races. The models train on what it records; at play time the demo uses only the bot (`bot/`) and the
field names (`fields.py`).

| Module | What it holds |
|---|---|
| `emu.py`, `addresses.py` | the emulator for one race, and the RAM and code addresses it reads and writes, each with what it does |
| `state.py`, `fields.py` | the race state read from memory: karts, items, item boxes, course objects (`fields.py` names every column) |
| `menu.py`, `tracks.py` | the menus up to a VS race on any of the 32 courses (`python -m recorder.menu --vs`), and the courses |
| `bot/` | the bot that drives every kart, along the route the ROM gives each course (from [kart-wm](https://github.com/aliabbaspanju/kart-wm), MIT) |
| `camera.py`, `freecam.py`, `collision.py`, `animation.py` | the views' cameras, a free camera, the course's surfaces, its texture animations |
| `record.py`, `launch.sh` | recording races (`python -m recorder.record`), many at once (`launch.sh`) |
| `audit.py` | checks of a folder of races before training on them |

## Record

The bot drives all 8 karts through a race, once: the true race. With views, the race is then replayed once per kart
with the view on that kart, and once more with a free camera. The game is deterministic, so the replays are the same
race, and every view, every kart's state and every key line up step by step.

| Kind of run | Holds | For |
|---|---|---|
| state only (`--state-only`) | the true race: state and keys, about 1 MB | the transition model, tens of thousands of races |
| with views | the same, and 9 views (8 karts, the free camera), about 1 GB | the renderers, about 49 hours of racing |

```bash
uv run python -m recorder.record --track $TRACK --out $OUT --races 1 --seed 0     # with views; --state-only without
recorder/launch.sh $OUT FIRST_SEED RACES JOBS --track $TRACK                       # many at once; the same command resumes
uv run python -m recorder.audit $OUT                                               # before training on a folder
```

- Give state-only runs and runs with views different seeds. Races with seed % 20 == 0 are held out everywhere.
- `--max-frames` caps a race. Set it so that most karts finish: 14,400 on Yoshi Falls, 21,600 on Waluigi Pinball.
- A run with views needs about 5 CPU cores and 12 GB of temporary space in its output folder. It waits before a race
  while that disk has less than `--keep-free` GB (50).

## A race file

One HDF5 file. Every array starts with the T steps of the race; a step is 4 game frames, 15 steps a second.

| Array | Shape | Content |
|---|---|---|
| `keys` | (T, 8) | the key bits each kart held from this step to the next |
| `kart` | (T, 8, 39) | each kart: pose, speed, progress, effects, items, drift, hits, floor (`fields.py`) |
| `kart_extra`, `kart_flags` | (T, 8, 3) | each kart's up direction; the game's own state bits for it |
| `race`, `leaderboard` | (T, 3), (T, 8) | race frame, phase, karts finished; the order |
| `items` | (T, 75, 7) | one fixed row per item the game allocates: active, position, velocity |
| `item_boxes` | (T, B, 5) | present, frames since taken, position |
| `objects` | (T, O, 192) | the course's objects (pinballs, flippers, ...), each its whole memory record |
| `frames` | (T, 9, 192, 256, 3) | the views, lossless, in chunks of 64 steps of one view |
| `camera`, `hud_shown`, `free_camera_mode` | | each view's camera, whether it shows the HUD, what the free camera did |

The attributes hold the names of the columns and codes, the characters, the seed and the savestate: with the keys,
enough to run the race again.

## No-clip views (for the free-camera renderer)

`--noclip-views 1` also records a camera that flies anywhere over the course and looks in any direction, staying out
of walls and floors, into `noclip_<seed>.h5` beside `race_<seed>.h5`. With `--existing`, races already recorded get
these views and keep their files.

## What makes the data varied

- Each kart gets its own driving style, from careful to reckless. Two karts per race, drawn at random, drive well.
- For 30% of item pickups the recorder picks the item, so rare ones and their effects appear.
- Every kart races to its own finish. Left alone, the game ends the race when the first player finishes.
