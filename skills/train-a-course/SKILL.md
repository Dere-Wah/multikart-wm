---
name: train-a-course
description: Train multikart-wm on a Mario Kart DS course from your own copy of the game - record races, build the cache, train the transition model, the autoencoder and the kart renderer, and optionally the free-camera renderer, an evaluation report and wandb logging. Use when asked to train a course or to record data for one.
---

# Train the world model on a course

In: your copy of Mario Kart DS (USA) as `roms/mkds.nds`, and a course (`TRACK`, its name in `recorder/tracks.py`, e.g.
`waluigi_pinball`). Out, in `DATA/TRACK/runs/`: the transition model (`long-play/`), the autoencoder (`autoencoder/`)
and the kart renderer (`renderer/`), ready for [`local-demo`](../local-demo/SKILL.md).

```
1 savestate ─> 2 state races ─> 3 cache ─> 4 transition model ─────────────────────────┐
           └─> 5 races with views (beside 2 to 4) ─> 6 autoencoder ─> kart renderer ─> 7 play it
```

## Before starting

- `mise run install:train` (`WANDB=1` adds wandb). Set `TRACK`, and `DATA` to a disk with room in `mise.local.toml`:
  the cache takes 0.3 to 2 TB, the races with views about 600 GB.
- GPUs: `GPUS` per run. On 8 datacenter GPUs a course takes about 7 hours once its races are recorded; fewer GPUs
  take longer with the same settings. Recording runs on CPU cores (`JOBS` processes).
- wandb is optional: `WANDB=PROJECT` logs every run there too. Without it, metrics are in each run's `log.jsonl` and
  the renderers' evaluation images in their run folders.

## 1. Savestate

```bash
mise run savestate                                     # roms/TRACK_vs.dst; DATA/TRACK/menu.png shows the last frame
KIND=probe RACES=6 JOBS=6 mise run record              # a probe: 6 to 8 karts should finish each race
```

If karts fall or stand still in the probe, usually in one place over and over, add the course to `TUNING` in
`recorder/bot/driver.py`, as its comment explains.

## 2. State races

```bash
RACES=30000 JOBS=64 mise run record                    # DATA/TRACK/state, then the audit
```

The same command resumes. Look into every check the audit fails before training: a bug, or something the course does.

## 3. Cache

```bash
mise run cache                                         # DATA/TRACK/cache, then the check on the CPU ("ok": true)
```

The check prints what the course has. Question an object you know moves that is missing from `object_ids`, and one in
`objects_that_travel` that should stay in place.

## 4. Transition model

```bash
mise run train:transition                              # 160,000 steps from scratch
mise run train:long-play                               # 10,000 more: karts on the road, boxes and objects in place
```

Without the second, karts float over the road where the course climbs, and item boxes and objects that never move
wander off in long play. Optional: `mise run evaluate` writes the long-play report (3 minutes of play, per 15 s:
floating karts, teleports, boxes and objects out of place, next to the recordings); a share that grows with time is an
error that adds up.

## 5. Races with views

```bash
KIND=views SEED=100000 RACES=500 JOBS=40 mise run record   # about 49 hours of racing, 1 GB a race
```

Seeds from 100000 keep them apart from the state races. Races with seed % 20 == 0 are held out everywhere.

## 6. Autoencoder and kart renderer

```bash
mise run train:autoencoder                             # writes DATA/TRACK/views/course.json first
mise run train:renderer
```

`BATCH` is per GPU here: keep 384 frames a step for the autoencoder and 768 for the renderer. The picture improves
most while the learning rate falls, so set `STEPS` to the length you mean to train. Compare the first evaluation images
(`eval_*.png`) with the recorded frames beside them.

## 7. Play it

Follow [`local-demo`](../local-demo/SKILL.md).

## Optional: the free-camera renderer

A fine-tune of the kart renderer that draws the race from any camera. Record no-clip views for the races of step 5,
then train:

```bash
uv run python -m recorder.record --track $TRACK --out $DATA/$TRACK/views --existing --noclip-views 1
mise run train:free-camera
uv run python -m renderer.free_camera.film --checkpoint $DATA/$TRACK/runs/free-camera/checkpoint.pt \
  --ae $DATA/$TRACK/runs/autoencoder/checkpoint.pt --race $DATA/$TRACK/views/race_100000.h5 --orbit 0 --out film.mp4
```
