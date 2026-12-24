# Transition model

Predicts the next step of the race state (4 game frames) from the last 96 steps and every kart's keys
(`model.py`). Each field's treatment is in [`state/fields.py`](state/fields.py); what a course adds, its course objects
and kart state bits, in [`state/spec.py`](state/spec.py).

| Module | What it holds |
|---|---|
| `state/` | the default fields, a course's spec, and finding that spec from a course's races |
| `data.py` | race files to the training cache (`python -m transition.data build`), the cache to batches, predictions back to race states (`Races`) |
| `model.py` | the model: a space-time encoder with a cache for play, a generator of every field of the next step, its losses |
| `train.py` | training (`python -m transition.train`, under `torchrun` on several GPUs) |
| `evaluation.py` | held-out one-step error, rollouts, bot-driven rollouts, and the long-play report (`python -m transition.evaluation`) |
| `checkpoint.py` | loads a checkpoint with the `Races` that encode its inputs |
| `check.py` | checks a course's cache on the CPU before training |

What makes long play hold: Diffusion Forcing on the history (`--forcing`), batches whose history the model
regenerated itself (`--resample-history`), and a fine-tune that tells each kart its height over the road and each box
and object how far it is from its place, with both put out of place in training (`--road-height`, `--height-drift`,
`--object-drift`). Race progress is computed from lap and lap progress, as the game does, never learned.

The commands, the same for every course, are in [`skills/train-a-course`](../skills/train-a-course/SKILL.md).
