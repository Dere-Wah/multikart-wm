# Renderers

A renderer draws the race from its state and never changes it. All players' views come from the same state, so they
agree. Each renderer offers named tracks through one interface ([`__init__.py`](__init__.py)).

| Renderer | Draws | How |
|---|---|---|
| [`learned/`](learned) | each kart's view, `view_0` to `view_7` | a flow-matching transformer in an autoencoder's latent, from one step of the state; the chase camera is learned |
| [`free_camera/`](free_camera) | the race from any camera, `free_0`, ... | optional: a fine-tune of `learned/` that takes the camera as an input |

Both are trained per course and share its autoencoder; what they know of the course (its extent, height range, kart
tilt, objects and texture animations) is in its `course.json` (`learned/course.py`), kept in each checkpoint.

| File | What it holds |
|---|---|
| `learned/autoencoder.py` | the autoencoder (256x192 frames to 32x24x16 latents) and its training |
| `learned/model.py`, `learned/train.py` | the kart renderer and its training |
| `learned/features.py`, `learned/data.py` | one step's inputs seen from a kart; race files with views to batches |
| `learned/play.py` | a trained renderer drawing the views of a race step by step, as CUDA graphs |
| `free_camera/` | what the free-camera renderer changes; `film.py` films a race from a camera circling a kart |
