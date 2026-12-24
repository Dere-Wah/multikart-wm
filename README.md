<p align="center"><img src="assets/title.png" alt="Multikart WM" width="620"></p>

<p align="center">A multiplayer world model of Mario Kart DS. Up to 8 players, no game code at play time.</p>

<p align="center">
  <a href="https://multikart.derewah.dev"><img src="assets/play.png" alt="Play the multiplayer demo" height="42"></a>
  &nbsp;
  <a href="https://derewah.dev/projects/multikart-wm"><img src="assets/read.png" alt="Read the blog post" height="42"></a>
</p>

<p align="center"><img src="assets/preview.gif" alt="Five players' views and a free camera of one race on Waluigi Pinball, every frame drawn by the model" width="760"></p>

A **transition model** predicts the race state (every kart, item, item box and moving course object) 15 times a second
from every player's keys, and a **renderer** per player draws that player's view from the state. One model per course.

<p align="center"><img src="assets/architecture.png" alt="The transition model reads the last 96 steps of the race state and every player's keys and writes the next step back into it, 15 times a second; a renderer per player draws that player's view from the race state." width="860"></p>

## Train a course and play it

Linux with NVIDIA GPUs, [mise](https://mise.jdx.dev), and your own copy of Mario Kart DS (USA) as `roms/mkds.nds`.
[`skills/train-a-course`](skills/train-a-course/SKILL.md) trains any of the game's 32 courses, from recording races to
the transition model and the renderer; [`skills/local-demo`](skills/local-demo/SKILL.md) then plays them in the browser:

```bash
mise trust && mise install && mise run install
TRACK=waluigi_pinball mise run demo:record    # a short race the demo starts from, recorded from your copy
TRACK=waluigi_pinball mise run demo:weights   # your trained models and that race
TRACK=waluigi_pinball mise run demo           # http://localhost:8080
```

## Layout

| Folder | What it is |
|---|---|
| [`recorder/`](recorder) | the real game in an emulator, from your copy: its race state, the bot, recording races |
| [`transition/`](transition) | the transition model: the training cache, the model, training, evaluation |
| [`renderer/`](renderer) | the kart renderer and its autoencoder, and the optional free-camera renderer |
| [`demo/`](demo) | a local server running one race (`model/`) and the page to play it (`client/`) |
| [`skills/`](skills) | step-by-step guides, for you or a coding agent |

## Links

- [AI Mario Kart](https://derewah.dev/projects/ai-mariokart): my first Mario Kart world model, on Mario Kart 64
- [kart-wm](https://github.com/aliabbaspanju/kart-wm) by Ali Panju: a world model of Mario Kart DS
- [Beyond Pixels](https://kyutai.org/beyondpixels/) by Kyutai: state-centric world models

Fan project, not affiliated with Nintendo. MIT license ([LICENSE](LICENSE)).
