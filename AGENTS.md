# Agent instructions

multikart-wm is a multiplayer world model of Mario Kart DS: a transition model predicts the race state from every
player's keys, and a renderer draws each player's view from the state. Read README.md first.

Skills, read the matching one before acting:

- [`skills/local-demo`](skills/local-demo/SKILL.md): play the model locally in the browser.
- [`skills/train-a-course`](skills/train-a-course/SKILL.md): train a course from the user's own copy of the game.

Rules:

- Never commit the ROM, savestates, the game's save memory, races, caches, checkpoints, or images and videos made from
  the game. They stay in `roms/`, `out/` or the user's `DATA` folder.
- `mise run lint` passes before every commit.
- `recorder/` is the only code that runs the game; the models read only what it records.
- The code documents itself where a constant, field or function is defined; a folder's README explains how its parts fit.
