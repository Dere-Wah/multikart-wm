# Demo

One race on one course, played in the browser: you drive any kart, the bot drives the others.

```
page ──keys──> server ──> transition model ──> next state ──> kart renderer ──> the followed kart's view ──> page
```

| Part | What it does |
|---|---|
| `model/weights.py` | a course's weights folder: the models, and a race recorded from your copy laid out for them |
| `model/race.py` | the race: the transition model steps it, the bot drives the karts nobody holds, the renderer draws a view |
| `model/server.py` | runs the race at 15 steps a second and serves the page and its WebSocket |
| `client/` | the page: the view, the racers, a map from the bot's route, the keys |

How to run it: [`skills/local-demo`](../skills/local-demo/SKILL.md).
