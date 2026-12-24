"""The demo's local server: one race on one course, played from a web page.

    python -m demo.model.server --weights demo/weights/waluigi_pinball [--port 8080] [--device cuda]

It serves the page (demo/client) and a WebSocket, /ws. The page takes any kart, starts a race and sends the keys it
holds; the server runs the race at 15 steps a second and sends back, every step, the view of the kart the page follows
(a JPEG, binary) and the race (JSON). The bot drives every kart the player does not. One page plays at a time: a new
one takes over.

From the page:   {"type": "take", "kart": k}     follow kart k and drive it
                 {"type": "watch", "kart": k}    follow kart k, the bot driving it
                 {"type": "keys", "held": [...]} the keys held (race.PLAYER_KEYS)
                 {"type": "start"}               a new race, after a countdown
To the page:     {"type": "course", ...}         on connecting: the course, the characters, its map
                 {"type": "race", ...}           every step: the phase, the race time, every kart's standing
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aiohttp import WSMsgType, web
from PIL import Image

from demo.model.race import PLAYER_KEYS, STEPS_PER_SECOND, Race

CLIENT = Path(__file__).resolve().parents[1] / "client"
COUNTDOWN = 3 * STEPS_PER_SECOND
FINISHED_HOLD = 3 * STEPS_PER_SECOND  # the race goes on this long after the player's kart finishes
RESULTS = 8 * STEPS_PER_SECOND
RACE_CAP = 4 * 60 * STEPS_PER_SECOND


class Game:
    """The race's phases around a Race: on the grid, the countdown, racing, the results. Its methods run on the model's
    thread; the page's messages only set what the next step reads."""

    def __init__(self, race: Race):
        self.race, self.kart, self.driving, self.held = race, 0, False, set()
        self.phase, self.left, self.wanted = "grid", 0, None
        self.page = None  # the page playing: its WebSocket

    def tick(self):
        """One step: the followed kart's view of the race as it stands, then the race moves on. (jpeg, status)."""
        if self.wanted == "start":
            self.race.reset()
            self.phase, self.left = "countdown", COUNTDOWN
        self.wanted = None
        frame = self.race.draw(self.kart, still=self.phase in ("grid", "countdown"))
        if self.phase == "countdown":
            self.left -= 1
            if self.left == 0:
                self.phase = "race"
        elif self.phase == "race":
            self.race.step({self.kart: set(self.held)} if self.driving else {})
            karts = self.race.standings()
            done = karts[self.kart]["finished"] if self.driving else all(k["finished"] for k in karts)
            if done and self.left == 0:
                self.left = FINISHED_HOLD
            elif self.left > 0:
                self.left -= 1
                if self.left == 0:
                    self.phase, self.left = "results", RESULTS
            if self.race.steps >= RACE_CAP and self.phase == "race":
                self.phase, self.left = "results", RESULTS
        elif self.phase == "results":
            self.left -= 1
            if self.left == 0:
                self.race.reset()
                self.phase = "grid"
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, "JPEG", quality=92)
        status = dict(
            type="race",
            phase=self.phase,
            countdown=-(-self.left // STEPS_PER_SECOND) if self.phase == "countdown" else 0,
            seconds=round(self.race.steps / STEPS_PER_SECOND, 2) if self.phase in ("race", "results") else 0.0,
            kart=self.kart,
            driving=self.driving,
            karts=self.race.standings(),
        )
        return buf.getvalue(), status

    def on_message(self, msg):
        kind = msg.get("type")
        if kind in ("take", "watch") and 0 <= int(msg.get("kart", -1)) < 8:
            self.kart, self.driving, self.held = int(msg["kart"]), kind == "take", set()
        elif kind == "keys":
            self.held = {k for k in msg.get("held", []) if k in PLAYER_KEYS}
        elif kind == "start":
            self.wanted = "start"


async def page(request):
    return web.FileResponse(CLIENT / "index.html")


async def socket(request):
    app, game = request.app, request.app["game"]
    ws = web.WebSocketResponse(heartbeat=10)
    await ws.prepare(request)
    if game.page is not None:
        await game.page.close(message=b"another page took over")
    game.page = ws
    race = game.race
    await ws.send_json(
        dict(
            type="course",
            course=app["course"],
            laps=race.races.laps,
            characters=race.character_names(),
            map=race.route(),
        )
    )
    async for msg in ws:
        if msg.type == WSMsgType.TEXT:
            game.on_message(json.loads(msg.data))
    if game.page is ws:
        game.page, game.held = None, set()
    return ws


async def run(app):
    """The race's clock: a step every 1/15 s while a page is connected."""
    loop, game = asyncio.get_running_loop(), app["game"]
    due = time.monotonic()
    while True:
        ws = game.page
        if ws is None:
            await asyncio.sleep(0.1)
            due = time.monotonic()
            continue
        frame, status = await loop.run_in_executor(app["model"], game.tick)
        if not ws.closed:
            try:
                await ws.send_bytes(frame)
                await ws.send_json(status)
            except ConnectionResetError:
                pass
        due = max(due + 1 / STEPS_PER_SECOND, time.monotonic() - 1 / STEPS_PER_SECOND)
        await asyncio.sleep(max(0.0, due - time.monotonic()))


async def start_clock(app):
    app["clock"] = asyncio.create_task(run(app))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, type=Path, help="a course's weights folder (demo.model.weights)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-compile", action="store_true", help="skip compiling and CUDA graphs (slower steps)")
    p.add_argument("--renderer-steps", type=int, default=4, help="the renderer's sampling steps (1 to 8)")
    args = p.parse_args()

    model = ThreadPoolExecutor(1)  # the models are loaded and run on one thread, which holds their CUDA graphs
    print(f"loading {args.weights} on {args.device}", flush=True)
    race = model.submit(
        Race, args.weights, args.device, not args.no_compile, renderer_steps=args.renderer_steps
    ).result()
    app = web.Application()
    app.update(game=Game(race), model=model, course=args.weights.name)
    app.router.add_get("/", page)
    app.router.add_get("/ws", socket)
    app.router.add_static("/", CLIENT)
    app.on_startup.append(start_clock)
    print(f"open http://{args.host}:{args.port}", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
