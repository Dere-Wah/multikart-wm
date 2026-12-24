// The demo's page: the view of the followed kart, the racers, a map, and the keys the player holds.
// It talks to demo/model/server.py over one WebSocket.

const NAMES = {
  CHAR_MARIO: "Mario",
  CHAR_DK: "Donkey Kong",
  CHAR_KINOPIO: "Toad",
  CHAR_KOOPA: "Bowser",
  CHAR_PEACH: "Peach",
  CHAR_WARIO: "Wario",
  CHAR_YOSHI: "Yoshi",
  CHAR_LUIGI: "Luigi",
  CHAR_KARON: "Dry Bones",
  CHAR_DAISY: "Daisy",
  CHAR_WALUIGI: "Waluigi",
  CHAR_ROBO: "R.O.B.",
  CHAR_HEYHO: "Shy Guy",
};
const COLORS = ["#ff4f6d", "#ffb347", "#ffe066", "#6ee7a8", "#4fd1ff", "#7c8cff", "#d07cff", "#f2f2f2"];
// The game's keys, from the keyboard's.
const KEYS = {
  ArrowUp: "A", KeyX: "A",
  ArrowDown: "B", KeyZ: "B",
  ArrowLeft: "LEFT", ArrowRight: "RIGHT",
  Space: "R", ShiftLeft: "R", ShiftRight: "R",
  KeyC: "L",
};

const $ = (id) => document.getElementById(id);
const view = $("view").getContext("2d");
const map = $("map").getContext("2d");
let socket = null;
let course = null;
let race = null;
const held = new Set();

function send(message) {
  if (socket && socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
}

function connect() {
  socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  socket.binaryType = "blob";
  socket.onmessage = async (event) => {
    if (typeof event.data !== "string") {
      const frame = await createImageBitmap(event.data);
      view.imageSmoothingEnabled = false;
      view.drawImage(frame, 0, 0, 256, 192);
      return;
    }
    const message = JSON.parse(event.data);
    if (message.type === "course") {
      course = message;
      $("course").textContent = title(course.course);
      fitMap();
    } else if (message.type === "race") {
      race = message;
      update();
    }
  };
  socket.onclose = () => {
    $("course").textContent = "disconnected: reload to play";
    $("overlay").innerHTML = `<div class="banner"><h3>Disconnected</h3><p>Reload the page to play again.</p></div>`;
  };
}

function title(name) {
  return name.split("_").map((w) => w[0].toUpperCase() + w.slice(1)).join(" ");
}

function name(k) {
  return course ? NAMES[course.characters[k]] || course.characters[k] : `Kart ${k + 1}`;
}

function update() {
  const karts = race.karts;
  const me = karts[race.kart];
  $("place").textContent = race.phase === "grid" ? "–" : `${me.place} / 8`;
  $("lap").textContent = race.phase === "grid" ? "–" : me.finished ? "finished" : `${Math.max(1, Math.min(me.lap, course.laps))} / ${course.laps}`;
  $("item").textContent = me.roulette ? "…" : me.item || "–";
  $("time").textContent = race.seconds.toFixed(2);
  $("start").disabled = race.phase === "countdown" || race.phase === "race";
  racers(karts);
  overlay(karts);
  drawMap(karts);
}

function racers(karts) {
  const order = karts.map((k, i) => i).sort((a, b) => karts[a].place - karts[b].place);
  const list = $("racers");
  list.replaceChildren(
    ...order.map((k) => {
      const li = document.createElement("li");
      const you = race.driving && race.kart === k;
      li.className = `${race.kart === k ? "followed" : ""} ${you ? "you" : ""}`;
      const status = you ? "you" : karts[k].finished ? `finished ${karts[k].time.toFixed(2)}` : "bot";
      li.innerHTML = `
        <span class="place">${karts[k].place}</span>
        <span class="dot" style="background:${COLORS[k]}"></span>
        <span class="name">${name(k)}<small>${status}</small></span>
        <span class="actions">
          <button data-take="${k}" class="${you ? "on" : ""}">Drive</button>
          <button data-watch="${k}" class="${race.kart === k && !race.driving ? "on" : ""}">Watch</button>
        </span>`;
      return li;
    }),
  );
}

function overlay(karts) {
  const box = $("overlay");
  if (race.phase === "grid") {
    const who = race.driving ? `You drive ${name(race.kart)}.` : "Pick a racer to drive, or watch the bots.";
    box.innerHTML = `<div class="banner"><h3>On the grid</h3><p>${who} Press Start race.</p></div>`;
  } else if (race.phase === "countdown") {
    box.innerHTML = `<div class="count">${race.countdown}</div>`;
  } else if (race.phase === "results") {
    const order = karts.map((k, i) => i).sort((a, b) => karts[a].place - karts[b].place);
    const rows = order
      .map((k) => {
        const time = karts[k].finished ? karts[k].time.toFixed(2) : "–";
        const you = race.driving && race.kart === k ? "you" : "";
        return `<tr class="${you}"><td>${karts[k].place}</td><td>${name(k)}</td><td>${time}</td></tr>`;
      })
      .join("");
    box.innerHTML = `<div class="banner"><h3>Results</h3><table>${rows}</table></div>`;
  } else {
    box.innerHTML = "";
  }
}

// The map: the bot's route around the lap, drawn as the road, with every kart on it.
let place = null;

function fitMap() {
  const pts = course.map.points;
  const xs = pts.map((p) => p[0]);
  const zs = pts.map((p) => p[1]);
  const pad = course.map.half_width * 2;
  const x0 = Math.min(...xs) - pad, x1 = Math.max(...xs) + pad;
  const z0 = Math.min(...zs) - pad, z1 = Math.max(...zs) + pad;
  const canvas = $("map");
  const scale = Math.min(canvas.width / (x1 - x0), canvas.height / (z1 - z0));
  const ox = (canvas.width - (x1 - x0) * scale) / 2, oz = (canvas.height - (z1 - z0) * scale) / 2;
  place = { at: (x, z) => [ox + (x - x0) * scale, oz + (z - z0) * scale], scale };
}

function drawMap(karts) {
  if (!place) return;
  const canvas = $("map");
  map.clearRect(0, 0, canvas.width, canvas.height);
  const road = course.map.points.map(([x, z]) => place.at(x, z));
  map.lineJoin = map.lineCap = "round";
  for (const [color, width] of [["#26304f", course.map.half_width * 2 * place.scale + 6], ["#3a4670", course.map.half_width * 2 * place.scale]]) {
    map.strokeStyle = color;
    map.lineWidth = Math.max(width, 3);
    map.beginPath();
    road.forEach(([x, y], i) => (i ? map.lineTo(x, y) : map.moveTo(x, y)));
    map.closePath();
    map.stroke();
  }
  karts.forEach((k, i) => {
    const [x, y] = place.at(k.x, k.z);
    const mine = i === race.kart;
    map.fillStyle = COLORS[i];
    map.strokeStyle = mine ? "#fff" : "#0b1020";
    map.lineWidth = mine ? 2.5 : 1.5;
    map.beginPath();
    map.arc(x, y, mine ? 6 : 4.5, 0, 2 * Math.PI);
    map.fill();
    map.stroke();
  });
}

$("racers").addEventListener("click", (event) => {
  const take = event.target.dataset.take, watch = event.target.dataset.watch;
  if (take !== undefined) send({ type: "take", kart: Number(take) });
  if (watch !== undefined) send({ type: "watch", kart: Number(watch) });
});
$("start").addEventListener("click", () => send({ type: "start" }));

function keys(event, down) {
  if (event.code.startsWith("Digit") && down) {
    const k = Number(event.code.slice(5)) - 1;
    if (k >= 0 && k < 8) send({ type: "take", kart: k });
    return;
  }
  const key = KEYS[event.code];
  if (!key) return;
  event.preventDefault();
  if (down === held.has(key)) return;
  down ? held.add(key) : held.delete(key);
  send({ type: "keys", held: [...held] });
}
window.addEventListener("keydown", (e) => keys(e, true));
window.addEventListener("keyup", (e) => keys(e, false));
window.addEventListener("blur", () => {
  held.clear();
  send({ type: "keys", held: [] });
});

connect();
