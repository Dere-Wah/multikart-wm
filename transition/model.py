"""The transition model: an encoder over the race's recent past and a generator of its next step.

The encoder reads the last `window` steps, every step its own tokens: 8 karts, 75 item rows, the item boxes and
course objects, and the race. Each layer attends within a step (between all tokens, biased by the distance between
them and by last step's bumps) and along each token's own past (causal, rotary time positions), so a token keeps a
memory of the entity it stands for: what a kart has been doing for the last seconds, who threw an item and when,
how long a roulette or a spin-out has lasted. Nothing about the game is given; what is kept of the past is learned.

The generator produces every field of the next step together, from each entity's encoder output:

- continuous changes (positions, velocities, timers, ...) by flow matching;
- every category and yes/no event (drift, held item, falling, lap crossing, a box restarting, ...) starts masked and
  is revealed a few at a time during the flow steps (masked discrete flow), drawn from the model's probabilities;
- pair events live on pairs of tokens: a bump on each pair of karts, a pickup on each kart and box. Each is decided
  from both tokens and their offset, and once revealed it biases the attention between the two.

It never feeds into later steps, so in training every step of a sequence is generated at once, each at its own flow
time, and the past the encoder sees is the same in training and in play: states, never half-generated ones.

Diffusion Forcing (Chen et al. 2024): in training each step's motion is noised at its own level, told to the
encoder; the target is the true next step from the noised state. In play the level is 0.

In play, a Cache keeps each encoder layer's keys and values of every token's past, so a step costs the encoder only
its own tokens (play()); GraphedPlay replays a whole step as one CUDA graph.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from transition.state.fields import CHARACTERS, ITEM_STEP_FEATURES, ITEM_TYPES, ITEMS, KART_MODELS, KARTS, KEY_BITS

C_ITEM = 6  # an item row's continuous values: position and velocity
# The learned map: trainable grids laid over the course from above (the spec's map_extent), at several resolutions;
# each kart reads the cells under it. They start random and training fills them in; nothing about the course is given.
MAP_CELLS = (64, 128, 256, 512)  # cells across x per level: about 75 down to 9 units on Yoshi Falls
MAP_CHANNELS = 8


def mlp(i, o, hidden=None):
    hidden = hidden or o
    return nn.Sequential(nn.Linear(i, hidden), nn.GELU(), nn.Linear(hidden, o))


def timestep_embedding(tau, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=tau.device) / half)
    args = tau[:, None] * 1000 * freqs
    return torch.cat([args.cos(), args.sin()], -1)


def _rope(x, pos):
    """Rotary positions along time: x (..., T, D) at positions pos (T,), or per row of x (..., 1, T)."""
    d = x.shape[-1] // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(d, device=x.device) / d)
    a = pos.float()[..., None] * freqs
    cos, sin = a.cos().to(x.dtype), a.sin().to(x.dtype)
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


def _groups(sizes):
    """(start, size) of each variable's logits laid side by side."""
    out, a = [], 0
    for n in sizes:
        out.append((a, n))
        a += n
    return out


class Block(nn.Module):
    """The generator's block: pre-norm transformer with adaLN-Zero modulation by the flow time (DiT)."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.mlp = mlp(width, width, 4 * width)
        self.mod = nn.Linear(width, 6 * width)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)

    def forward(self, x, c, bias):
        s1, b1, g1, s2, b2, g2 = self.mod(c)[:, None].chunk(6, -1)
        h = self.norm1(x) * (1 + s1) + b1
        B, N, W = h.shape
        q, k, v = self.qkv(h).view(B, N, 3, self.heads, W // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + g1 * self.proj(a.transpose(1, 2).reshape(B, N, W))
        return x + g2 * self.mlp(self.norm2(x) * (1 + s2) + b2)


class SpaceTimeBlock(nn.Module):
    """The encoder's block: attention within each step (biased), then along each token's own past (causal), then
    an MLP."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm_s, self.norm_t, self.norm_m = (nn.LayerNorm(width) for _ in range(3))
        self.qkv_s, self.qkv_t = nn.Linear(width, 3 * width), nn.Linear(width, 3 * width)
        self.proj_s, self.proj_t = nn.Linear(width, width), nn.Linear(width, width)
        self.mlp = mlp(width, width, 4 * width)

    def _heads(self, x):
        n, L, W3 = x.shape  # queries, keys and values side by side
        return x.view(n, L, 3, self.heads, W3 // 3 // self.heads).permute(2, 0, 3, 1, 4)  # 3, n, h, L, d

    def spatial(self, x, bias):
        """x (B, T, N, W) -> the within-step attention's update."""
        B, T, N, W = x.shape
        q, k, v = self._heads(self.qkv_s(self.norm_s(x)).reshape(B * T, N, 3 * W))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.proj_s(a.transpose(1, 2).reshape(B, T, N, W))

    def temporal_qkv(self, x, pos):
        """x (B, T, N, W) -> per token (B * N) queries, keys, values along time, rotated by pos (T,)."""
        B, T, N, W = x.shape
        h = self.qkv_t(self.norm_t(x)).permute(0, 2, 1, 3).reshape(B * N, T, 3 * W)
        q, k, v = self._heads(h)
        return _rope(q, pos), _rope(k, pos), v

    def temporal_out(self, a, B, N):
        _, h, T, d = a.shape
        return self.proj_t(a.transpose(1, 2).reshape(B, N, T, h * d).permute(0, 2, 1, 3))

    def forward(self, x, bias, pos):
        x = x + self.spatial(x, bias)
        B, _, N, _ = x.shape
        q, k, v = self.temporal_qkv(x, pos)
        x = x + self.temporal_out(F.scaled_dot_product_attention(q, k, v, is_causal=True), B, N)
        return x + self.mlp(self.norm_m(x))

    def step(self, x, bias, pos, past):
        """One new step x (B, 1, N, W) after the cached past (keys, values (B * N, h, P, d) or None)."""
        x = x + self.spatial(x, bias)
        B, _, N, _ = x.shape
        q, k, v = self.temporal_qkv(x, pos)
        if past is not None:
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        x = x + self.temporal_out(F.scaled_dot_product_attention(q, k, v), B, N)
        return x + self.mlp(self.norm_m(x)), (k, v)


class StateEmbed(nn.Module):
    """A token's noisy continuous values and its discrete variables (each a class, or masked: its size)."""

    def __init__(self, n_cont, sizes, width):
        super().__init__()
        self.lin = nn.Linear(n_cont, width)
        offsets = [0]
        for n in sizes[:-1]:
            offsets.append(offsets[-1] + n + 1)
        self.register_buffer("offsets", torch.tensor(offsets), persistent=False)
        self.emb = nn.Embedding(sum(n + 1 for n in sizes), width)

    def forward(self, x):
        cont, disc = x
        return self.lin(cont) + self.emb(disc + self.offsets).sum(-2)


class Cache:
    """The encoder's keys and values of the last `window` steps, per layer, for playing step by step."""

    def __init__(self, window):
        self.window, self.layers, self.steps, self.last = window, None, 0, None

    def add(self, kv):
        keep = self.window - 1  # the past a new step sees, as in training
        self.layers = [(k[:, :, -keep:], v[:, :, -keep:]) for k, v in kv]
        self.steps += 1

    def position(self, device):
        """The time position of the next step: (1,)."""
        return torch.tensor([self.steps], device=device)


class StaticCache(Cache):
    """A full Cache whose keys, values and step position stay in the same tensors, updated in place, so a CUDA graph
    can read and write them."""

    def __init__(self, cache):
        self.window, self.steps, self.last = cache.window, cache.steps, cache.last
        self.layers = [(k.clone(), v.clone()) for k, v in cache.layers]
        self.pos = cache.position(cache.layers[0][0].device)

    def load(self, cache):
        """Take the contents of another full Cache (a new race's, after prime())."""
        for (k, v), (k2, v2) in zip(self.layers, cache.layers, strict=True):
            k.copy_(k2)
            v.copy_(v2)
        self.pos.fill_(cache.steps)
        self.steps = cache.steps

    def add(self, kv):
        keep = self.window - 1
        for (k_buf, v_buf), (k, v) in zip(self.layers, kv, strict=True):
            k_buf.copy_(k[:, :, -keep:])
            v_buf.copy_(v[:, :, -keep:])
        self.pos += 1
        self.steps += 1

    def position(self, device):
        return self.pos


class TransitionModel(nn.Module):
    """See the module docstring. spec: the course's state spec (transition.state.spec); boxes: its rows of item
    boxes and course objects; window: the steps the encoder sees; enc_depth: encoder layers; depth: generator
    layers. road_height: each kart is told its height over the road (Races.fit_roads); box_own: each value of a box or
    object is told how far it is from what is usual for it (Races.fit_box_own). Both start at zero, so a fine-tune
    that adds them begins where the model was."""

    def __init__(
        self, spec, boxes, width=384, depth=4, heads=6, enc_depth=6, window=96, road_height=False, box_own=False
    ):
        super().__init__()
        self.spec, self.boxes, self.window, self.heads = spec, boxes, window, heads
        self.c_kart, self.kart_vars = spec.c_kart, spec.kart_vars
        # A box's step is like an item's: a yes/no restart, and two halves of its continuous values, its change when
        # it moves on and the place it restarts at when it restarts; the half not used goes to zero along the flow.
        self.c_box_one, self.c_box, self.box_vars = spec.c_box, 2 * spec.c_box, [2, 2]  # present, restart

        _, _, w, h = spec.map_extent
        self.map_grids = nn.ParameterList(
            nn.Parameter(torch.empty(1, MAP_CHANNELS, round(n * h / w), n).uniform_(-1e-2, 1e-2)) for n in MAP_CELLS
        )
        self.map_in = nn.Linear(MAP_CHANNELS * len(MAP_CELLS), width)
        # One step's tokens.
        self.kart_in = mlp(spec.typed_kart_step_features + len(KEY_BITS), width)
        self.char = nn.Embedding(len(CHARACTERS), width)
        self.kart_model = nn.Embedding(KART_MODELS, width)
        self.item_in = mlp(ITEM_STEP_FEATURES, width)
        self.item_type = nn.Embedding(len(ITEM_TYPES), width)
        self.item_row = nn.Embedding(ITEMS, width)
        self.box_in = mlp(spec.box_step_features, width)
        self.box_row = nn.Embedding(boxes, width)
        self.race_in = mlp(3, width)
        self.kind = nn.Embedding(4, width)  # kart, item, box, race
        self.level_in = nn.Linear(1, width)  # each step's Diffusion Forcing level
        self.height_in = nn.Linear(4, width) if road_height else None
        self.box_own_in = nn.Linear(2 * len(spec.box_columns), width) if box_own else None
        for layer in (self.level_in, self.height_in, self.box_own_in):
            if layer is not None:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        # Encoder.
        self.encoder = nn.ModuleList(SpaceTimeBlock(width, heads) for _ in range(enc_depth))
        self.enc_norm = nn.LayerNorm(width)
        self.enc_rel = mlp(4, heads, 64)
        self.enc_prev_bump = nn.Embedding(2, heads)
        # Generator.
        self.noisy_kart = StateEmbed(spec.c_kart, spec.kart_vars, width)
        self.noisy_item = StateEmbed(2 * C_ITEM, [2], width)
        self.noisy_box = StateEmbed(self.c_box, self.box_vars, width)
        self.time = mlp(256, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.final_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.final_mod = nn.Linear(width, 2 * width)
        self.kart_out = nn.Linear(width, spec.c_kart + sum(spec.kart_vars))
        self.item_out = nn.Linear(width, 2 * C_ITEM + 2)
        self.box_out = nn.Linear(width, self.c_box + sum(self.box_vars))
        self.bump_pair = mlp(2 * width + 4, 1, width)
        self.take_pair = mlp(2 * width + 4, 1, width)
        self.rel = mlp(4, heads, 64)
        self.bump_bias, self.take_bias = nn.Embedding(3, heads), nn.Embedding(3, heads)
        self.prev_bump_bias = nn.Embedding(2, heads)
        for layer in (self.final_mod, self.enc_prev_bump, self.bump_bias, self.take_bias, self.prev_bump_bias):
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(self.final_mod.bias)
        self.graph_safe = False  # GraphedPlay: draws that a CUDA graph can hold

    # ---------- encoder ----------

    def read_map(self, world):
        """The learned map's values under each kart (B, 8, channels x levels), blended between cells."""
        B = world.shape[0]
        x0, z0, w, h = self.spec.map_extent
        g = torch.stack([(world[..., 0] - x0) / w * 2 - 1, (world[..., 2] - z0) / h * 2 - 1], -1)
        g = g.reshape(1, B * KARTS, 1, 2).float()
        out = [
            F.grid_sample(m.float(), g, align_corners=False, padding_mode="border")[0, :, :, 0].T
            for m in self.map_grids
        ]
        return torch.cat(out, -1).reshape(B, KARTS, -1).to(world.dtype)

    def _tokens(self, inp, sl=slice(None)):
        """Input tokens of steps `sl`: (B, T, N, W)."""
        kart = self.kart_in(torch.cat([inp["seq_kart"][:, sl], inp["seq_keys"][:, sl]], -1))
        kart = kart + (self.char(inp["chars"]) + self.kart_model(inp["models"]))[:, None] + self.kind.weight[0]
        if self.height_in is not None:
            kart = kart + self.height_in(inp["seq_height"][:, sl])
        world = inp["seq_kart_world"][:, sl]
        B, T = world.shape[:2]
        kart = kart + self.map_in(self.read_map(world.reshape(B * T, KARTS, 3))).reshape(B, T, KARTS, -1)
        item = self.item_in(inp["seq_item"][:, sl]) + self.item_type(inp["item_type"])[:, None]
        item = item + self.item_row.weight + self.kind.weight[1]
        box = self.box_in(inp["seq_box"][:, sl]) + self.box_row.weight + self.kind.weight[2]
        if self.box_own_in is not None:
            box = box + self.box_own_in(inp["seq_box_own"][:, sl])
        race = self.race_in(inp["seq_race"][:, sl])[:, :, None] + self.kind.weight[3]
        x = torch.cat([kart, item, box, race], 2)
        return x + self.level_in(inp["history_level"][:, sl, None, None].to(x.dtype))

    def _enc_bias(self, inp, sl=slice(None)):
        """Within-step attention bias (B * T, heads, N, N): distance between tokens with a position, and last step's
        bumps between karts."""
        kp, ip, bp = inp["seq_kart_pos"][:, sl], inp["seq_item_pos"][:, sl], inp["seq_box_pos"][:, sl]
        B, T = kp.shape[:2]
        pos = torch.cat([kp, ip, bp, torch.zeros(B, T, 1, 3, device=kp.device, dtype=kp.dtype)], 2)
        on = lambda n: torch.ones(B, T, n, dtype=torch.bool, device=kp.device)
        has = torch.cat([on(KARTS), inp["seq_item_active"][:, sl], on(bp.shape[2]), ~on(1)], 2)
        rel = pos[:, :, :, None] - pos[:, :, None]
        b = self.enc_rel(torch.cat([rel, rel.norm(dim=-1, keepdim=True)], -1))
        b = b * (has[:, :, :, None] & has[:, :, None])[..., None]
        b = b.clone()
        b[:, :, :KARTS, :KARTS] = b[:, :, :KARTS, :KARTS] + self.enc_prev_bump(inp["seq_bumped_prev"][:, sl].long())
        N = pos.shape[2]
        return b.reshape(B * T, N, N, -1).permute(0, 3, 1, 2)

    def encode(self, inp):
        """Every step's encoder output (B, T, N, W)."""
        x = self._tokens(inp)
        bias = self._enc_bias(inp).to(x.dtype)
        pos = torch.arange(x.shape[1], device=x.device)
        for blk in self.encoder:
            x = blk(x, bias, pos)
        return self.enc_norm(x)

    def encode_step(self, inp, cache):
        """The encoder output (B, N, W) of the last step of `inp` after the steps in `cache`, which then holds it
        too. Playing step by step costs one step's tokens; encode() gives the same outputs."""
        x = self._tokens(inp, slice(-1, None))
        bias = self._enc_bias(inp, slice(-1, None)).to(x.dtype)
        pos = cache.position(x.device)
        kv = []
        for i, blk in enumerate(self.encoder):
            x, layer = blk.step(x, bias, pos, None if cache.layers is None else cache.layers[i])
            kv.append(layer)
        cache.add(kv)
        out = self.enc_norm(x)[:, 0]
        cache.last = out
        return out

    # ---------- generator ----------

    def bias(self, inp):
        """The generator's attention bias from the offset between every pair of karts, items and boxes (their
        positions in the last step); tokens without a position (empty item rows, the race) get none."""
        B, dev = inp["kart_pos"].shape[0], inp["kart_pos"].device
        pos = torch.cat([inp["kart_pos"], inp["item_pos"], inp["box_pos"], torch.zeros(B, 1, 3, device=dev)], 1)
        on = lambda n: torch.ones(B, n, dtype=torch.bool, device=dev)
        has = torch.cat([on(KARTS), inp["item_active"], on(self.boxes), ~on(1)], 1)
        rel = pos[:, :, None] - pos[:, None]
        b = self.rel(torch.cat([rel, rel.norm(dim=-1, keepdim=True)], -1)) * (has[:, :, None] & has[:, None])[..., None]
        return b.permute(0, 3, 1, 2).to(pos.dtype)

    def edge_bias(self, inp, bump, take):
        """The attention bias of each pair event's state (0, 1 or 2: masked) and of last step's bumps."""
        B = bump.shape[0]
        N = KARTS + ITEMS + self.boxes + 1
        bias = torch.zeros(B, N, N, self.heads, device=bump.device)
        bias[:, :KARTS, :KARTS] = self.bump_bias(bump) + self.prev_bump_bias(inp["bumped_prev"].long())
        kb = self.take_bias(take)
        b0 = KARTS + ITEMS
        bias[:, :KARTS, b0 : b0 + self.boxes] = kb
        bias[:, b0 : b0 + self.boxes, :KARTS] = kb.transpose(1, 2)
        return bias.permute(0, 3, 1, 2)

    def trunk(self, inp, x_kart, x_item, x_box, tau, extra_bias):
        """The generator's tokens for the steps being generated: every step (training, B * T) or the last one
        (playing, B). The encoder output is computed once per inputs and kept in them."""
        if "_enc" not in inp:
            cache = inp.get("_cache")
            inp["_enc"] = cache.last[:, None] if cache is not None and cache.last is not None else self.encode(inp)
        enc = inp["_enc"]
        B, T, N, W = enc.shape
        h = enc.reshape(B * T, N, W) if x_kart[0].shape[0] == B * T else enc[:, -1]
        noisy = torch.cat(
            [
                self.noisy_kart(x_kart),
                self.noisy_item(x_item),
                self.noisy_box(x_box),
                torch.zeros(h.shape[0], 1, W, device=h.device, dtype=h.dtype),
            ],
            1,
        )
        x = h + noisy.to(h.dtype)
        c = self.time(timestep_embedding(tau, 256))
        bias = (self.bias(inp) + extra_bias).to(x.dtype)
        for blk in self.blocks:
            x = blk(x, c, bias)
        s, b = self.final_mod(c)[:, None].chunk(2, -1)
        return self.final_norm(x) * (1 + s) + b

    def forward(self, inp, xk, xi, xb, tau, bump, take):
        """xk, xi, xb: (continuous, discrete) per token type; tau (B,): the flow time, 0 = noise, 1 = data; bump
        (B, 8, 8), take (B, 8, boxes): each pair's state, 0, 1 or 2 (masked)."""
        x = self.trunk(inp, xk, xi, xb, tau, self.edge_bias(inp, bump, take))
        hk, hb = x[:, :KARTS], x[:, KARTS + ITEMS : KARTS + ITEMS + self.boxes]
        k, it, bo = self.kart_out(hk), self.item_out(x[:, KARTS : KARTS + ITEMS]), self.box_out(hb)
        kp, bp = inp["kart_pos"].to(x.dtype), inp["box_pos"].to(x.dtype)
        rel = kp[:, :, None] - kp[:, None]
        hi, hj = hk[:, :, None].expand(-1, -1, KARTS, -1), hk[:, None].expand(-1, KARTS, -1, -1)
        bump_logit = self.bump_pair(torch.cat([hi + hj, hi * hj, rel.abs(), rel.norm(dim=-1, keepdim=True)], -1))
        relb = kp[:, :, None] - bp[:, None]
        nb = self.boxes
        pairs = [hk[:, :, None].expand(-1, -1, nb, -1), hb[:, None].expand(-1, KARTS, -1, -1)]
        take_logit = self.take_pair(torch.cat([*pairs, relb, relb.norm(dim=-1, keepdim=True)], -1))[..., 0]
        if self.spec.object_rows:  # course objects are never taken
            take_logit = take_logit.clone()
            take_logit[..., nb - self.spec.object_rows :] = -30.0
        return dict(
            v_kart=k[..., : self.c_kart],
            logits_kart=k[..., self.c_kart :],
            v_item=it[..., : 2 * C_ITEM],
            logits_item=it[..., 2 * C_ITEM :],
            v_box=bo[..., : self.c_box],
            logits_box=bo[..., self.c_box :],
            logits_bump=bump_logit[..., 0],
            logits_take=take_logit,
        )

    @staticmethod
    def kart_classes(tgt):
        """A kart's discrete variables: each category, the lap step, each timer's running flag."""
        return torch.cat([tgt["cat"], tgt["lap"][..., None], tgt["timer_on"].long()], -1)

    @staticmethod
    def box_classes(tgt):
        return torch.stack([tgt["box_present"], tgt["box_restart"]], -1)

    @staticmethod
    def box_flow_target(tgt):
        """The boxes' continuous values at the end of the flow, and which of them are used."""
        restart = tgt["box_restart"].bool()[..., None]
        zero = torch.zeros_like(tgt["box_delta"])
        x1 = torch.cat([torch.where(restart, zero, tgt["box_delta"]), torch.where(restart, tgt["box_abs"], zero)], -1)
        used = torch.cat([(~restart).expand_as(zero), restart.expand_as(zero)], -1).float()
        return x1, used

    @staticmethod
    def item_flow_target(tgt):
        """The items' continuous values at the end of the flow: a live item's change, a new item's place."""
        moved = torch.where(tgt["item_both"][..., None], tgt["item_delta"], torch.zeros_like(tgt["item_delta"]))
        placed = torch.where(tgt["item_spawn"][..., None], tgt["item_abs"], torch.zeros_like(tgt["item_abs"]))
        return torch.cat([moved, placed], -1)

    def _draw(self, logits, sizes):
        """A draw of each variable from its probabilities. In a CUDA graph (graph_safe) by the Gumbel-max trick: the
        same distribution, without torch.multinomial's check on the host."""
        out = []
        for a, n in _groups(sizes):
            pr = torch.softmax(logits[..., a : a + n].float(), -1)
            if self.graph_safe:
                u = torch.rand_like(pr).clamp_min(1e-20)
                out.append((pr.log() - torch.log((-torch.log(u)).clamp_min(1e-20))).argmax(-1))
            else:
                out.append(torch.multinomial(pr.reshape(-1, n), 1).reshape(pr.shape[:-1]))
        return torch.stack(out, -1)

    def _const(self, name, values, device):
        """A constant tensor, made once per device: a CUDA graph cannot copy one in from the host."""
        consts = self.__dict__.setdefault("_consts", {})
        if (name, device) not in consts:
            consts[name, device] = torch.tensor(values, device=device)
        return consts[name, device]

    @torch.no_grad()
    def sample(self, inp, steps=8):
        """One sampled next step: continuous changes by the flow; every discrete variable and pair starts masked and
        is revealed during the flow steps (each masked one with chance 1 / steps left), drawn from the probabilities
        then."""
        B, dev, nb = inp["kart_pos"].shape[0], inp["kart_pos"].device, self.boxes
        ck = torch.randn(B, KARTS, self.c_kart, device=dev)
        ci = torch.randn(B, ITEMS, 2 * C_ITEM, device=dev)
        cb = torch.randn(B, nb, self.c_box, device=dev)
        sizes = self._const("kart_vars", self.kart_vars, dev)
        box_sizes = self._const("box_vars", self.box_vars, dev)
        upper = torch.triu(torch.ones(KARTS, KARTS, dtype=torch.bool, device=dev), 1)
        # kart variables, item rows, boxes, bumps (upper triangle, mirrored), pickups (of present boxes)
        hidden = [
            sizes.expand(B, KARTS, -1),
            torch.full((B, ITEMS, 1), 2, device=dev, dtype=torch.long),
            box_sizes.expand(B, nb, -1),
            torch.full((B, KARTS, KARTS), 2, device=dev, dtype=torch.long),
            torch.full((B, KARTS, nb), 2, device=dev, dtype=torch.long),
        ]
        real = [
            torch.ones(B, KARTS, len(self.kart_vars), dtype=torch.bool, device=dev),
            torch.ones(B, ITEMS, 1, dtype=torch.bool, device=dev),
            torch.ones(B, nb, len(self.box_vars), dtype=torch.bool, device=dev),
            upper.expand(B, -1, -1),
            inp["box_now_present"][:, None].expand(-1, KARTS, -1),
        ]
        state = [torch.where(r, h, torch.zeros_like(h)) for r, h in zip(real, hidden, strict=True)]
        mirror = lambda bump: torch.where(upper, bump, bump.transpose(1, 2))
        state[3] = mirror(state[3])
        for i in range(steps):
            dk, di, db, bump, take = state
            tau = torch.full((B,), i / steps, device=dev)
            o = self(inp, (ck, dk), (ci, di), (cb, db), tau, bump, take)
            ck = ck + o["v_kart"].float() / steps
            ci = ci + o["v_item"].float() / steps
            cb = cb + o["v_box"].float() / steps
            p = 1.0 / (steps - i)  # every masked variable is revealed by the last step
            draws = [
                self._draw(o["logits_kart"], self.kart_vars),
                self._draw(o["logits_item"], [2]),
                self._draw(o["logits_box"], self.box_vars),
                torch.bernoulli(torch.sigmoid(o["logits_bump"].float())).long(),
                torch.bernoulli(torch.sigmoid(o["logits_take"].float())).long(),
            ]
            for g in range(5):
                masked = real[g] & (state[g] == hidden[g])
                go = masked & (torch.rand(masked.shape, device=dev) < p)
                state[g] = torch.where(go, draws[g], state[g])
            state[3] = mirror(state[3])
        dk, di, db, bump, take = state
        n_cat = len(self.spec.cat_sizes)
        return dict(
            cont=ck,
            cat=dk[..., :n_cat],
            lap=dk[..., n_cat],
            timer_on=dk[..., n_cat + 1 :].float(),
            bumped=bump.float(),
            item_active=di[..., 0],
            item_delta=ci[..., :C_ITEM],
            item_abs=ci[..., C_ITEM:],
            box_takes=take,
            box_delta=cb[..., : self.c_box_one],
            box_present=db[..., 0],
            box_restart=db[..., 1],
            box_abs=cb[..., self.c_box_one :],
        )

    @torch.no_grad()
    def resample_motion(self, inp, tgt, t0, n):
        """The continuous kart changes regenerated from part of the way along the true change (flow time t0), with
        every discrete variable and pair given its true value: the model's own kind of small motion errors, for
        self-resampled history (transition.histories)."""
        B, dev = tgt["cont"].shape[0], tgt["cont"].device
        x1k, x1i, (x1b, _) = tgt["cont"], self.item_flow_target(tgt), self.box_flow_target(tgt)
        ck, ci, cb = ((1 - t0) * torch.randn_like(x) + t0 * x for x in (x1k, x1i, x1b))
        dk, di, db = self.kart_classes(tgt), tgt["item_active"][..., None], self.box_classes(tgt)
        bump, take = tgt["bumped"].long(), tgt["box_take"].long()
        for j in range(n):
            tau = torch.full((B,), t0 + j * (1 - t0) / n, device=dev)
            o = self(inp, (ck, dk), (ci, di), (cb, db), tau, bump, take)
            ck = ck + o["v_kart"].float() * (1 - t0) / n
            ci = ci + o["v_item"].float() * (1 - t0) / n
            cb = cb + o["v_box"].float() * (1 - t0) / n
        return ck

    # ---------- play ----------

    @torch.no_grad()
    def prime(self, inp, cache):
        """Put every step of `inp` (Races.encode_history of a history) but the last into `cache`, one step at a
        time, before playing from it."""
        for t in range(inp["seq_kart"].shape[1] - 1):
            self.encode_step(_steps(inp, slice(t, t + 1)), cache)

    @torch.no_grad()
    def play(self, inp, cache, steps=8):
        """The step after the last one of `inp` when playing with `cache`, which holds the steps before it (prime()
        for the first): the last step is encoded into the cache and the next one generated."""
        last = _steps(inp, slice(-1, None))
        self.encode_step(last, cache)
        last["_cache"] = cache
        return self.sample(last, steps)


def losses(model, inp, tgt):
    """Flow matching on the continuous changes; cross-entropy on every masked discrete variable and pair, each
    revealed with probability tau."""
    B, dev = tgt["cont"].shape[0], tgt["cont"].device
    tau = torch.rand(B, device=dev)
    t = tau[:, None, None]
    x1k, x1i, (x1b, used_b) = tgt["cont"], model.item_flow_target(tgt), model.box_flow_target(tgt)
    ek, ei, eb = torch.randn_like(x1k), torch.randn_like(x1i), torch.randn_like(x1b)
    ck, ci, cb = (1 - t) * ek + t * x1k, (1 - t) * ei + t * x1i, (1 - t) * eb + t * x1b

    def mask(true, masked_value):
        hidden = torch.rand(true.shape, device=dev) >= tau.view(-1, *([1] * (true.dim() - 1)))
        masked_value = masked_value if torch.is_tensor(masked_value) else torch.full_like(true, masked_value)
        return torch.where(hidden, masked_value, true), hidden

    kc = model.kart_classes(tgt)
    dk, hk = mask(kc, torch.tensor(model.kart_vars, device=dev).expand_as(kc))
    di, hi = mask(tgt["item_active"][..., None], 2)
    box_true = model.box_classes(tgt)
    db, hb = mask(box_true, torch.tensor(model.box_vars, device=dev).expand_as(box_true))
    true_bump = tgt["bumped"].long()
    upper = torch.triu(torch.ones(KARTS, KARTS, dtype=torch.bool, device=dev), 1)
    bump, hbump = mask(true_bump, 2)
    bump = torch.where(upper, bump, bump.transpose(1, 2))
    hbump = torch.where(upper, hbump, hbump.transpose(1, 2))
    bump = bump.masked_fill(torch.eye(KARTS, dtype=torch.bool, device=dev), 0)
    was = tgt["box_was_present"]
    true_take = tgt["box_take"].long()
    take, htake = mask(true_take, 2)
    take = torch.where(was[:, None], take, torch.zeros_like(take))
    o = model(inp, (ck, dk), (ci, di), (cb, db), tau, bump, take)
    L = {"fm/kart_motion": ((o["v_kart"].float() - (x1k - ek)) ** 2).mean()}
    mi = torch.cat(
        [tgt["item_both"][..., None].expand(-1, -1, C_ITEM), tgt["item_spawn"][..., None].expand(-1, -1, C_ITEM)], -1
    ).float()
    err_i = (o["v_item"].float() - (x1i - ei)) ** 2
    L["fm/item"] = (err_i * mi).sum() / mi.sum().clamp_min(1)
    # The values with nothing to move still go to zero along the flow: the model sees them shrink in training, so
    # sampling has to shrink them too, or it reads leftover noise as an item. The same for a box's unused half.
    L["fm/item_empty"] = (err_i * (1 - mi)).sum() / (1 - mi).sum().clamp_min(1)
    err_b = (o["v_box"].float() - (x1b - eb)) ** 2
    L["fm/box_motion"] = (err_b * used_b).sum() / used_b.sum().clamp_min(1)
    L["fm/box_unused"] = (err_b * (1 - used_b)).sum() / (1 - used_b).sum().clamp_min(1)

    def ce_groups(logits, true, hidden, sizes):
        out = []
        for j, (a, n) in enumerate(_groups(sizes)):
            ce = F.cross_entropy(
                logits[..., a : a + n].float().reshape(-1, n), true[..., j].reshape(-1), reduction="none"
            )
            h = hidden[..., j].reshape(-1).float()
            out.append((ce * h).sum() / h.sum().clamp_min(1))
        return torch.stack(out).mean()

    def bce(logits, true, hidden):
        ce = F.binary_cross_entropy_with_logits(logits.float(), true.float(), reduction="none")
        return (ce * hidden).sum() / hidden.sum().clamp_min(1)

    L["ce/kart_events"] = ce_groups(o["logits_kart"], kc, hk, model.kart_vars)
    L["ce/item_active"] = ce_groups(o["logits_item"], tgt["item_active"][..., None], hi, [2])
    L["ce/box_present"] = ce_groups(o["logits_box"], box_true, hb, model.box_vars)
    L["ce/bump"] = bce(o["logits_bump"], true_bump, (hbump & upper).float())
    L["ce/take"] = bce(o["logits_take"], true_take, (htake & was[:, None]).float())
    L["total"] = sum(L.values())
    return L


def _steps(inp, sl):
    """The inputs with only the steps `sl` of their per-step entries."""
    return {k: (v[:, sl] if k.startswith("seq_") or k == "history_level" else v) for k, v in inp.items()}


class GraphedPlay:
    """play() as one CUDA graph: the encoder step into the cache and every flow step of sample().

    Once prime() has filled a Cache to the window, every step has the same shapes, so the whole step is captured once
    and replayed. Each call copies the step's inputs (Races.encode_history, as play() takes them) into the graph's own
    and returns the graph's outputs, valid until the next call. With compile, the generator is compiled.

        player = GraphedPlay(model, cache, steps)   # cache: primed; player keeps its own copy
        p = player(inp)                             # as model.play(inp, cache, steps)
        player.load(new_cache)                      # a new race, primed
    """

    def __init__(self, model, cache, steps, compile=False):
        self.model, self.steps, self.graph = model, steps, None
        self.cache = StaticCache(cache)
        model.graph_safe = True
        if compile:
            model.forward = torch.compile(model.forward, dynamic=False)

    def load(self, cache):
        self.cache.load(cache)

    def _run(self, inp):
        last = _steps(inp, slice(-1, None))
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            self.model.encode_step(last, self.cache)
            last["_enc"] = self.cache.last[:, None]
            return self.model.sample(last, self.steps)

    @torch.no_grad()
    def __call__(self, inp):
        if self.graph is None:
            self.inp = {k: v.clone() for k, v in inp.items()}
            saved = [(k.clone(), v.clone()) for k, v in self.cache.layers], self.cache.pos.clone()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):  # compiles and settles; each run also steps the cache, undone below
                    self._run(self.inp)
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self._run(self.inp)
            for (k, v), (k0, v0) in zip(self.cache.layers, saved[0], strict=True):
                k.copy_(k0)
                v.copy_(v0)
            self.cache.pos.copy_(saved[1])
        for k, v in inp.items():
            self.inp[k].copy_(v)
        self.graph.replay()
        return self.out
