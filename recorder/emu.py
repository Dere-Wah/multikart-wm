"""DeSmuME running Mario Kart DS, with any kart's view and any kart's keys.

One emulator per process: py-desmume wraps a single global DeSmuME instance. Savestate
loads leak an SDL reference count; set SDL_ASSERT=always_ignore for runs of more than 255
loads in one process.
"""

import os

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from desmume.controls import Keys, keymask
from desmume.emulator import DeSmuME
from desmume.emulator_mkds import MMUPrefix
from desmume.mkds import mkds

from recorder.addresses import (
    AI_DRIVEN,
    CAMERA_APPLIED,
    CAMERA_APPLY,
    CAMERA_ELEVATION,
    CAMERA_POSITION,
    CAMERA_SHAKING,
    CAMERA_TARGET,
    CAMERA_TARGET_OFFSET_Y,
    CHASE_CAMERA_DRIVER_ID,
    CONTROL_UPDATE,
    DRIVER,
    GAME_BITS,
    HUD_DRIVER_ID_RETURN,
    HUD_LAYER,
    INPUT_HELD_KEYS,
    INPUT_PRESSED_KEYS,
    INPUT_UNIT,
    MAIN,
    MAIN_SIZE,
    NAME_TAGS_PTR,
    PLAYER_FINISHED_RETURN,
    RACE_OVER_CHECK,
    RACE_TICK,
    SET_MASTER_BRIGHTNESS,
    TOP_MASTER_BRIGHTNESS,
)


class Emu:
    def __init__(self, rom="roms/mkds.nds"):
        self.emu = DeSmuME()
        self.emu.open(str(rom))
        self.emu.volume_set(0)
        self.ram = np.frombuffer(memoryview(MMUPrefix.in_dll(self.emu.lib, "MMU").MAIN_MEM), np.uint8)[:MAIN_SIZE]
        self.masks = {k: keymask(getattr(Keys, "KEY_" + k)) for k in GAME_BITS}
        self.followed = None
        self.driven = {}
        self.last_keys = {}  # driver id -> keys of its last control update, for the pressed keys
        self.free_camera = None  # (eye, target) in world units, or None for the game's camera
        # Ticks: driver 0's control updates append the race tick (ticks, last_tick). With
        # tick_keys ({tick: 8 key bits}), a kart's keys come from its tick, not from drive().
        self.tick_keys = None
        self.ticks, self.last_tick = [], None
        # The top screen keeps full brightness (display only): no fade to black while the
        # player's kart is brought back after a fall, which would black out every view.
        self.no_fade = True
        self._chase_camera = None
        # Every kart races to its own finish: the player's finish neither ends the race for the
        # others nor starts its finish sequence (which takes over every view's camera).
        self.every_kart_finishes = True
        reg = self.emu.memory.register_arm9

        def camera(addr, size):
            if self.followed is not None:
                reg.r0 = self.followed
            return True

        def hud(addr, size):
            if self.followed is not None:
                reg.r0 = self.followed
            return True

        def control(addr, size):
            driver = reg.r5
            did = self.u16(driver + mkds.struct_driver_t.id.offset)
            k = self.driven.get(did)
            if self.tick_keys is not None or did == 0:
                tick = self.tick()
                if did == 0:
                    self.ticks.append(tick)
                    self.last_tick = tick
                if self.tick_keys is not None and tick in self.tick_keys:
                    k = int(self.tick_keys[tick][did])
            if k is not None:
                flags = driver + mkds.struct_driver_t.field7C.offset
                self.ram[flags - MAIN : flags - MAIN + 4].view(np.uint32)[0] &= np.uint32(0xFFFFFFFF ^ AI_DRIVEN)
                unit = self.u32(driver + mkds.struct_driver_t.inputId.offset)
                self.w16(INPUT_HELD_KEYS + unit * INPUT_UNIT, k)
                # Our own last keys, not the unit's: the game edits the held keys within the
                # frame (it drops the item key once the item is used).
                did = self.u16(driver + mkds.struct_driver_t.id.offset)
                self.w16(INPUT_PRESSED_KEYS + unit * INPUT_UNIT, int(k) & ~self.last_keys.get(did, 0) & 0xFFFF)
                self.last_keys[did] = int(k)
            return True

        def race_over(addr, size):
            if self.every_kart_finishes:
                reg.r0 = 0
            return True

        def camera_apply(addr, size):
            cam = reg.r0
            if self.free_camera is None or cam != self.u32(mkds.CAMERA_PTR_ADDR):
                return True
            o = cam - MAIN
            self._chase_camera = (o, self.ram[o : o + CAMERA_SHAKING + 1].copy())
            eye, target = (np.asarray(v, np.float64) for v in self.free_camera)
            eye = eye - [0.0, self._fx(o + CAMERA_ELEVATION), 0.0]
            target = target - [0.0, self._fx(o + CAMERA_TARGET_OFFSET_Y), 0.0]
            self.ram[o + CAMERA_POSITION : o + CAMERA_POSITION + 12].view(np.int32)[:] = np.round(eye * 4096)
            self.ram[o + CAMERA_TARGET : o + CAMERA_TARGET + 12].view(np.int32)[:] = np.round(target * 4096)
            self.ram[o + CAMERA_SHAKING] = 0
            return True

        def camera_applied(addr, size):
            # Put the chase camera's own position, target and shake back, so its next update
            # starts from where it was; the look-at fields and matrix keep the free camera.
            if self._chase_camera is not None:
                o, saved = self._chase_camera
                for off, n in ((CAMERA_POSITION, 12), (CAMERA_TARGET, 12), (CAMERA_SHAKING, 1)):
                    self.ram[o + off : o + off + n] = saved[off : off + n]
                self._chase_camera = None
            return True

        def brightness(addr, size):
            if self.no_fade and reg.r0 == TOP_MASTER_BRIGHTNESS:
                reg.r1 = 0
            return True

        self._hooks = (
            camera,
            hud,
            control,
            race_over,
            camera_apply,
            camera_applied,
            brightness,
        )  # outlive the emulator
        self.emu.memory.register_exec(SET_MASTER_BRIGHTNESS, brightness)
        self.emu.memory.register_exec(CAMERA_APPLY, camera_apply)
        self.emu.memory.register_exec(CAMERA_APPLIED, camera_applied)
        self.emu.memory.register_exec(PLAYER_FINISHED_RETURN, race_over)
        self.emu.memory.register_exec(CHASE_CAMERA_DRIVER_ID, camera)
        self.emu.memory.register_exec(HUD_DRIVER_ID_RETURN, hud)
        self.emu.memory.register_exec(CONTROL_UPDATE, control)
        self.emu.memory.register_exec(RACE_OVER_CHECK, race_over)

    def load(self, path):
        self.emu.savestate.load_file(str(path))

    def save(self, path):
        self.emu.savestate.save_file(str(path))

    def follow(self, driver_id):
        """Show the race as `driver_id` sees it (None: the player's kart, as the game does): the
        chase camera follows that kart, the HUD shows its placing, item, lap and finished layout,
        and its own name tag is hidden. The rest of the game still treats the player's kart as
        the player (the "GOAL!" banner shows in the player's view alone)."""
        self.followed = driver_id

    def drive(self, keys_by_driver):
        """Drive karts with our keys, {driver id: game key bits}, from the next control update on.
        It replaces the AI (or the player's keypad) for those karts; the AI's flag is cleared on
        every update, so a savestate load does not bring it back."""
        self.driven = dict(keys_by_driver)

    def step(self, keys=()):
        """Run one 60 Hz frame holding `keys` (GAME_BITS names) on the keypad."""
        if self.followed is not None:
            tags = self.u32(NAME_TAGS_PTR)
            if MAIN <= tags < MAIN + MAIN_SIZE:
                slot = tags + 4 * self.followed - MAIN
                self.ram[slot : slot + 4].view(np.uint32)[0] = 0
        self.emu.input.keypad_update(0)
        for k in keys:
            self.emu.input.keypad_add_key(self.masks[k])
        self.emu.cycle(with_joystick=False)

    def drivers_base(self):
        """Address of driver 0."""
        player = self.u32(mkds.RACER_PTR_ADDR)
        return player - self.u16(player + mkds.struct_driver_t.id.offset) * DRIVER

    def held_keys(self):
        """Held keys (game key bits) of the 8 karts, from their input units."""
        base = self.drivers_base()
        units = [self.u32(base + d * DRIVER + mkds.struct_driver_t.inputId.offset) for d in range(8)]
        return [self.u16(INPUT_HELD_KEYS + u * INPUT_UNIT) for u in units]

    def u16(self, addr):
        return int(self.ram[addr - MAIN : addr - MAIN + 2].view(np.uint16)[0])

    def u32(self, addr):
        return int(self.ram[addr - MAIN : addr - MAIN + 4].view(np.uint32)[0])

    def w16(self, addr, value):
        self.ram[addr - MAIN : addr - MAIN + 2].view(np.uint16)[0] = value

    def tick(self):
        """The race's tick counter: one per logic update (none in a lag frame)."""
        return self.u32(self.u32(mkds.RACE_STATUS_PTR_ADDR) + RACE_TICK)

    def _fx(self, offset):
        """The fx32 at main RAM offset `offset`, as a float."""
        return int(self.ram[offset : offset + 4].view(np.int32)[0]) / 4096

    def show_hud(self, shown):
        """Draw the HUD (the top screen's sprite layer: placing, lap, item box) or not. Display
        only: the game runs the same either way."""
        self.emu.gpu_set_layer_main_enable_state(HUD_LAYER, shown)

    def struct(self, t, addr):
        return t.from_buffer_copy(self.ram, addr - MAIN)

    def top(self):
        """Top screen (the 3D view with the HUD) as a 256x192 PIL image."""
        return self.emu.screenshot().crop((0, 0, 256, 192))

    def close(self):
        self.emu.destroy()


def bits(keys):
    """Game key bits for a tuple of GAME_BITS names."""
    return sum(GAME_BITS[k] for k in keys)


def fx(v):
    """VecFx32 -> (3,) float array in game units."""
    return np.array([v.x.val, v.y.val, v.z.val], np.float64) / 4096


def driver_positions(blocks):
    """Positions (..., 8, 3) from raw driver arrays (..., 8 * DRIVER) bytes."""
    off = mkds.struct_driver_t.position.offset
    raw = blocks.reshape(*blocks.shape[:-1], 8, DRIVER)[..., off : off + 12].copy().view(np.int32)
    return raw.astype(np.float64) / 4096
