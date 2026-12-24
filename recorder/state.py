"""The race state, read from RAM: one record per kart, race-level fields, and live items.

    reader = StateReader(emu)        # once the race is loaded
    s = reader.read()                # s["kart"] (8, len(KART_FIELDS)), s["race"], s["leaderboard"], s["items"]

Units: positions in game units (y up), velocities in game units per frame, timers in frames.
"""

import itertools

import numpy as np
from desmume.mkds import mkds

from recorder.addresses import (
    DRIVER,
    FLAG_RESCUE,
    ITEM_BOX_FLAGS,
    ITEM_BOX_OBJECT_IDS,
    ITEM_BOX_TAKEN,
    ITEM_BOX_TIMER,
    ITEM_BOX_TIMER_FULL,
    ITEM_DRAGGED,
    ITEM_DRAGGED_COUNT,
    ITEM_HELD,
    ITEM_HELD_COUNT,
    ITEM_ROULETTE,
    ITEM_SET_ACTIVE,
    ITEM_SET_INSTANCES,
    ITEM_SET_SIZE,
    ITEM_SET_TOTAL,
    ITEM_STATUS_PTR,
    ITEM_STATUS_SIZE,
    ITEM_TYPES,
    MAIN,
    MAIN_SIZE,
    MOBJ_BASE_SIZE,
    MOBJ_OBJI_ENTRY,
    MOBJ_RECORD_MAX,
    MOBJ_STATE_PTR,
    OBJI_OBJECT_ID,
)
from recorder.fields import (  # noqa: F401
    ITEM_BOX_FIELDS,
    ITEM_FIELDS,
    KART_EXTRA_FIELDS,
    KART_FIELDS,
    KART_FLAG_FIELDS,
    RACE_FIELDS,
)


def _vec(v):
    return (v.x.val / 4096, v.y.val / 4096, v.z.val / 4096)


class StateReader:
    def __init__(self, emu):
        self.e = emu
        self.read_bus = emu.emu.memory.unsigned.read_long
        self.base = emu.drivers_base()
        self.item_sets = self._find_item_sets()
        self.item_slots, self.item_types = self._item_slots()
        self.item_boxes, self.item_box_positions = self._find_item_boxes()
        self.objects, self.object_ids, self.object_sizes = self._find_objects()
        cfg = emu.struct(mkds.struct_race_config_t, emu.u32(mkds.RACE_CONFIG_PTR_ADDR))
        self.characters = [mkds.CharacterId__enumvalues.get(d.character, d.character) for d in cfg.drivers]
        self.karts = [int(d.kart) for d in cfg.drivers]

    def _find_item_sets(self):
        """Address of the it_itemset_t table: ids 0..13 at ITEM_SET_SIZE apart, each with a
        list pointer in main RAM (or none, for item boxes)."""
        w = self.e.ram.view(np.uint32).astype(np.int64)
        step = ITEM_SET_SIZE // 4
        cand = np.flatnonzero(w[: len(w) - step * ITEM_TYPES] == 0)
        for j in range(1, ITEM_TYPES):
            cand = cand[w[cand + step * j] == j]
        for i in cand:
            lists = w[i + 1 + step * np.arange(ITEM_TYPES)]
            if np.all((lists == 0) | ((lists >= MAIN) & (lists < MAIN + MAIN_SIZE))):
                return MAIN + 4 * int(i)
        raise RuntimeError("item set table not found; is a race loaded?")

    def _item_slots(self):
        """Every item instance's address, in a fixed order (by type, then address), and its type."""
        slots, types = [], []
        for j in range(ITEM_TYPES):
            s = self.item_sets + j * ITEM_SET_SIZE
            lst, total = self.e.u32(s + ITEM_SET_INSTANCES), self.e.u32(s + ITEM_SET_TOTAL)
            if lst:
                addrs = sorted(self.e.u32(lst + 4 * a) for a in range(total))
                slots += addrs
                types += [j] * len(addrs)
        return {a: i for i, a in enumerate(slots)}, np.array(types, np.int8)

    def _find_item_boxes(self):
        """Addresses of the item box records (map objects whose course entry is an item box), in
        course order, and their positions at the start."""
        ram = self.e.ram
        w16 = ram[: len(ram) // 4 * 4].view(np.uint16)
        cand = np.flatnonzero(np.isin(w16[::2], ITEM_BOX_OBJECT_IDS)) * 4
        boxes = []
        for c in cand:
            if c + MOBJ_OBJI_ENTRY + 4 > len(ram):
                continue
            entry = int(ram[c + MOBJ_OBJI_ENTRY : c + MOBJ_OBJI_ENTRY + 4].view(np.uint32)[0])
            if not MAIN <= entry < MAIN + MAIN_SIZE - OBJI_OBJECT_ID - 2:
                continue
            if self.e.u16(entry + OBJI_OBJECT_ID) == int(ram[c : c + 2].view(np.uint16)[0]):
                boxes.append((entry, MAIN + int(c)))
        boxes.sort()
        addrs = [a for _, a in boxes]
        pos = np.array([self.e.ram[a - MAIN + 4 : a - MAIN + 16].view(np.int32) / 4096 for a in addrs], np.float32)
        return addrs, pos.reshape(-1, 3)

    def _find_objects(self):
        """The course's map object instances but the item boxes: addresses, object ids and record
        sizes in bytes (see recorder.addresses.MOBJ_STATE_PTR), in the game's list order."""
        e = self.e
        st = e.u32(MOBJ_STATE_PTR)
        if not MAIN <= st < MAIN + MAIN_SIZE:
            return [], np.zeros(0, np.uint16), np.zeros(0, np.uint16)
        lst, n = e.u32(st), e.u16(st + 4)
        inst = [a for a in (e.u32(lst + 4 * i) for i in range(n)) if MAIN <= a < MAIN + MAIN_SIZE]
        boxes = set(self.item_boxes)
        ordered = sorted(set(inst)) + [MAIN + MAIN_SIZE]
        size = {a: min(b - a, MOBJ_RECORD_MAX) for a, b in itertools.pairwise(ordered)}
        rows = [a for a in inst if a not in boxes]
        sizes = [max(MOBJ_BASE_SIZE, size[a]) // 4 * 4 for a in rows]
        return rows, np.array([e.u16(a) for a in rows], np.uint16), np.array(sizes, np.uint16)

    def _objects(self):
        """(len(objects), MOBJ_RECORD_MAX // 4) uint32: each map object's record, zero past its size."""
        out = np.zeros((len(self.objects), MOBJ_RECORD_MAX // 4), np.uint32)
        for i, (a, n) in enumerate(zip(self.objects, self.object_sizes.tolist())):
            out[i, : n // 4] = self.e.ram[a - MAIN : a - MAIN + n].view(np.uint32)
        return out

    @staticmethod
    def _kart_extra(drivers):
        return np.array([_vec(d.upDir) for d in drivers], np.float32)

    @staticmethod
    def _kart_flags(drivers):
        return np.array([(d.flags, d.flags2, d.field44) for d in drivers], np.uint32)

    def read(self):
        e = self.e
        rs = e.struct(mkds.struct_race_status_t, e.u32(mkds.RACE_STATUS_PTR_ADDR))
        phase = e.struct(mkds.struct_race_state_t, e.u32(mkds.RACE_STATE_PTR_ADDR)).state
        items_base = self.read_bus(ITEM_STATUS_PTR)
        kart = np.zeros((8, len(KART_FIELDS)), np.float32)
        drivers = [e.struct(mkds.struct_driver_t, self.base + k * DRIVER) for k in range(8)]
        for k in range(8):
            d = drivers[k]
            st = rs.driverStatus[k]
            t = d.timers
            it = items_base + k * ITEM_STATUS_SIZE
            q = d.rotation
            kart[k] = (
                *_vec(d.position),
                *_vec(d.velocity),
                q.x.val / 4096,
                q.y.val / 4096,
                q.z.val / 4096,
                q.w.val / 4096,
                d.speed.val / 4096,
                *_vec(d.scale),
                st.curLap,
                st.lapProgress.val / 4096,
                st.raceProgress.val / 4096,
                d.place,
                st.state,
                st.totalMilliseconds,
                d.boostTimer,
                t.shroomBoostTimer,
                t.starTimer,
                t.thunderShrinkTimer,
                t.gessoInkTimer,
                t.teresaTimer,
                t.killerFrameCounter,
                int(np.sign(d.leftRightDir.val)),
                d.driftLeftRightCount,
                self.read_bus(it + ITEM_HELD),
                self.read_bus(it + ITEM_HELD_COUNT),
                self.read_bus(it + ITEM_ROULETTE),
                self.read_bus(it + ITEM_DRAGGED),
                self.read_bus(it + ITEM_DRAGGED_COUNT),
                d.preRespawnCounter > 0,
                bool(d.flags & FLAG_RESCUE),
                d.colReaction,
                d.driverHitMask,
                d.floorColType,
            )
        race = np.array((rs.time.frameCounter, phase, rs.finishedDriverCount), np.float32)
        return dict(
            kart=kart,
            race=race,
            leaderboard=np.array(rs.placeDriverIds[:], np.int8),
            items=self._items(),
            item_boxes=self._item_boxes(),
            kart_extra=self._kart_extra(drivers),
            kart_flags=self._kart_flags(drivers),
            objects=self._objects(),
        )

    def _item_boxes(self):
        """(len(item_box_positions), len(ITEM_BOX_FIELDS))."""
        out = np.zeros((len(self.item_boxes), len(ITEM_BOX_FIELDS)), np.float32)
        for i, a in enumerate(self.item_boxes):
            out[i, 0] = not self.e.u16(a + ITEM_BOX_FLAGS) & ITEM_BOX_TAKEN
            out[i, 1] = min(self.e.u32(a + ITEM_BOX_TIMER), ITEM_BOX_TIMER_FULL)
            out[i, 2:] = self.e.ram[a - MAIN + 4 : a - MAIN + 16].view(np.int32) / 4096
        return out

    def _items(self):
        """(len(item_types), len(ITEM_FIELDS)), one row per item instance; active ones come first
        in each pool's list."""
        e = self.e
        out = np.zeros((len(self.item_types), len(ITEM_FIELDS)), np.float32)
        for j in range(ITEM_TYPES):
            s = self.item_sets + j * ITEM_SET_SIZE
            lst, active = e.u32(s + ITEM_SET_INSTANCES), e.u32(s + ITEM_SET_ACTIVE)
            if not MAIN <= lst < MAIN + MAIN_SIZE:  # no pool (item boxes), or race memory freed after the results
                continue
            for a in range(active):
                p = e.u32(lst + 4 * a)
                slot = self.item_slots.get(p)
                if slot is None:
                    break
                inst = e.struct(mkds.struct_it_item_inst_t, p)
                out[slot] = (1, *_vec(inst.position), *_vec(inst.velocity))
        return out
