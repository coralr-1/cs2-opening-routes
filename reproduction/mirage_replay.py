"""Read the public Subtick replay into opening features and separate target tracks."""

import gzip
import json
import struct
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SOURCE = "https://subtick.gg"
MAP_ID = 36252
SIDES = ("t", "ct")
TEAMS = ("falcons", "100-thieves")
HORIZON = 10
REPLAY_HZ = 8
NORMAL_ENDS = {
    "t_killed": "elimination", "ct_killed": "elimination",
    "Terrorists win": "elimination", "Counter-Terrorists win": "elimination",
    "ct_win": "elimination", "t_win": "elimination",
    "bomb_exploded": "bomb_exploded", "bomb_defused": "bomb_defused",
    "time_ran_out": "time_ran_out",
}

WEAPON_PRICE = {
    "glock": 200, "hkp2000": 200, "usp_silencer": 200, "usp_silencer_off": 200,
    "elite": 300, "p250": 300, "tec9": 500, "fiveseven": 500, "cz75a": 500,
    "deagle": 700, "revolver": 600, "mac10": 1050, "mp9": 1250,
    "mp7": 1500, "mp5sd": 1500, "ump45": 1200, "p90": 2350, "bizon": 1400,
    "nova": 1050, "xm1014": 2000, "sawedoff": 1100, "mag7": 1300,
    "m249": 5200, "negev": 1700, "galilar": 1800, "famas": 1950, "ak47": 2700,
    "m4a1": 2900, "m4a1_silencer": 2900, "m4a1_silencer_off": 2900,
    "aug": 3300, "sg556": 3000, "ssg08": 1700, "awp": 4750, "g3sg1": 5000,
    "scar20": 5000, "flashbang": 200, "hegrenade": 300, "smokegrenade": 300,
    "molotov": 400, "incgrenade": 500, "decoy": 50, "taser": 200, "defuser": 400,
}
REPLAY_NAMES = {
    "glock18": "glock", "usps": "usp_silencer", "highexplosivegrenade": "hegrenade",
    "incendiarygrenade": "incgrenade", "defuse": "defuser", "m4a1s": "m4a1_silencer",
    "deserteagle": "deagle", "m4a4": "m4a1", "dualberettas": "elite",
}


def cached_get(url, target):
    if not target.exists():
        with urllib.request.urlopen(url, timeout=20) as response:
            payload = response.read()
        target.write_bytes(payload)
    return target.read_bytes()


def normalize_reason(value):
    aliases = {
        "target_bombed": "bomb_exploded", "bomb_defused": "bomb_defused",
        "target_saved": "time_ran_out", "round_time": "time_ran_out",
    }
    return NORMAL_ENDS.get(value, aliases.get(value, "elimination"))


def equipment_value(items, armor, helmet):
    names = [item.removeprefix("weapon_") for item in items]
    base = sum(WEAPON_PRICE.get(REPLAY_NAMES.get(name, name), 0) for name in names)
    return base + (1000 if helmet else 650 if armor else 0)


def read_equipment(data, start, weapons, tick, tick_begin, tick_end, count):
    """Locate the inventory block after grenades and validate it against shot/money records."""
    header = struct.Struct("<IIB")
    grenade_count, = struct.unpack_from("<H", data, start)
    if grenade_count > 100:
        raise ValueError(f"Unexpected grenade count {grenade_count}")
    start += 2

    def inventory(offset):
        try:
            planted = data[offset]
            if planted not in (0, 1):
                return None
            offset += 1 + planted * 13
            event_count, = struct.unpack_from("<H", data, offset)
            offset += 2
            if not count <= event_count <= 1600:
                return None
            result = {}
            last_tick = tick_begin - 64
            for _ in range(event_count):
                event_tick, player, item_count = struct.unpack_from("<IBB", data, offset)
                offset += 6
                if not last_tick <= event_tick <= tick_end + 192 or player >= count or item_count > 32:
                    return None
                last_tick = event_tick
                ids = data[offset:offset + item_count]
                offset += item_count
                if len(ids) != item_count or any(item > len(weapons) for item in ids):
                    return None
                if event_tick <= tick:
                    result[player] = [weapons[item - 1] for item in ids if item > 0]
            if len(result) != count:
                return None
            shots, = struct.unpack_from("<H", data, offset)
            if shots > 2500:
                return None
            for i in range(shots):
                shot_tick, _, _, _, slot = struct.unpack_from("<IhhBB", data, offset + 2 + i * 10)
                if slot >= count or not tick_begin - 64 <= shot_tick <= tick_end + 192:
                    return None
            offset += 2 + shots * 10
            money_count, = struct.unpack_from("<H", data, offset)
            if not count <= money_count <= 4096:
                return None
            for i in range(money_count):
                money_tick, slot, balance = struct.unpack_from("<IBH", data, offset + 2 + i * 7)
                if slot >= count or balance > 16000 or not tick_begin - 64 <= money_tick <= tick_end + 192:
                    return None
            return result
        except (IndexError, struct.error):
            return None

    offsets = {start}
    for _ in range(grenade_count):
        following = set()
        for offset in offsets:
            if offset + 11 > len(data):
                continue
            kind, player = struct.unpack_from("<BB", data, offset)
            thrown, ended, low_count = header.unpack_from(data, offset + 2)
            if not (1 <= kind <= 6 and (0 <= player < count or player == 255)
                    and tick_begin - 64 <= thrown <= ended <= tick_end + 3072):
                continue
            following.update(offset + 11 + (low_count + 256 * high) * 8 for high in range(9))
        offsets = following
    for offset in sorted(offsets):
        if result := inventory(offset):
            return result
    raise ValueError("No valid freeze-end inventory block")


def decode_round(raw, info, number, falcons_side):
    data = gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw
    magic, version, stride, count, frames, tick0, hz = struct.unpack_from("<4sBBHIIH", data)
    if (magic, version, count) != (b"ST2D", 7, 10):
        raise ValueError(f"Round {number} unexpected replay header")
    offset = 18
    freeze = info["freezeEndTick"]

    def label():
        nonlocal offset
        size = data[offset]
        offset += size + 1
        return data[offset - size:offset].decode()

    ids = {int(p["steamid"]): p for p in info["meta"]["players"]}
    players = []
    for slot in range(count):
        steam_id, side_code = struct.unpack_from("<QB", data, offset)
        offset += 9
        name = label()
        side = "ct" if side_code == 2 else "t"
        if ids[steam_id]["name"] != name or ids[steam_id]["team"] != side:
            raise ValueError(f"Round {number} roster mismatch for {name}")
        players.append({
            "name": name, "steamid": str(steam_id), "side": side,
            "team": TEAMS[int(side != falcons_side)], "slot": slot,
        })
    weapon_count, = struct.unpack_from("<H", data, offset)
    offset += 2
    weapons = [label() for _ in range(weapon_count)]
    samples_end = offset + count * frames * 17
    equipment_start = samples_end
    for size in (8, 12, 12, 8):
        record_count, = struct.unpack_from("<H", data, equipment_start)
        equipment_start += 2 + record_count * size
    inventory = read_equipment(data, equipment_start, weapons, freeze, tick0, info["endTick"], count)

    # Real paths are subsequently passed only to scoring and to the public replay.
    players.sort(key=lambda p: (TEAMS.index(p["team"]), p["steamid"]))
    samples = np.zeros((HORIZON * REPLAY_HZ + 1, count, 4), dtype=np.float32)
    survived = []
    for slot, player in enumerate(players):
        original = player.pop("slot")
        last_xy = (0, 0)
        for i in range(len(samples)):
            tick = freeze + i * hz / REPLAY_HZ
            frame = round((tick - tick0) / stride)
            if not 0 <= frame < frames:
                raise ValueError(f"Round {number} missing replay frame at {tick}")
            pos = offset + (frame * count + original) * 17
            x, y = struct.unpack_from("<hh", data, pos)
            yaw, = struct.unpack_from("<H", data, pos + 13)
            alive = bool(data[pos + 7] & 1)
            if i == 0:
                armor = data[pos + 12]
                helmet = bool(data[pos + 7] & 2)
                items = inventory[original]
                player["equip"] = equipment_value(items, armor, helmet)
                player["armor"] = int(armor)
                player["helmet"] = helmet
                player["items"] = items
            if alive:
                last_xy = (x, y)
            samples[i, slot] = *last_xy, yaw * 360 / 65536, alive
        end_frame = min(frames - 1, int((info["endTick"] - tick0) / stride))
        survived.append(bool(data[offset + (end_frame * count + original) * 17 + 7] & 1))
    if not samples[0, :, 3].all() or not all(p["items"] for p in players):
        raise ValueError(f"Round {number} freeze-end data is incomplete")
    kills = {p["steamid"]: 0 for p in players}
    for kill in info["meta"].get("kills", []):
        killer, victim = kill.get("attackerSteamid"), kill.get("victimSteamid")
        if killer in kills and killer != victim:
            kills[killer] += 1
    plants = [m["tick"] for m in info["meta"].get("markers", []) if m["type"] == "plant"]
    return {
        "number": number, "players": players, "start": samples[0, :, :3], "target": samples,
        "winner_side": info["winner"], "reason": normalize_reason(info["endReason"]),
        "planted": bool(plants), "kills": kills, "survived": survived,
        "source": f"{SOURCE}/p/{MAP_ID}#round-{number}",
    }


def load_major(cache: Path):
    cache.mkdir(parents=True, exist_ok=True)

    def fetch_round(number):
        src = f"{SOURCE}/api/showcase/round?map={MAP_ID}&after={number - 1}"
        meta = json.loads(cached_get(src, cache / f"r{number:02d}.json"))
        info = meta["round"]
        if info["number"] != number or meta["map"] != "de_mirage":
            raise ValueError(f"Public replay answered with another round for {number}")
        src = f"{SOURCE}/api/demos/{meta['demoId']}/rounds/{number}"
        raw = cached_get(src, cache / f"r{number:02d}.bin")
        return decode_round(raw, info, number, "t" if number <= 12 else "ct")

    with ThreadPoolExecutor(max_workers=6) as pool:
        rounds = list(pool.map(fetch_round, range(1, 25)))
    score = [0, 0]
    for item in rounds:
        item["score"] = tuple(score)
        victory = next(p["team"] for p in item["players"] if p["side"] == item["winner_side"])
        score[TEAMS.index(victory)] += 1
    if tuple(score) != (11, 13):
        raise ValueError(f"Reconstructed Mirage score does not match the record: {score}")
    return rounds
