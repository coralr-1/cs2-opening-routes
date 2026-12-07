"""Reproduce the two Mirage opening forecasts with the existing local weights."""
import argparse
import csv
import gzip
import json
import struct
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
SIM = Path.home() / "cs2sim"
CLEAN = SIM / "data" / "clean"
SAMPLE = ROOT / "match_sample.json"
SOURCE = "https://subtick.gg"
REPLAY_ID = 36252
MAP = "de_mirage"
TEAMS = ("falcons", "100-thieves")
SECONDS = 8
YEAR = 2026


def fetch(path):
    with urllib.request.urlopen(SOURCE + path, timeout=20) as response:
        return response.read()


def read_replay(raw, round_info, falcons_side):
    """Read the fixed-width player samples from this public ST2D v7 replay."""
    data = gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw
    magic, version, stride, count, frames, tick0, tickrate = struct.unpack_from(
        "<4sBBHIIH", data
    )
    if (magic, version, count) != (b"ST2D", 7, 10):
        raise ValueError(f"Unexpected replay header: {magic!r}, v{version}, {count}")
    offset = struct.calcsize("<4sBBHIIH")
    player_info = {int(p["steamid"]): p for p in round_info["meta"]["players"]}

    def read_label():
        nonlocal offset
        length = data[offset]
        offset += 1
        label = data[offset:offset + length].decode()
        offset += length
        return label

    players = []
    for index in range(count):
        steam_id, side_code = struct.unpack_from("<QB", data, offset)
        offset += 9
        name = read_label()
        side = "ct" if side_code == 2 else "t"
        if player_info[steam_id]["name"] != name or player_info[steam_id]["team"] != side:
            raise ValueError(f"Replay roster mismatch for {name}")
        players.append({
            "name": name, "steamid": str(steam_id), "side": side,
            "team": TEAMS[int(side != falcons_side)], "index": index,
        })

    weapon_count, = struct.unpack_from("<H", data, offset)
    offset += 2
    for _ in range(weapon_count):
        read_label()
    players.sort(key=lambda p: (TEAMS.index(p["team"]), p["steamid"]))
    values = np.empty((SECONDS + 1, count, 4), dtype=np.float32)
    for second in range(SECONDS + 1):
        tick = round_info["freezeEndTick"] + second * tickrate
        frame = round((tick - tick0) / stride)
        if not 0 <= frame < frames:
            raise ValueError(f"No replay sample for tick {tick}")
        for slot, player in enumerate(players):
            point = offset + 17 * (frame * count + player["index"])
            x, y = struct.unpack_from("<hh", data, point)
            yaw, = struct.unpack_from("<H", data, point + 13)
            alive = bool(data[point + 7] & 1)
            values[second, slot] = x, y, yaw * 360 / 65536, alive
    for player in players:
        del player["index"]
    return players, values


def refresh_sample():
    first = json.loads(fetch(f"/api/showcase/round?map={REPLAY_ID}&after=0"))
    previous = json.loads(fetch(f"/api/showcase/round?map={REPLAY_ID}&after=11"))["round"]
    second = json.loads(fetch(f"/api/showcase/round?map={REPLAY_ID}&after=12"))
    if (first["round"]["number"], previous["number"], second["round"]["number"]) != (1, 12, 13):
        raise ValueError("The replay returned unexpected round numbers")

    sample = []
    known_scores = ((0, 0), (previous["tScore"], previous["ctScore"]))
    for item, side, scores in zip((first, second), ("t", "ct"), known_scores):
        info = item["round"]
        demo_path = f"/api/demos/{item['demoId']}/rounds/{info['number']}"
        players, actual = read_replay(fetch(demo_path), info, side)
        sample.append({
            "opening": {
                "round": info["number"], "score": scores, "players": players,
                "start": actual[0, :, :3].tolist(),
            },
            "actual": actual.tolist(),
            "source": SOURCE + demo_path,
            "freeze_end_tick": info["freezeEndTick"],
            "tick_rate": item["tickRate"],
        })
    SAMPLE.write_text(json.dumps(sample, indent=2) + "\n")


def historical_bank():
    tracks = np.load(CLEAN / "tracks.npy", mmap_mode="r")
    maps = pd.read_parquet(CLEAN / "maps.parquet").query(
        "map_name == @MAP and year == @YEAR and legal == True"
    )
    if maps.event_name.str.contains("Major Singapore|Singapore 2026", case=False, na=False).any():
        raise ValueError("The target event must be excluded from the historical bank")
    rounds = pd.read_parquet(CLEAN / "rounds.parquet").query("pistol and ct_n == 5 and t_n == 5")
    index = pd.read_parquet(CLEAN / "tracks_index.parquet").query("n_steps > @SECONDS")
    bank = maps[["map_uid", "match_id", "team1_slug", "team2_slug", "event_name"]].merge(
        rounds[["map_uid", "real_round", "ct_team"]], on="map_uid"
    ).merge(index, on=["map_uid", "real_round"])
    slots = pd.read_parquet(CLEAN / "round_slots.parquet", columns=[
        "map_uid", "real_round", "slot", "steamid", "side", "equip",
    ])
    slots = slots.merge(bank[["map_uid", "real_round"]], on=["map_uid", "real_round"])
    groups = {key: value.sort_values("slot") for key, value in slots.groupby(["map_uid", "real_round"])}
    return bank, groups, tracks


def match_history(opening, bank, groups, tracks):
    start = np.asarray(opening["start"], dtype=np.float32)
    historical = np.empty_like(start[None].repeat(SECONDS + 1, axis=0))
    picked = []
    median_values = []
    for offset, team in zip((0, 5), TEAMS):
        team_players = slice(offset, offset + 5)
        team_start = start[team_players]
        players = opening["players"][team_players]
        side = players[0]["side"]
        player_ids = np.array([p["steamid"] for p in players])
        same_team = bank[(bank.team1_slug == team) | (bank.team2_slug == team)]
        candidates = same_team if len(same_team) >= 20 else bank
        best = None
        values = []
        for rc in candidates.itertuples(index=False):
            slots = groups.get((rc.map_uid, rc.real_round))
            if slots is None:
                continue
            slots = slots[slots.side.eq(side)]
            if len(slots) != 5:
                continue
            indices = slots.slot.to_numpy()
            path = np.asarray(tracks[rc.row, :SECONDS + 1, indices], dtype=np.float32)
            if path.shape != (5, SECONDS + 1, 4) or not path[:, :, 3].all():
                continue
            values.extend(slots.equip.to_list())
            ids = slots.steamid.astype(str).to_numpy()
            cost = np.linalg.norm(team_start[:, None, :2] - path[None, :, 0, :2], axis=-1)
            identity = (player_ids[:, None] != ids[None, :]) * 60
            rows, indices = linear_sum_assignment(cost + identity)
            score = float((cost + identity)[rows, indices].mean())
            if best is None or score < best[0]:
                best = score, path[indices].transpose(1, 0, 2), rc
        if best is None:
            raise ValueError(f"No matching {side} opening in the historical bank")
        _, path, rc = best
        shift = team_start[:, :2] - path[0, :, :2]
        taper = np.maximum(0, 1 - np.arange(SECONDS + 1) / 4)
        historical[:, team_players] = path[:, :, :3]
        historical[:, team_players, :2] += taper[:, None, None] * shift
        median_values.extend([float(np.median(values) / 1000)] * 5)
        picked.append({
            "target_team": team, "search_same_team": len(same_team) >= 20,
            "event": rc.event_name, "match": str(rc.match_id), "round": int(rc.real_round),
        })
    return historical, median_values, picked


def predict_motion(opening, equip, motion, model):
    players = opening["players"]
    side = [int(p["side"] == "ct") for p in players]
    score1, score2 = opening["score"]
    voc = model.V
    context = {
        "m": [motion.MAPS.index(MAP)],
        "rctx": motion.p4.ctx_features(
            np.asarray([score1]), np.asarray([score2]), [opening["round"]], [side[0]]
        ),
        "tm": [[voc.itm(team) for team in TEAMS]],
        "tmy": [[voc.itmy(team, YEAR) for team in TEAMS]],
        "p": [[voc.ip(p["steamid"]) for p in players]],
        "py": [[voc.ipy(p["steamid"], YEAR) for p in players]],
        "side": [side],
        "eq": np.asarray([equip], dtype=np.float32),
    }
    for key in ("type", "t1", "v", "a", "vpl", "site"):
        context[key] = np.zeros((1, motion.em.MAXEV), dtype=np.int64)
    for key in ("vxy", "axy"):
        context[key] = np.zeros((1, motion.em.MAXEV, 2), dtype=np.float32)
    condition = {key: torch.as_tensor(value) for key, value in context.items()}
    prediction = model.generate(
        condition, MAP, SECONDS + 1, [None] * 10, seed=7,
        init=np.asarray(opening["start"], dtype=np.float32), temperature=0.8,
    )
    return prediction[:, :, :3]


def score(prediction, actual):
    error = np.linalg.norm(prediction[1:, :, :2] - actual[1:, :, :2], axis=-1)
    alive = actual[1:, :, 3].astype(bool)
    return {
        "ade_units": round(float(error[alive].mean()), 1),
        "fde8_units": round(float(error[-1, alive[-1]].mean()), 1),
    }


def plot(round_number, players, paths, motion, model):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    fig, axes = plt.subplots(1, 3, figsize=(18, 7), layout="constrained", facecolor="#101722")
    xmin, _, ymin, _ = model.bounds[motion.MAPS.index(MAP)]
    grid = model.walk[MAP]
    xmax = xmin + grid.shape[0] * motion.WALK_CELL
    ymax = ymin + grid.shape[1] * motion.WALK_CELL
    for axis, (label, route) in zip(axes, paths.items()):
        axis.set_facecolor("#101722")
        axis.imshow(
            grid.T, extent=(xmin, xmax, ymin, ymax), origin="lower", interpolation="nearest",
            cmap=ListedColormap(["#101722", "#2c3948"]), alpha=0.9,
        )
        for slot, player in enumerate(players):
            x, y = route[:, slot, :2].T
            color = "#66cfff" if player["side"] == "ct" else "#ffbd69"
            axis.plot(x, y, color=color, linewidth=1.6, alpha=0.84, linestyle="--" if label != "Actual replay" else "-")
            axis.scatter(x[0], y[0], s=10, color=color)
            axis.scatter(x[-1], y[-1], s=21, color=color, edgecolor="#101722", linewidths=0.5)
            if player["name"] in ("NiKo", "m0NESY", "dev1ce"):
                label_offset = {"NiKo": (5, 6), "m0NESY": (5, -12), "dev1ce": (-4, 8)}
                axis.annotate(player["name"], (x[-1], y[-1]), label_offset[player["name"]],
                              textcoords="offset points", color=color, fontsize=9)
        axis.set_title(label, color="#e7edf5", fontsize=15, pad=12)
        axis.set_xlim(xmin, xmax)
        axis.set_ylim(ymin, ymax)
        axis.set_axis_off()
    fig.suptitle(f"PGL SINGAPORE MAJOR  /  FALCONS vs 100 THIEVES  /  MIRAGE R{round_number:02d}\n"
                 "Opening positions to +8 s  |  CT blue  /  T orange",
                 color="#f0f3f7", fontsize=18)
    fig.savefig(ROOT / f"Mirage_R{round_number:02d}.png", dpi=150)
    plt.close(fig)


def run():
    torch.backends.mps.is_available = lambda: False
    torch.set_num_threads(4)
    sys.path.insert(0, str(SIM / "pipeline"))
    import p10_motion as motion

    model = motion.Motion.load()
    model.model.eval()
    bank, groups, tracks = historical_bank()
    sample = json.loads(SAMPLE.read_text())
    records = []
    with (ROOT / "routes.csv").open("w", newline="", encoding="utf-8-sig") as file:
        csv_writer = csv.writer(file)
        csv_writer.writerow(["round", "method", "second", "player", "team", "side", "x", "y"])
        for case in sample:
            opening = case["opening"]
            round_number = opening["round"]
            history, equip, chosen = match_history(opening, bank, groups, tracks)
            prediction = predict_motion(opening, equip, motion, model)
            actual = np.asarray(case["actual"], dtype=np.float32)
            for route in (prediction, history):
                np.testing.assert_array_equal(route[0, :, :2], actual[0, :, :2])
                if not np.isfinite(route).all():
                    raise ValueError("Forecast contains non-finite coordinates")
            still = np.broadcast_to(np.asarray(opening["start"]), prediction.shape)
            paths = {"Existing motion model": prediction, "Historical opening": history, "Actual replay": actual}
            for method, route in paths.items():
                for second, frame in enumerate(route):
                    for player, position in zip(opening["players"], frame):
                        csv_writer.writerow([
                            round_number, method, second, player["name"], player["team"],
                            player["side"], round(float(position[0]), 3), round(float(position[1]), 3),
                        ])
            records.append({
                "round": round_number,
                "motion": score(prediction, actual),
                "historical_opening": score(history, actual),
                "stationary": score(still, actual),
                "history_sources": chosen,
            })
            plot(round_number, opening["players"], paths, motion, model)
    results = {"historical_rounds": len(bank), "opening_seconds": SECONDS, "rounds": records}
    (ROOT / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-demo", action="store_true", help="Download and sample the public match replay")
    if parser.parse_args().refresh_demo:
        refresh_sample()
    run()
