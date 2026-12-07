"""Export opening-only fixtures separately from the score-time replay files."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from context_routes import verify_predictions
from dataset import HORIZON, open_inputs


def write_script(path, expression, value):
    path.write_text(f"{expression} = " + json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                    + ";\n")


def map_features(positions, train_maps):
    train = positions[positions.map_uid.isin(train_maps)]
    labels = train.dropna(subset="place").groupby("place")[["X", "Y"]].median()
    labels = {key: pair.round().astype(int).tolist() for key, pair in zip(labels.index, labels.to_numpy()) if key}
    # The fallback is derived exclusively from the map's fitting partition.
    flat = train[["X", "Y"]].dropna().to_numpy()
    step = 64
    min_x, min_y = np.floor(flat.min(axis=0) / step).astype(int) * step
    points = np.unique(((flat - [min_x, min_y]) // step).astype(int), axis=0)
    bounds = np.quantile(flat, [.006, .994], axis=0).round().astype(int).tolist()
    return labels, {"origin": [int(min_x), int(min_y)], "cell": step, "points": points.tolist()}, bounds


def asset_bundle(folder, output, radar, positions, player_name, map_info):
    rounds = pd.read_csv(folder / "test_rounds.csv", dtype={"match_id": str, "map_uid": str})
    protocol = json.loads((folder / "protocol.json").read_text())
    current, previous = open_inputs(folder / "test_openings.npz")
    routes, weights, baseline, truth, report = verify_predictions(folder)
    display_map = rounds.sort_values(["event_id", "match_id"], ascending=[False, True]).iloc[0].map_uid
    selected = rounds[rounds.map_uid.eq(display_map)].sort_values("real_round")
    labels, fallback, bounds = map_features(positions, [
        f"{match}_{folder.name}" for match in protocol["splits"]["train"]["match_ids"]
    ])

    opening_payload = []
    actual_payload = {}
    row_index = {int(row.real_round): row.Index for row in selected.itertuples()}
    for row in selected.itertuples():
        i = row.Index
        number = int(row.real_round)
        snapshot = current["start"][i]
        players = []
        for slot, steam_id in enumerate(current["ids"][i]):
            players.append({
                "name": player_name.get(steam_id, f"选手 {slot + 1}"),
                "team": int(slot >= 5), "side": "ct" if current["side"][i, slot] else "t",
                "equip": int(current["equip"][i, slot]), "armor": int(current["armor"][i, slot]),
                "helmet": bool(current["helmet"][i, slot]),
            })
        last = None
        if previous["available"][i] and number - 1 in row_index:
            earlier = row_index[number - 1]
            # Slots may be reported in a different order between rounds.
            prev_slot = {player_id: slot for slot, player_id in enumerate(previous["ids"][i])}
            ordering = [prev_slot.get(steam_id) for steam_id in current["ids"][i]]
            last_players = []
            last_routes = []
            for slot, old in enumerate(ordering):
                if old is None:
                    last_routes.append([])
                    last_players.append({"side": players[slot]["side"], "kills": 0, "survived": False})
                    continue
                path = previous["paths"][i, old, :, :][:, [0, 1, 3]]
                last_routes.append(np.round(path, 1).tolist())
                last_players.append({
                    "side": "ct" if previous["side"][i, old] else "t",
                    "kills": int(previous["kills"][i, old]), "survived": bool(previous["survived"][i, old]),
                })
            last = {"number": number - 1, "score": current["score"][earlier].tolist(),
                    "winner": int(previous["winner"][i]), "reason": str(previous["reason"][i]),
                    "players": last_players, "route": last_routes}
        opening_payload.append({
            "number": number, "score": current["score"][i].tolist(), "start": np.round(snapshot, 2).tolist(),
            "previous": last, "players": players,
            "openingOnly": np.round(baseline[i], 1).tolist(),
            "candidates": [
                [{"path": np.round(path, 1).tolist(), "weight": round(float(weight) * 100, 1)}
                 for path, weight in zip(player_routes, player_weights)]
                for player_routes, player_weights in zip(routes[i], weights[i])
            ],
        })
        actual_payload[number] = np.round(truth[i, :, :, :][:, :, [0, 1, 3]], 1).tolist()

    teams = map_info.loc[display_map, ["team1_slug", "team2_slug"]].fillna("").tolist()
    summary = {
        "radar": radar, "name": radar["name"], "chinese": radar["chinese"],
        "event": selected.iloc[0].event_name, "hltv": str(selected.iloc[0].match_id),
        "rounds": len(selected), "metrics": report,
        "split": {name: {"map_count": detail["map_count"], "events": detail["events"]}
                  for name, detail in protocol["splits"].items()},
    }
    write_script(output / f"{folder.name}-opening.js", f'window.OPENING_MAPS["{folder.name}"]',
                 {"teams": teams, "rounds": opening_payload, "labels": labels,
                  "fallback": fallback, "bounds": bounds})
    write_script(output / f"{folder.name}-replay.js", f'window.OPENING_REPLAYS["{folder.name}"]', actual_payload)
    return summary, {"protocol": protocol, "metrics": report,
                     "demo_map_uid": display_map, "predictions_sha256": (folder / "forecast.sha256").read_text().strip()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", type=Path, default=Path.home() / "cs2sim")
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--site", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--radars", type=Path, default=Path(__file__).with_name("radars.json"))
    args = parser.parse_args()
    radar = json.loads(args.radars.read_text())
    clean = args.sim / "data/clean"
    players = pd.read_parquet(clean / "players.parquet", columns=["steamid", "name"])
    player_name = dict(zip(players.steamid, players.name))
    map_info = pd.read_parquet(clean / "maps.parquet", columns=["map_uid", "team1_slug", "team2_slug"]).set_index("map_uid")
    output = args.site / "maps"
    output.mkdir(parents=True, exist_ok=True)
    summaries, audits = {}, {}
    for name in sorted(radar):
        positions = pd.read_parquet(clean / "positions.parquet", columns=["map_uid", "X", "Y", "place"],
                                    filters=[("map_name", "=", name)])
        summaries[name], audits[name] = asset_bundle(args.artifacts / name, output, radar[name], positions, player_name, map_info)
    write_script(args.site / "data.js", "window.ROUTES_CATALOG", {"seconds": HORIZON, "maps": summaries})
    (args.site / "evaluation.json").write_text(json.dumps(audits, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
