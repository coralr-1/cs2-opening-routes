"""Chronological, map-specific splits of the pinned CS2 historical dataset."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HORIZON = 10
RELEASE = "https://github.com/weyoung-open-lab/cs2-s-tier-demos/releases/tag/clean-v1"
SNAPSHOT = "2026-11-24T04:53:48Z"
DEFAULT_CUTOFFS = (63, 64)
CUTOFFS = {
    # All other maps validate on E63 and are tested on E64–E65.
    "de_overpass": (56, 57),  # CAC, then Cologne
    "de_train": (43, 45),    # Chengdu/Rivals, then Budapest
    "de_vertigo": (23, 24),  # BLAST World Final, then Shanghai
}


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_release(clean):
    manifest = Path(__file__).with_name("clean-v1.sha256")
    hashes = {}
    for line in manifest.read_text().splitlines():
        expected, name = line.split()
        actual = checksum(clean / name)
        if expected != actual:
            raise ValueError(f"{name} differs from the frozen clean-v1 dataset")
        hashes[name] = actual
    return hashes


def eligible_maps(clean):
    maps = pd.read_parquet(clean / "maps.parquet")
    return maps.query("legal and n_missing == 0 and not final_round_missing and not ambiguous").copy()


def partitions(maps, map_name):
    use = maps[maps.map_name.eq(map_name)].copy()
    chronological = use.event_id.str.removeprefix("E").astype(int)
    valid_at, test_at = CUTOFFS.get(map_name, DEFAULT_CUTOFFS)
    splits = {
        "train": use[chronological < valid_at],
        "validation": use[(chronological >= valid_at) & (chronological < test_at)],
        "test": use[chronological >= test_at],
    }
    all_matches = set()
    for name, part in splits.items():
        matches = set(part.match_id)
        if not matches or matches & all_matches:
            raise ValueError(f"{map_name} {name} has an empty or overlapping match partition")
        all_matches.update(matches)
    return splits


def load_rounds(clean, maps):
    rounds = pd.read_parquet(clean / "rounds.parquet")
    rounds = rounds.merge(maps[["map_uid", "match_id", "event_id", "event_name"]],
                          on="map_uid").sort_values(["map_uid", "real_round"])
    # Calculate the snapshot score from completed, actually recorded rounds.
    for team in (1, 2):
        wins = rounds.winner_team.eq(team).astype(int)
        rounds[f"score{team}_as_of"] = wins.groupby(rounds.map_uid).cumsum() - wins
        if not rounds[f"score{team}_as_of"].eq(rounds[f"score{team}_before"]).all():
            raise ValueError("A historical map contains inferred or missing scoreboard information")
    rounds = rounds.query("real_round <= 24 and ct_n == 5 and t_n == 5")
    index = pd.read_parquet(clean / "tracks_index.parquet").query("n_steps > @HORIZON")
    rounds = rounds.merge(index, on=["map_uid", "real_round"]).reset_index(drop=True)
    keys = rounds[["map_uid", "real_round"]].assign(batch=np.arange(len(rounds)))
    slots = pd.read_parquet(clean / "round_slots.parquet").merge(keys, on=["map_uid", "real_round"])
    valid_slots = slots.groupby("batch").slot.nunique().eq(10)
    tracks = np.load(clean / "tracks.npy", mmap_mode="r")
    paths = tracks[rounds.row, :HORIZON + 1].astype(np.float32).transpose(0, 2, 1, 3)
    keep = valid_slots.reindex(keys.batch, fill_value=False).to_numpy() & (paths[:, :, 0, 3] == 1).all(axis=1)
    rounds, paths = rounds[keep].reset_index(drop=True), paths[keep]
    keys = rounds[["map_uid", "real_round"]].assign(batch=np.arange(len(rounds)))
    slots = slots.drop(columns="batch").merge(keys, on=["map_uid", "real_round"]).sort_values(["batch", "slot"])
    stats = pd.read_parquet(clean / "player_rounds.parquet", columns=[
        "map_uid", "real_round", "steamid", "kills", "survived",
    ]).merge(keys, on=["map_uid", "real_round"], how="inner")
    stats = stats.drop(columns="batch").drop_duplicates(["map_uid", "real_round", "steamid"])
    slots = slots.merge(stats, on=["map_uid", "real_round", "steamid"], how="left", sort=False)
    if len(slots) != 10 * len(rounds):
        raise ValueError("Historical slots do not align with tracks")

    current = {
        "start": paths[:, :, 0, :3].copy(),
        "score": rounds[["score1_as_of", "score2_as_of"]].to_numpy(),
        "number": rounds.real_round.to_numpy(),
        "equip": slots.equip.to_numpy().reshape(-1, 10),
        "armor": slots.armor.to_numpy().reshape(-1, 10),
        "helmet": slots.helmet.to_numpy().reshape(-1, 10),
        "side": slots.side.eq("ct").to_numpy().reshape(-1, 10),
        "ids": slots.steamid.to_numpy(dtype=str).reshape(-1, 10),
    }
    previous_ref = keys.assign(real_round=lambda f: f.real_round + 1).rename(columns={"batch": "previous"})
    previous_ix = keys.merge(previous_ref, on=["map_uid", "real_round"], how="left").previous
    available = previous_ix.notna().to_numpy()
    source = previous_ix.fillna(0).to_numpy(np.int64)
    part = rounds.part.to_numpy()
    frozen_at = rounds.freeze_end.to_numpy()
    ended_at = rounds.end.to_numpy()
    completed_before = (part[source] < part) | ((part[source] == part) & (ended_at[source] <= frozen_at))
    available = available & completed_before
    source = np.where(available, source, 0)
    previous = {
        **{key: np.where(available[:, None], current[key][source], "" if key == "ids" else 0)
           for key in ("side", "ids", "equip")},
        "available": available,
        "paths": np.where(available[:, None, None, None], paths[source], 0),
        "winner": np.where(available, (rounds.winner_team.to_numpy() - 1)[source], -1),
        "planted": available & rounds.bomb_plant.notna().to_numpy()[source],
        "reason": np.where(available, rounds.reason.replace({"ct_killed": "elimination", "t_killed": "elimination"})
                           .to_numpy(dtype=str)[source], ""),
        "kills": np.where(available[:, None], slots["kills"].fillna(0).to_numpy().reshape(-1, 10)[source], 0),
        "survived": available[:, None] & slots["survived"].fillna(False).to_numpy(dtype=bool).reshape(-1, 10)[source],
    }
    return current, previous, paths, rounds


def test_bundle(clean, split, folder):
    current, previous, truth, rounds = load_rounds(clean, split)
    np.savez_compressed(folder / "test_openings.npz",
                        **{f"current_{key}": values for key, values in current.items()},
                        **{f"previous_{key}": values for key, values in previous.items()})
    np.savez_compressed(folder / "test_truth.npz", tracks=truth)
    rounds[["map_uid", "match_id", "event_id", "event_name", "real_round"]].to_csv(
        folder / "test_rounds.csv", index=False)


def open_inputs(path):
    with np.load(path, allow_pickle=False) as data:
        return tuple({key.removeprefix(f"{prefix}_"): data[key]
                      for key in data.files if key.startswith(f"{prefix}_")}
                     for prefix in ("current", "previous"))
