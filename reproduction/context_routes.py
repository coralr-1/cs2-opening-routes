"""Fit opening routes from pre-round context and evaluate on an unseen Major map."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import MiniBatchKMeans
from torch import nn

from mirage_replay import HORIZON, REPLAY_HZ, TEAMS, load_major

MAP = "de_mirage"
CLUSTERS = 32
SEED = 23
REASONS = ("elimination", "bomb_exploded", "bomb_defused", "time_ran_out")
TEAM = np.repeat(np.arange(2), 5)
OTHER = 1 - TEAM
STEPS = np.array([4, 8, HORIZON])
HORIZON_WEIGHTS = np.linspace(0.55, 1, HORIZON, dtype=np.float32)


def grouped(values):
    return values.reshape(len(values), 2, 5, *values.shape[2:])


def encode(current, previous):
    """Previous can have full results; current contains only a freeze-end snapshot."""
    start = current["start"]
    count = len(start)
    xy = start[:, :, :2] / 1800
    yaw = np.deg2rad(start[:, :, 2])
    own = current["score"][:, TEAM]
    other = current["score"][:, OTHER]
    number = current["number"]
    side = current["side"]
    equipo = current["equip"] / 4500
    strength = grouped(equipo).mean(axis=2)
    pistol = np.isin(number, [1, 13])
    in_half = ((number - 1) % 12) / 12
    by_team = grouped(xy)
    order = np.argsort(by_team[..., 0], axis=2)
    formation = np.take_along_axis(by_team, order[..., None], axis=2).reshape(count, 2, 10)
    repeated = lambda values: np.broadcast_to(values[:, None], (count, 10))
    base = np.concatenate([
        xy, np.stack((np.sin(yaw), np.cos(yaw), side, equipo, current["armor"] / 100,
                      current["helmet"], own / 13, other / 13, (own - other) / 13,
                      repeated(pistol), repeated(in_half), strength[:, TEAM], strength[:, OTHER]), axis=-1),
        formation[:, TEAM], formation[:, OTHER],
    ], axis=-1)

    available = previous["available"]
    identity = current["ids"][:, :, None] == previous["ids"][:, None, :]
    identity &= current["ids"][:, :, None] != ""
    match = identity.any(axis=-1) & available[:, None]
    prior_slot = identity.argmax(axis=-1)
    batch = np.arange(count)[:, None]
    old = previous["paths"]
    own_track = old[batch, prior_slot]
    early_xy = own_track[:, :, np.r_[0, STEPS], :2].reshape(count, 10, -1) / 1800
    old_gear = previous["equip"][batch, prior_slot] / 4500
    prior_kills = previous["kills"][batch, prior_slot] / 4
    survived = previous["survived"][batch, prior_slot]
    side_changed = (side != previous["side"][batch, prior_slot]) & match
    personal = np.concatenate([
        early_xy, np.stack((old_gear, prior_kills, survived, side_changed, match), axis=-1),
    ], axis=-1) * match[..., None]

    full_early = grouped(old[:, :, STEPS, :2] / 1800)
    centers = full_early.mean(axis=2).reshape(count, 2, 6)
    spread = full_early.std(axis=2).reshape(count, 2, 6)
    winner = previous["winner"][:, None] == TEAM[None, :]
    reason = previous["reason"][:, None] == np.array(REASONS)[None, :]
    last = np.concatenate([
        np.stack((winner, repeated(previous["planted"]), repeated(available)), axis=-1),
        np.broadcast_to(reason[:, None], (count, 10, len(REASONS))),
        centers[:, TEAM], spread[:, TEAM], centers[:, OTHER], spread[:, OTHER],
        personal,
    ], axis=-1) * available[:, None, None]
    return base.astype(np.float32), last.astype(np.float32)


def historical_data(clean):
    maps = pd.read_parquet(clean / "maps.parquet").query(
        "map_name == @MAP and year >= 2024 and legal == True"
    )
    if maps.event_name.str.contains("Major Singapore|Singapore 2026", case=False, na=False).any():
        raise ValueError("The benchmark event must be excluded before fitting")
    uid = maps.map_uid
    rounds = pd.read_parquet(clean / "rounds.parquet").query(
        "map_uid in @uid and real_round <= 24 and ct_n == 5 and t_n == 5"
    )
    ix = pd.read_parquet(clean / "tracks_index.parquet").query("n_steps > @HORIZON")
    rounds = maps[["map_uid", "match_id", "event_id", "team1_slug", "team2_slug"]].merge(
        rounds, on="map_uid"
    ).merge(ix, on=["map_uid", "real_round"]).sort_values(["map_uid", "real_round"]).reset_index(drop=True)
    keys = rounds[["map_uid", "real_round"]].assign(batch=np.arange(len(rounds)))
    slots = pd.read_parquet(clean / "round_slots.parquet").merge(keys, on=["map_uid", "real_round"])
    valid_slots = slots.groupby("batch").slot.nunique().eq(10)
    tracks = np.load(clean / "tracks.npy", mmap_mode="r")
    paths = tracks[rounds.row, :HORIZON + 1].astype(np.float32).transpose(0, 2, 1, 3)
    keep = valid_slots.reindex(keys.batch, fill_value=False).to_numpy() & (paths[:, :, 0, 3] == 1).all(axis=1)
    rounds = rounds[keep].reset_index(drop=True)
    paths = paths[keep]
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
        "score": rounds[["score1_before", "score2_before"]].to_numpy(),
        "number": rounds.real_round.to_numpy(),
        "equip": slots.equip.to_numpy().reshape(-1, 10),
        "armor": slots.armor.to_numpy().reshape(-1, 10),
        "helmet": slots.helmet.to_numpy().reshape(-1, 10),
        "side": slots.side.eq("ct").to_numpy().reshape(-1, 10),
        "ids": slots.steamid.astype(str).to_numpy().reshape(-1, 10),
        "teams": rounds[["team1_slug", "team2_slug"]].fillna("").to_numpy()[:, TEAM],
    }
    previous_ref = rounds[["map_uid", "real_round"]].assign(
        real_round=lambda frame: frame.real_round + 1, previous=np.arange(len(rounds)),
    )
    previous_ix = keys.merge(previous_ref, on=["map_uid", "real_round"], how="left").previous
    available = previous_ix.notna().to_numpy()
    source = previous_ix.fillna(0).to_numpy(np.int64)
    previous = {
        **{k: current[k][source] for k in ("side", "ids", "equip")},
        "available": available,
        "paths": paths[source],
        "winner": (rounds.winner_team.to_numpy() - 1)[source],
        "planted": rounds.bomb_plant.notna().to_numpy()[source],
        "reason": rounds.reason.replace({"ct_killed": "elimination", "t_killed": "elimination"}).to_numpy()[source],
        "kills": slots["kills"].fillna(0).to_numpy().reshape(-1, 10)[source],
        "survived": slots["survived"].fillna(False).to_numpy().reshape(-1, 10)[source],
    }
    event_hash = {event: int(hashlib.sha256(str(event).encode()).hexdigest()[:8], 16)
                  for event in rounds.event_id.unique()}
    valid = (rounds.event_id.map(event_hash).to_numpy() % 7) == 1
    return current, previous, paths, valid


def replay_snapshot(round_info):
    players = round_info["players"]
    return {
        "start": round_info["start"][None],
        "score": np.array([round_info["score"]]),
        "number": np.array([round_info["number"]]),
        "equip": np.array([[p["equip"] for p in players]]),
        "armor": np.array([[p["armor"] for p in players]]),
        "helmet": np.array([[p["helmet"] for p in players]]),
        "side": np.array([[p["side"] == "ct" for p in players]]),
        "ids": np.array([[p["steamid"] for p in players]]),
        "teams": np.array([[p["team"] for p in players]]),
    }


def replay_previous(round_info, previous_info):
    known = previous_info is not None
    if not known:
        return {
            "side": np.zeros((1, 10), bool), "ids": np.full((1, 10), ""),
            "equip": np.zeros((1, 10)), "available": np.array([False]),
            "paths": np.zeros((1, 10, HORIZON + 1, 4)), "winner": np.array([-1]),
            "planted": np.array([False]), "reason": np.array([""]),
            "kills": np.zeros((1, 10)), "survived": np.zeros((1, 10), bool),
        }
    if round_info["number"] != previous_info["number"] + 1:
        raise ValueError("Only the immediately previous round is supported")
    snapshot = replay_snapshot(previous_info)
    return {
        **{key: snapshot[key] for key in ("side", "ids", "equip")},
        "available": np.array([True]),
        "paths": previous_info["target"][::REPLAY_HZ].transpose(1, 0, 2)[None],
        "winner": np.array([next(TEAMS.index(p["team"]) for p in previous_info["players"]
                                 if p["side"] == previous_info["winner_side"])]),
        "planted": np.array([previous_info["planted"]]),
        "reason": np.array([previous_info["reason"]]),
        "kills": np.array([[previous_info["kills"][p["steamid"]] for p in previous_info["players"]]]),
        "survived": np.array([previous_info["survived"]]),
    }


class Classifier(nn.Module):
    def __init__(self, feature_count, player_count, team_count):
        super().__init__()
        self.players = nn.Embedding(player_count + 1, 12, padding_idx=0)
        self.teams = nn.Embedding(team_count + 1, 6, padding_idx=0)
        self.classifier = nn.Sequential(
            nn.Linear(feature_count + 18, 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(0.12),
            nn.Linear(192, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.12),
            nn.Linear(128, 2 * CLUSTERS),
        )

    def forward(self, features, player, team, side):
        context = torch.cat((features, self.players(player), self.teams(team)), dim=1)
        return self.classifier(context).reshape(-1, 2, CLUSTERS)[torch.arange(len(side)), side]


class RouteBank:
    def __init__(self, paths, side):
        self.classes = {}
        self.labels = np.zeros(len(paths), dtype=np.int64)
        self.templates = {}
        for own_side in range(2):
            select = side == own_side
            options = paths[select]
            relative = (options[:, 1:, :2] - options[:, :1, :2]) * HORIZON_WEIGHTS[None, :, None]
            vector = relative.reshape(len(options), -1) / 100
            clustering = MiniBatchKMeans(CLUSTERS, random_state=SEED, n_init=3, batch_size=4096)
            classes = clustering.fit_predict(vector)
            self.classes[own_side] = clustering
            self.labels[select] = classes
            for index in range(CLUSTERS):
                self.templates[own_side, index] = options[classes == index]

    @classmethod
    def load(cls, archive):
        bank = cls.__new__(cls)
        with np.load(archive) as saved:
            bank.templates = {
                (side, label): saved[f"{side}_{label}"]
                for side in range(2) for label in range(CLUSTERS)
            }
        return bank

    def assign(self, paths, side):
        label = np.zeros(len(paths), dtype=np.int64)
        for own_side, cluster in self.classes.items():
            select = side == own_side
            relative = (paths[select, 1:, :2] - paths[select, :1, :2]) * HORIZON_WEIGHTS[None, :, None]
            label[select] = cluster.predict(relative.reshape(len(relative), -1) / 100)
        return label

    def choose(self, probability, side, starts):
        result = []
        taper = np.maximum(0, 1 - np.arange(HORIZON + 1) / 2.5)
        for slot, start in enumerate(starts):
            ranked = []
            for label, weight in enumerate(probability[slot]):
                options = self.templates[int(side[slot]), label]
                offset = start[None, :2] - options[:, 0, :2]
                distance = np.hypot(offset[:, 0], offset[:, 1])
                angle = np.abs((options[:, 0, 2] - start[2] + 180) % 360 - 180)
                i = np.argmin(distance + 0.06 * angle)
                path = options[i, :, :2] + taper[:, None] * offset[i]
                support = np.exp(-0.5 * (distance[i] / 90) ** 2)
                ranked.append((float(weight * support), path))
            ranked.sort(key=lambda pick: pick[0], reverse=True)
            total = sum(weight for weight, _ in ranked)
            result.append([(weight / total, path) for weight, path in ranked[:3]])
        return result


def vocabulary(values, keep):
    identities, counts = np.unique(values[keep], return_counts=True)
    return {key: i for i, key in enumerate(identities[(counts >= 25) & (identities != "")], 1)}


def tensor_ids(values, vocab):
    return torch.tensor([vocab.get(value, 0) for value in values.ravel()], dtype=torch.long)


def fit(features, player_ids, team_ids, side, target, training, validation, vocab_sizes):
    torch.manual_seed(SEED)
    parts = (torch.from_numpy(features), player_ids, team_ids, side)
    labels = torch.from_numpy(target)
    model = Classifier(features.shape[1], *vocab_sizes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
    best = None
    best_loss = np.inf
    for epoch in range(22):
        model.train()
        order = training[torch.randperm(len(training))]
        for batch in order.split(1024):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(*(part[batch] for part in parts)), labels[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = nn.functional.cross_entropy(model(*(part[validation] for part in parts)), labels[validation]).item()
        if loss < best_loss:
            best_loss = loss
            best = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if epoch in (0, 7, 14, 21):
            print(f"  epoch {epoch + 1:02d}: validation loss {loss:.3f}", flush=True)
    model.load_state_dict(best)
    return model.eval(), round(best_loss, 4)


def score_routes(prediction, actual):
    difference = np.linalg.norm(prediction[:, 1:] - actual[:, 1:, :2], axis=-1)
    valid = actual[:, 1:, 3] == 1
    return {
        "ade": round(float(difference[valid].mean()), 1),
        "fde": round(float(difference[:, -1][valid[:, -1]].mean()), 1),
        "count": int(valid.sum()),
    }


def public_map(sim):
    phys = sim / "data/models/physics"
    grid = np.load(phys / "grids.npz")
    meta = json.loads((phys / "meta.json").read_text())
    cell = meta["cell"]
    x, y = meta["origin"][MAP][:2]
    walk = grid[f"{MAP}_walk"]
    z = grid[f"{MAP}_height"]
    stride = 2
    terrain = []
    for row in range(0, walk.shape[1], stride):
        values = []
        for col in range(0, walk.shape[0], stride):
            tile = walk[col:col + stride, row:row + stride]
            height = z[col:col + stride, row:row + stride][tile]
            finite = height[np.isfinite(height)]
            values.append(int(np.median(finite) // 24) if len(finite) else -7 if tile.any() else None)
        start = 0
        for col in range(1, len(values) + 1):
            if col == len(values) or values[col] != values[start]:
                if values[start] is not None:
                    terrain.append([row // stride, start, col - start, values[start]])
                start = col
    coords = pd.read_parquet(sim / "data/clean/place_centers.parquet").query("map_name == @MAP")
    places = {
        row.place: [round(row.X), round(row.Y)]
        for row in coords.itertuples() if row.place in (
            "BombsiteA", "BombsiteB", "CTSpawn", "TSpawn", "Middle", "TopofMid", "Apartments",
            "TRamp", "SnipersNest", "Catwalk", "Connector", "Underpass", "PalaceInterior",
        )
    }
    return {
        "origin": [x, y], "cell": cell * stride, "terrain": terrain,
        "size": [(walk.shape[0] + 1) // stride, (walk.shape[1] + 1) // stride],
        "places": places,
    }


def train(args):
    torch.set_num_threads(5)
    current, previous, paths, heldout = historical_data(args.sim / "data/clean")
    base, context = encode(current, previous)
    training_rounds = ~heldout
    player_vocab = vocabulary(current["ids"], training_rounds)
    team_vocab = vocabulary(current["teams"], training_rounds)
    player_ids = tensor_ids(current["ids"], player_vocab)
    team_ids = tensor_ids(current["teams"], team_vocab)
    side = current["side"].reshape(-1).astype(np.int64)
    width = base.shape[-1] + context.shape[-1]
    combine = lambda b, c: np.concatenate([b, c], axis=-1).reshape(-1, width)
    flat_paths = paths.reshape(-1, HORIZON + 1, 4)
    alive = (flat_paths[:, :, 3] == 1).all(axis=1)
    training = np.flatnonzero(alive & np.repeat(training_rounds, 10))
    validation = np.flatnonzero(alive & np.repeat(heldout, 10))
    print(f"Historical rounds {len(paths)}. Fitting {len(training)} routes; validating {len(validation)}.", flush=True)
    templates = RouteBank(flat_paths[training], side[training])
    labels = np.zeros(len(side), dtype=np.int64)
    labels[training] = templates.labels
    labels[validation] = templates.assign(flat_paths[validation], side[validation])
    sizes = (len(player_vocab), len(team_vocab))
    models = {}
    loss = {}
    for name, inputs in (("current", combine(base, np.zeros_like(context))), ("full", combine(base, context))):
        print(f"Training {name}", flush=True)
        models[name], loss[name] = fit(
            inputs, player_ids, team_ids, torch.from_numpy(side),
            labels, torch.from_numpy(training), torch.from_numpy(validation), sizes,
        )

    training_info = {
        "training_routes": len(training), "validation_routes": len(validation),
        "historical_rounds": len(paths), "heldout_rounds": int(heldout.sum()),
        "validation_log_loss": loss,
    }
    args.artifacts.mkdir(parents=True, exist_ok=True)
    torch.save({"models": {name: model.state_dict() for name, model in models.items()},
                "players": player_vocab, "teams": team_vocab, "input_width": width,
                "horizon": HORIZON, "seed": SEED, "training": training_info},
               args.artifacts / "mirage_context_weights.pt")
    np.savez_compressed(args.artifacts / "mirage_route_bank.npz",
                        **{f"{side}_{label}": paths for (side, label), paths in templates.templates.items()})
    return models, templates, player_vocab, team_vocab, training_info


def load_models(artifacts):
    saved = torch.load(artifacts / "mirage_context_weights.pt", map_location="cpu", weights_only=True)
    player_vocab, team_vocab = saved["players"], saved["teams"]
    models = {}
    for name, state in saved["models"].items():
        model = Classifier(saved["input_width"], len(player_vocab), len(team_vocab))
        model.load_state_dict(state)
        models[name] = model.eval()
    if "training" in saved:
        training_info = saved["training"]
    else:
        report = json.loads((artifacts / "v2_metrics.json").read_text())
        training_info = {key: report[key] for key in (
            "training_routes", "validation_routes", "historical_rounds", "heldout_rounds", "validation_log_loss",
        )}
    return models, RouteBank.load(artifacts / "mirage_route_bank.npz"), player_vocab, team_vocab, training_info


def predict(snapshot, previous, model, templates, player_vocab, team_vocab, use_previous):
    """Run inference from two pre-round inputs, without requiring the current round target."""
    current, context = encode(snapshot, previous)
    if not use_previous:
        context = np.zeros_like(context)
    features = np.concatenate((current, context), axis=-1)[0]
    player = tensor_ids(snapshot["ids"], player_vocab)
    team = tensor_ids(snapshot["teams"], team_vocab)
    side = snapshot["side"].ravel().astype(np.int64)
    with torch.no_grad():
        logits = model(torch.from_numpy(features), player, team, torch.from_numpy(side))
    return templates.choose(logits.softmax(dim=1).numpy(), side, snapshot["start"][0])


def train_and_evaluate(args):
    torch.set_num_threads(5)
    if args.reuse_model:
        models, templates, player_vocab, team_vocab, training_info = load_models(args.artifacts)
    else:
        models, templates, player_vocab, team_vocab, training_info = train(args)
    replay = load_major(args.cache)
    exported = []
    real = []
    predicted = {name: [] for name in models}
    for i, item in enumerate(replay):
        last_item = replay[i - 1] if i > 0 else None
        snapshot = replay_snapshot(item)
        prior = replay_previous(item, last_item)
        x0 = snapshot["start"][0]
        candidates = {}
        for name in ("full", "current"):
            ranked = predict(snapshot, prior, models[name], templates, player_vocab, team_vocab, name == "full")
            for slot, options in enumerate(ranked):
                for _, route in options:
                    np.testing.assert_array_equal(route[0], x0[slot, :2])
            candidates[name] = ranked
            predicted[name].append(np.stack([options[0][1] for options in ranked]))
        actual = item["target"][::REPLAY_HZ].transpose(1, 0, 2)
        real.append(actual)
        round_result = {name: score_routes(predicted[name][-1], actual) for name in models}
        previous_info = None
        if last_item is not None:
            previous_info = {
                "number": last_item["number"], "score": last_item["score"],
                "winner": next(p["team"] for p in last_item["players"] if p["side"] == last_item["winner_side"]),
                "reason": last_item["reason"], "planted": last_item["planted"],
                "switch": item["players"][0]["side"] != last_item["players"][0]["side"],
                "players": [
                    {"kills": last_item["kills"][p["steamid"]], "survived": bool(last_item["survived"][slot]),
                     "side": p["side"], "equip": p["equip"]}
                    for slot, p in enumerate(last_item["players"])
                ],
                "route": last_item["target"][::2, :, :2].transpose(1, 0, 2).astype(int).tolist(),
            }
        exported.append({
            "number": int(item["number"]), "score": item["score"], "previous": previous_info,
            "players": [{key: value for key, value in p.items() if key != "steamid"} for p in item["players"]],
            "source": item["source"],
            "start": np.round(x0, 2).tolist(),
            "actual": item["target"][::2, :, :].transpose(1, 0, 2)[:, :, [0, 1, 3]].astype(int).tolist(),
            "candidates": [
                [{"weight": round(weight * 100, 1), "path": np.round(path, 1).tolist()} for weight, path in routes]
                for routes in candidates["full"]
            ],
            "openingOnly": np.round(predicted["current"][-1], 1).tolist(),
            "metrics": round_result,
        })
    # Round 1 has no preceding round and is omitted from the context ablation.
    actual_all = np.concatenate(real[1:])
    report = {
        "benchmark_rounds": len(real) - 1, **training_info,
        "metrics": {name: score_routes(np.concatenate(predicted[name][1:]), actual_all) for name in models},
        "rounds": [{"round": row["number"], **row["metrics"]} for row in exported],
    }
    print(json.dumps(report, indent=2), flush=True)
    args.artifacts.mkdir(parents=True, exist_ok=True)
    (args.artifacts / "v2_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    payload = {"seconds": HORIZON, "sampleHz": REPLAY_HZ // 2, "rounds": exported,
               "metrics": report["metrics"], "benchmarkRounds": report["benchmark_rounds"],
               "map": public_map(args.sim)}
    args.site.write_text("window.OPENING_ROUTES = " + json.dumps(payload, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", type=Path, default=Path.home() / "cs2sim")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--site", type=Path, default=root / "data.js")
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--reuse-model", action="store_true", help="Use the saved local classifier and route bank")
    train_and_evaluate(parser.parse_args())
