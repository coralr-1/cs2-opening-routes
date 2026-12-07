"""Train and run a separate opening forecast model for each historical map."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import MiniBatchKMeans
from torch import nn

from dataset import HORIZON, RELEASE, SNAPSHOT, checksum, eligible_maps, load_rounds, open_inputs, partitions, test_bundle, verify_release

CLUSTERS = 32
SEED = 23
EPOCHS = 12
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
    order = np.lexsort((by_team[..., 1], by_team[..., 0]), axis=2)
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


class Classifier(nn.Module):
    def __init__(self, feature_count, player_count):
        super().__init__()
        self.players = nn.Embedding(player_count + 1, 12, padding_idx=0)
        self.classifier = nn.Sequential(
            nn.Linear(feature_count + 12, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.12),
            nn.Linear(128, 80), nn.LayerNorm(80), nn.SiLU(), nn.Dropout(0.12),
            nn.Linear(80, 2 * CLUSTERS),
        )

    def forward(self, features, player, side):
        context = torch.cat((features, self.players(player)), dim=1)
        return self.classifier(context).reshape(-1, 2, CLUSTERS)[torch.arange(len(side)), side]


class RouteBank:
    def __init__(self, paths, side):
        self.classes = {}
        self.labels = np.zeros(len(paths), dtype=np.int64)
        self.templates = {}
        self.spawn_cache = {}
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
        bank.spawn_cache = {}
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
        for slot, start in enumerate(starts):
            own_side = int(side[slot])
            key = (own_side, *start.tolist())
            if key not in self.spawn_cache:
                self.spawn_cache[key] = self.match_spawn(own_side, start)
            paths, log_support = self.spawn_cache[key]
            scores = log_support + np.log(np.maximum(probability[slot], 1e-12))
            weights = np.exp(scores - scores.max())
            weights /= weights.sum()
            ranked = np.argsort(-weights, kind="stable")[:3]
            result.append([(float(weights[label]), paths[label]) for label in ranked])
        return result

    def match_spawn(self, side, start):
        paths = np.empty((CLUSTERS, HORIZON + 1, 2), dtype=np.float32)
        log_support = np.empty(CLUSTERS, dtype=np.float32)
        taper = np.maximum(0, 1 - np.arange(HORIZON + 1) / 2.5)
        for label in range(CLUSTERS):
            options = self.templates[side, label]
            offset = start[None, :2] - options[:, 0, :2]
            distance = np.hypot(offset[:, 0], offset[:, 1])
            angle = np.abs((options[:, 0, 2] - start[2] + 180) % 360 - 180)
            i = np.argmin(distance + 0.06 * angle)
            paths[label] = options[i, :, :2] + taper[:, None] * offset[i]
            log_support[label] = -0.5 * (distance[i] / 90) ** 2
        return paths, log_support


def vocabulary(values, keep):
    identities, counts = np.unique(values[keep], return_counts=True)
    return {str(key): i for i, key in enumerate(identities[(counts >= 25) & (identities != "")], 1)}


def tensor_ids(values, vocab):
    return torch.tensor([vocab.get(str(value), 0) for value in values.ravel()], dtype=torch.long)


def tensors(current, previous, vocab):
    base, context = encode(current, previous)
    return (
        torch.from_numpy(np.concatenate((base, context), axis=-1).reshape(-1, base.shape[-1] + context.shape[-1])),
        tensor_ids(current["ids"], vocab["players"]),
        torch.from_numpy(current["side"].reshape(-1).astype(np.int64)),
        base.shape[-1],
    )


def fit(current, previous, targets, validate):
    torch.manual_seed(SEED)
    is_train = ~validate
    vocab = {"players": vocabulary(current["ids"], is_train)}
    features, players, sides, current_width = tensors(current, previous, vocab)
    targets = targets.reshape(-1, HORIZON + 1, 4)
    alive = (targets[:, :, 3] == 1).all(axis=1)
    training = np.flatnonzero(alive & np.repeat(is_train, 10))
    validation = np.flatnonzero(alive & np.repeat(validate, 10))
    if len(validation) == 0:
        raise ValueError("No complete validation routes")
    bank = RouteBank(targets[training], sides[training].numpy())
    labels = torch.zeros(len(sides), dtype=torch.long)
    labels[training] = torch.from_numpy(bank.labels)
    labels[validation] = torch.from_numpy(bank.assign(targets[validation], sides[validation].numpy()))
    model = Classifier(features.shape[1], len(vocab["players"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0016, weight_decay=.01)
    best = None
    best_loss = np.inf
    for _ in range(EPOCHS):
        model.train()
        order = torch.from_numpy(training)[torch.randperm(len(training))]
        for batch in order.split(1024):
            optimizer.zero_grad(set_to_none=True)
            samples = features[batch].clone()
            # Training with missing history lets the same model perform the context ablation.
            hide = torch.rand(len(batch)) < .28
            samples[hide, current_width:] = 0
            loss = nn.functional.cross_entropy(model(samples, players[batch], sides[batch]), labels[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            valid = features[validation]
            context_loss = nn.functional.cross_entropy(
                model(valid, players[validation], sides[validation]), labels[validation],
            ).item()
            valid[:, current_width:] = 0
            opening_loss = nn.functional.cross_entropy(
                model(valid, players[validation], sides[validation]), labels[validation],
            ).item()
        value = (context_loss + opening_loss) / 2
        if value < best_loss:
            best_loss = value
            best = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}

    info = {"training_routes": len(training), "validation_routes": len(validation),
            "validation_loss": round(best_loss, 4), "input_width": features.shape[1]}
    return best, bank, vocab, info


def fit_map(clean, splits, hashes, folder):
    folder.mkdir(parents=True, exist_ok=True)
    fit_maps = pd.concat([splits["train"], splits["validation"]])
    current, previous, paths, rounds = load_rounds(clean, fit_maps)
    validation = rounds.map_uid.isin(splits["validation"].map_uid).to_numpy()
    weights, bank, vocab, counts = fit(current, previous, paths, validation)
    torch.save({"weights": weights, "vocab": vocab, "input_width": counts["input_width"]}, folder / "model.pt")
    np.savez_compressed(folder / "templates.npz", **{
        f"{side}_{label}": paths for (side, label), paths in bank.templates.items()
    })
    protocol = {
        "dataset": RELEASE, "snapshot_published_utc": SNAPSHOT, "dataset_sha256": hashes,
        "splits": {name: {
            "events": frame[["event_id", "event_name"]].drop_duplicates().sort_values("event_id").values.tolist(),
            "map_count": len(frame), "match_ids": sorted(frame.match_id.unique().tolist()),
        } for name, frame in splits.items()},
        "settings": {"seconds": HORIZON, "seed": SEED, "epochs": EPOCHS,
                     "model_fit": "train", "checkpoint_selection": "validation", "history_dropout": .28},
        "sealed": {"model.pt": checksum(folder / "model.pt"), "templates.npz": checksum(folder / "templates.npz")},
        **counts,
    }
    (folder / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n")
    return protocol


def forecast(folder):
    protocol = json.loads((folder / "protocol.json").read_text())
    for name, expected in protocol["sealed"].items():
        if checksum(folder / name) != expected:
            raise ValueError(f"{name} changed after fitting")
    current, previous = open_inputs(folder / "test_openings.npz")
    saved = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    bank = RouteBank.load(folder / "templates.npz")
    vocab = saved["vocab"]
    model = Classifier(saved["input_width"], len(vocab["players"]))
    model.load_state_dict(saved["weights"])
    model.eval()
    features, players, sides, current_width = tensors(current, previous, vocab)
    with torch.inference_mode():
        with_context = model(features, players, sides).softmax(dim=1).numpy().reshape(-1, 10, CLUSTERS)
        features[:, current_width:] = 0
        opening_only = model(features, players, sides).softmax(dim=1).numpy().reshape(-1, 10, CLUSTERS)

    actual_side = current["side"]
    predicted = np.empty((len(actual_side), 10, 3, HORIZON + 1, 2), dtype=np.float32)
    weights = np.empty((len(actual_side), 10, 3), dtype=np.float32)
    baseline = np.empty((len(actual_side), 10, HORIZON + 1, 2), dtype=np.float32)
    for i, (side, starts) in enumerate(zip(actual_side, current["start"])):
        for slot, routes in enumerate(bank.choose(with_context[i], side, starts)):
            for rank, (weight, path) in enumerate(routes):
                predicted[i, slot, rank] = path
                weights[i, slot, rank] = weight
        for slot, routes in enumerate(bank.choose(opening_only[i], side, starts)):
            baseline[i, slot] = routes[0][1]
    expected_starts = current["start"][:, :, :2]
    np.testing.assert_array_equal(predicted[:, :, 0, 0], expected_starts)
    np.testing.assert_array_equal(baseline[:, :, 0], expected_starts)
    np.savez_compressed(folder / "predictions.npz", routes=predicted, weights=weights, baseline=baseline)
    (folder / "forecast.sha256").write_text(checksum(folder / "predictions.npz") + "\n")


def score_routes(prediction, actual):
    difference = np.linalg.norm(prediction[:, :, 1:] - actual[:, :, 1:, :2], axis=-1)
    alive = actual[:, :, 1:, 3] == 1
    return {"ade": round(float(difference[alive].mean()), 1),
            "fde": round(float(difference[:, :, -1][alive[:, :, -1]].mean()), 1),
            "positions": int(alive.sum())}


def verify_predictions(folder):
    if checksum(folder / "predictions.npz") != (folder / "forecast.sha256").read_text().strip():
        raise ValueError("Predictions changed before scoring")
    with np.load(folder / "predictions.npz") as file:
        routes, weights, baseline = file["routes"], file["weights"], file["baseline"]
    with np.load(folder / "test_truth.npz") as file:
        truth = file["tracks"]
    _, previous = open_inputs(folder / "test_openings.npz")
    history = previous["available"]
    report = {
        "rounds": len(truth), "rounds_with_history": int(history.sum()),
        "all": {"full": score_routes(routes[:, :, 0], truth), "current": score_routes(baseline, truth)},
        "with_previous": {"full": score_routes(routes[history, :, 0], truth[history]),
                          "current": score_routes(baseline[history], truth[history])},
    }
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return routes, weights, baseline, truth, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", type=Path, default=Path.home() / "cs2sim")
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--map", action="append", help="Repeat to limit the run to selected map names")
    parser.add_argument("--stage", choices=("all", "fit", "prepare", "forecast", "score"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(4)
    clean = args.sim / "data/clean"
    offline = args.stage in ("forecast", "score")
    maps = None if offline else eligible_maps(clean)
    hashes = verify_release(clean) if args.stage in ("all", "fit", "prepare") else None
    map_names = args.map or (sorted(maps.map_name.unique()) if maps is not None
                            else sorted(path.name for path in args.artifacts.glob("de_*") if path.is_dir()))
    for name in map_names:
        folder = args.artifacts / name
        split = partitions(maps, name) if maps is not None else None
        print(name, args.stage, flush=True)
        if args.stage in ("all", "fit"):
            protocol = fit_map(clean, split, hashes, folder)
            print(f"  fitted {protocol['training_routes']} routes, selected using {protocol['validation_routes']}", flush=True)
        if args.stage in ("all", "prepare"):
            test_bundle(clean, split["test"], folder)
        if args.stage in ("all", "forecast"):
            forecast(folder)
        if args.stage in ("all", "score"):
            _, _, _, _, result = verify_predictions(folder)
            print(f"  held out {result['rounds']} rounds · {result['with_previous']}", flush=True)


if __name__ == "__main__":
    main()
