"""Replay the course protocol from the retained inventory. Never write to data/."""
import argparse
import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PARTS = ("train", "val", "test")


def read(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def wild_partition(paths, label):
    ordered = sorted(paths)
    key = f"course_tail_81_20_v1\0{2027}\0{label}".encode()
    random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "big")).shuffle(ordered)
    raw = [len(paths) * frac for frac in (.6, .2, .2)]
    counts = list(map(int, raw))
    rank = sorted(range(3), key=lambda i: (counts[i] - raw[i], i))
    for i in rank[:len(paths) - sum(counts)]:
        counts[i] += 1
    return dict(zip(ordered, [p for p, n in zip(PARTS, counts) for _ in range(n)], strict=True))


def rebuild(dataset, raw_root=None):
    rows = read(dataset + "_splits.csv")
    by_class = defaultdict(list)
    for row in rows:
        by_class[row["class_name"]].append(row["relative_path"])
    if dataset == "wild":
        partitions = {}
        for label, paths in by_class.items():
            assert len(paths) >= 30
            partitions.update(wild_partition(paths, label))
    else:
        partitions = {p: p.split("/")[0] for paths in by_class.values() for p in paths}
        assert set(partitions.values()) == {"train", "test"}
    excluded = [x["relative_path"] for x in read("excluded_images.csv") if x["dataset"] == dataset]
    assert set(excluded).isdisjoint(partitions) and len(partitions) == len(rows)
    if raw_root:
        missing = [p for p in partitions if not (raw_root / p).is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} missing retained files, first: {missing[0]}")
    for row in rows:
        split = partitions[row["relative_path"]]
        if split != row["split"]:
            raise ValueError("Split mismatch: " + row["relative_path"])
        row["split"] = split
    for part in PARTS:
        subset = [x for x in rows if x["split"] == part]
        if part == "train" or not subset:
            continue
        subset.sort(key=lambda x: int(x["query_index"]))
        with np.load(DATA / ("validation.npz" if part == "val" else dataset + ".npz")) as z:
            np.testing.assert_array_equal([int(x["query_index"]) for x in subset], np.arange(len(z["y"])))
            np.testing.assert_array_equal([int(x["class_id"]) for x in subset], z["y"])
            np.testing.assert_array_equal([int(x["crop_id"]) for x in subset], z["g"][z["y"]])
    return rows


def draw(dataset, rows, seed, features=None):
    train = sorted((int(x["image_id"]), int(x["class_id"])) for x in rows if x["split"] == "train")
    ids, labels = np.array(train).T
    order = np.random.RandomState(2027).random_sample(len(ids))
    pool_rng, pick_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    pools, picks, km = [], [], []
    for c in range(labels.max() + 1):
        block = np.flatnonzero(labels == c)
        size = 16 + (len(block) - 16 + 1) // 2
        candidate = np.sort(pool_rng.choice(block, size, replace=False))
        pools.extend(ids[candidate])

        def arrange(indices):
            if dataset == "wild":
                indices = indices[np.argsort(order[indices])]
            return ids[indices]

        picks.extend(arrange(pick_rng.choice(candidate, 16, replace=False)))
        if features is not None:
            from src.adaptation import representatives
            positions = representatives(features[candidate], plantdoc=(dataset == "doc"))
            km.extend(arrange(candidate[positions]))
    return np.array(pools), np.array(picks), np.array(km)


def replay(dataset, raw_root=None, whole=None, save=None):
    rows = rebuild(dataset, raw_root)
    train = sorted((int(x["image_id"]), int(x["class_id"])) for x in rows if x["split"] == "train")
    features = None
    if whole:
        features = np.load(whole, mmap_mode="r", allow_pickle=False)
        assert features.shape == (len(train), 512)
    pools, picks, km = [], [], []
    with np.load(DATA / (dataset + "_plan.npz")) as plan:
        np.testing.assert_array_equal(train, np.column_stack([plan["train_ids"], plan["train_y"]]))
        for i in range(30):
            a, b, c = draw(dataset, rows, 2062 + i, features)
            pools.append(a)
            picks.append(b)
            if whole:
                km.append(c)
        result = dict(pool=pools, random=picks)
        if whole:
            result["kmeans"] = km
        for key, values in result.items():
            np.testing.assert_array_equal(values, plan[key], err_msg=dataset + " " + key)
    if save:
        save.mkdir(parents=True, exist_ok=True)
        with (save / (dataset + "_replay.csv")).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(save / (dataset + "_replay.npz"), **result)
    print(f"PASS {dataset}: {len(rows)} split assignments, 30 rounds: {', '.join(result)}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["wild", "doc", "both"], default="both")
    parser.add_argument("--root", type=Path, help="Optional original image root, retained paths only")
    parser.add_argument("--whole", type=Path, help="Raw training features sorted by image_id (.npy)")
    parser.add_argument("--save", action="store_true", help="Write replay files in outputs/")
    args = parser.parse_args()
    if args.dataset == "both" and (args.root or args.whole):
        parser.error("Specify a single dataset when using --root or --whole")
    for dataset in (["wild", "doc"] if args.dataset == "both" else [args.dataset]):
        target = ROOT / "outputs" if args.save else None
        if args.whole:
            from threadpoolctl import threadpool_limits
            import torch
            import sklearn
            with threadpool_limits(1):
                replay(dataset, args.root, args.whole, target)
        else:
            replay(dataset, args.root, None, target)
