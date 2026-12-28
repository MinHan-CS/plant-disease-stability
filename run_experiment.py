"""Train all three classifiers from an external bank of frozen CLIP features."""
import argparse
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from replay import DATA, rebuild, draw
from src.adaptation import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["wild", "doc"])
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=1, choices=range(1, 31))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--archived-supports", action="store_true", help="Train on recorded IDs without reclustering")
    mode.add_argument("--matched", action="store_true", help="Train matched pairs; rounds counts pairs")
    args = parser.parse_args()
    if (args.bank/"bank.json").exists() and not (args.bank/"READY").exists():
        parser.error("Incomplete feature bank")
    if args.output.exists():
        parser.error("Choose a new output file.")
    ds = args.dataset
    rows = rebuild(ds)
    train = sorted((int(x["image_id"]), int(x["class_id"])) for x in rows if x["split"] == "train")
    ids, labels = np.array(train).T
    query_ids = [i for _, i in sorted((int(x["query_index"]), int(x["image_id"]))
                                     for x in rows if x["split"] == "test")]

    def load(name):
        return np.load(args.bank / (name + ".npy"), mmap_mode="r", allow_pickle=False)

    np.testing.assert_array_equal(load("train_ids"), ids)
    np.testing.assert_array_equal(load("query_ids"), query_ids)
    whole, views = load("whole"), load("views")
    text, query = torch.tensor(load("text")).float(), torch.tensor(load("query")).float()
    scale = load("log_scale").item()
    with np.load(DATA / (ds + ".npz")) as ref:
        g = torch.tensor(ref["g"], dtype=torch.long)
        expected = {k: ref[k] for k in ref.files}
    assert whole.shape == (len(ids), 512) and views.shape == (len(ids), 20, 512)
    assert query.shape == (len(query_ids), 512) and text.shape == (len(g), 512)
    def train_set(selected):
        pos = np.searchsorted(ids, np.sort(selected) if ds == "doc" else selected)
        np.testing.assert_array_equal(ids[pos], np.sort(selected) if ds == "doc" else selected)
        return predict(torch.from_numpy(views[pos]).float(), torch.tensor(labels[pos]),
                       text, query, g, scale)

    if args.matched:
        from matching import generate
        pairs, arms = generate(ds)
        result = {m+"_matched":[] for m in ("zs","lp","tip")}
        with np.load(DATA / (ds+"_plan.npz")) as plan, threadpool_limits(1):
            for i, pair in enumerate(arms[:args.rounds]):
                preds = [train_set(selected) for selected in pair]
                for m in ("zs","lp","tip"):
                    key = m + "_matched"
                    values = np.stack([x[m+"_raw"] for x in preds])
                    result[key].append(values)
                    print(i+1, key, "prediction mismatches:",
                          np.count_nonzero(values != plan[key][i]), flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as f:
            np.savez_compressed(f, **result, query_ids=query_ids, pairs=pairs[:args.rounds],
                                matched=arms[:args.rounds])
        return

    predictions = {}
    with np.load(DATA / (ds + "_plan.npz")) as plan, threadpool_limits(1):
        for i in range(args.rounds):
            seed = 2062 + i
            pool, random, km = draw(ds, rows, seed, None if args.archived_supports else whole)
            if args.archived_supports:
                km = plan["kmeans"][i]
            np.testing.assert_array_equal(pool, plan["pool"][i])
            for method, selected in (("random", random), ("kmeans", km)):
                np.testing.assert_array_equal(selected, plan[method][i])
                pred = train_set(selected)
                for key, value in pred.items():
                    predictions.setdefault(method + "_" + key, []).append(value)
                for model in ("zs", "lp", "tip"):
                    for rule in (["raw"] if method == "random" else ["raw", "crop"]):
                        suffix = "_random" if method == "random" else ("_crop" if rule == "crop" else "")
                        n = np.count_nonzero(pred[model + "_" + rule] != expected[model + suffix][i])
                        print(seed, method, model, rule, "prediction mismatches:", n, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, **predictions, query_ids=query_ids, seeds=np.arange(2062, 2062 + args.rounds))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()
