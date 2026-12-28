"""Conditional random supports matching the within-class K-means intersections."""
import itertools
import math
import numpy as np
from replay import DATA


def sample(a, b, target, rng):
    shared = rng.permutation(sorted(a & b))
    left = rng.permutation(sorted(a - b))
    right = rng.permutation(sorted(b - a))
    h, k = len(shared) - target, 16 - target
    # Count valid allocations of the remaining shared and exclusive candidates.
    choices, weights = [], []
    for i in range(max(0, k-len(left)), min(k, h)+1):
        for j in range(max(0, k-len(right)), min(k, h-i)+1):
            choices.append((i,j))
            weights.append(math.comb(h,i)*math.comb(h-i,j)*
                           math.comb(len(left),k-i)*math.comb(len(right),k-j))
    weights = np.asarray(weights, float)
    i,j = choices[rng.choice(len(choices), p=weights/weights.sum())]
    x = set(shared[:target+i]) | set(left[:k-i])
    y = set(shared[:target]) | set(shared[target+i:target+i+j]) | set(right[:k-j])
    assert x <= a and y <= b and len(x) == len(y) == 16 and len(x & y) == target
    return x,y


def generate(ds):
    with np.load(DATA / (ds+"_plan.npz")) as plan:
        ids, labels = plan["train_ids"], plan["train_y"]
        label = dict(zip(ids, labels))
        order = dict(zip(sorted(ids), np.random.RandomState(2027).random_sample(len(ids))))
        pools = []
        for members in plan["pool"]:
            groups = [set() for _ in range(int(labels.max())+1)]
            for i in members:
                groups[label[i]].add(i)
            pools.append(groups)
        blocks = np.random.default_rng(20261217).permutation(np.arange(2062,2092)).reshape(10,3)
        rng = np.random.default_rng(20261217 + int(ds == "wild"))
        pairs, arms = [], []
        km = plan["kmeans"]
        for block in blocks:
            for a,b in itertools.combinations(sorted(block), 2):
                pairs.append([a,b])
                shared = set(km[a-2062]) & set(km[b-2062])
                left, right = [], []
                for x,y in zip(pools[a-2062], pools[b-2062]):
                    l,r = sample(x, y, len(shared & x), rng)
                    left.extend(sorted(l, key=order.get))
                    right.extend(sorted(r, key=order.get))
                arms.append([left,right] if ds == "wild" else [sorted(left),sorted(right)])
        np.testing.assert_array_equal(pairs, plan["pairs"])
        np.testing.assert_array_equal(arms, plan["matched"])
    print("PASS", ds, "30 pairs, 60 support sets", flush=True)
    return np.array(pairs), np.array(arms)


if __name__ == "__main__":
    for ds in ("wild","doc"):
        generate(ds)
