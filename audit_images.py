"""Verify decoded duplicates and replay R5 cleaning on the recorded inventory."""
import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

from replay import read, rebuild


def digest(path):
    with Image.open(path) as src:
        im = ImageOps.exif_transpose(src).convert("RGB")
        h = hashlib.sha256()
        for size in im.size:
            h.update(size.to_bytes(8, 'big'))
        h.update(im.tobytes())
        return h.digest()


def audit(ds, root, output=None):
    rows = read(ds + '_splits.csv')
    keep = {x['relative_path'] for x in rows}
    dropped = {x['relative_path']: x['reason'] for x in read('excluded_images.csv')
               if x['dataset'] == ds}
    groups = defaultdict(list)
    label = lambda path: path.split('/')[-2]
    for path in sorted(keep | dropped.keys()):
        groups[digest(root / path)].append(path)
    decisions = {}
    for paths in groups.values():
        if len({label(p) for p in paths}) > 1:
            reason = 'cross_class_exact_duplicate_group' if ds == 'wild' else 'exclude_label_conflict'
            decisions.update(dict.fromkeys(paths, reason))
        else:
            reason = 'same_class_exact_noncanonical' if ds == 'wild' else 'exclude_exact_duplicate'
            # Lexical order also prioritizes test/ over train/ on PlantDoc.
            decisions.update(dict.fromkeys(paths[1:], reason))
            decisions[paths[0]] = 'keep'
    if ds == 'doc':
        # These two manually confirmed same-source variants are not pixel-identical.
        for path, reason in dropped.items():
            if reason == 'source_conflict':
                assert decisions[path] == 'keep'
                decisions[path] = reason
    counts = Counter(label(p) for p, s in decisions.items()
                     if s == 'keep' and (ds == 'wild' or p.startswith('train/')))
    for path, s in decisions.items():
        if s == 'keep' and counts[label(path)] < (30 if ds == 'wild' else 16):
            decisions[path] = 'class_below_30' if ds == 'wild' else 'ineligible_class'
    errors = [(p, s, dropped.get(p, 'keep')) for p, s in decisions.items()
              if s != dropped.get(p, 'keep')]
    print(ds, dict(Counter(decisions.values())), flush=True)
    if errors:
        raise ValueError(f'{len(errors)} discrepancies (path, computed, archived): {errors[:4]}')
    rebuild(ds, root)
    if output:
        with output.open('x', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['relative_path', 'decision'])
            writer.writerows(sorted(decisions.items()))
    print('PASS cleaning and splits', ds)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['wild', 'doc'])
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    audit(args.dataset, args.root, args.output)
