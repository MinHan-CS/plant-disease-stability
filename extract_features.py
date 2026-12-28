"""Build a resumable train/test bank from listed raw images, without downloads."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from replay import DATA, rebuild
from src.encoder import EXPECTED, Vision, encode_one, load_state, text_vectors, whole


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["wild", "doc"])
    parser.add_argument("root", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("Batch size must be positive")
    torch.set_num_threads(4)
    ds, dest = args.dataset, args.output
    rows = rebuild(ds, args.root)
    train = sorted((x for x in rows if x["split"] == "train"), key=lambda x:int(x["image_id"]))
    test = sorted((x for x in rows if x["split"] == "test"), key=lambda x:int(x["query_index"]))
    labels = {int(x["class_id"]): x["class_name"] for x in train}
    prompts = ["a photo of a plant disease called " + labels[i].lower().replace("_"," ")
               for i in range(len(labels))]
    state = load_state(args.weights)
    text = text_vectors(args.weights, state, prompts).numpy()
    net = Vision(state).eval().to(args.device)
    dest.mkdir(parents=True, exist_ok=True)
    meta = dest / "bank.json"
    signature = dict(dataset=ds, weights=EXPECTED, root_digest=hashlib.sha256(
        str(args.root.resolve()).encode()).hexdigest(), version=1,
        split=hashlib.sha256((DATA / (ds+"_splits.csv")).read_bytes()).hexdigest(),
        text=hashlib.sha256(text.tobytes()).hexdigest(), device=args.device, batch=args.batch)
    if meta.exists():
        if json.loads(meta.read_text()) != signature:
            raise ValueError("Configuration changed. Use a different output path.")
    elif any(dest.iterdir()):
        raise FileExistsError("Choose an empty feature directory")
    else:
        meta.write_text(json.dumps(signature))
    if (dest / "READY").exists():
        print("Bank already complete")
        return

    def encode(name, records, augmented=False):
        shape = (len(records), 20, 512) if augmented else (len(records), 512)
        path = dest / (name + ".npy")
        cursor = dest / (name + ".progress")
        start = int(cursor.read_text()) if cursor.exists() else 0
        if start and not path.exists():
            raise FileNotFoundError(path)
        arr = np.lib.format.open_memmap(path, mode="r+" if start else "w+", dtype="float32", shape=shape)
        if arr.shape != shape or arr.dtype != np.float32:
            raise ValueError(path)
        step = 1 if augmented else args.batch
        for i in range(start, len(records), step):
            block = records[i:i+step]
            if augmented:
                x = block[0]
                values = encode_one(net, args.root / x["relative_path"], int(x["image_id"]),
                                    args.device, args.batch)[None]
            else:
                batch = torch.stack([whole(args.root / x["relative_path"], ds) for x in block])
                values = net(batch.to(args.device)).cpu().numpy()
            if not np.isfinite(values).all() or (np.linalg.norm(values, axis=-1)==0).any():
                raise ValueError(f"Invalid {name} at {i}")
            end = i + len(block)
            arr[i:end] = values
            if end == len(records) or (i // step) % 32 == 0:
                arr.flush()
                temp = cursor.with_suffix(".tmp")
                temp.write_text(str(end))
                temp.replace(cursor)
                print(name, end, "/", len(records), flush=True)

    np.save(dest/"text.npy", text)
    np.save(dest/"log_scale.npy", state["logit_scale"].cpu().numpy())
    np.save(dest/"train_ids.npy", [int(x["image_id"]) for x in train])
    np.save(dest/"query_ids.npy", [int(x["image_id"]) for x in test])
    encode("whole", train)
    encode("query", test)
    encode("views", train, True)
    (dest/"READY").touch()


if __name__ == "__main__":
    main()
