"""Optional CPU adaptation from user-supplied frozen features."""
import argparse
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src.adaptation import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with np.load(args.features, allow_pickle=False) as data, threadpool_limits(1):
        inputs = [torch.as_tensor(data[key], dtype=torch.long if key in ("g", "y")
                                  else torch.float32)
                  for key in ("views", "y", "text", "query", "g")]
        results = predict(*inputs, data["log_scale"].item())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **results)


if __name__ == "__main__":
    main()
