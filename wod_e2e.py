"""Convert Waymo E2E TFRecord shards to folders and load them in PyTorch. No TensorFlow.

    pip install torch pillow numpy grpcio-tools
    python wod_e2e.py setup
    python wod_e2e.py convert "training_...tfrecord-00043-of-00263" data/train --limit 200
"""
import argparse
import json
import struct
import sys
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOS = HERE / "protos"
RAW = "https://raw.githubusercontent.com/waymo-research/waymo-open-dataset/master/src/"


def setup():
    """Download Waymo's .proto files (and their imports) and compile them."""
    from grpc_tools import protoc
    todo, done = ["waymo_open_dataset/protos/end_to_end_driving_data.proto"], []
    while todo:
        name = todo.pop()
        if name in done:
            continue
        text = urllib.request.urlopen(RAW + name).read().decode()
        path = PROTOS / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        done.append(name)
        todo += [l.split('"')[1] for l in text.splitlines()
                 if l.startswith('import "waymo_open_dataset')]
    if protoc.main(["protoc", f"-I{PROTOS}", f"--python_out={PROTOS}", *done]):
        raise RuntimeError("protoc failed")
    print("Setup complete.")


def read_tfrecord(path):
    """Record layout: length(8) crc(4) data(length) crc(4). CRCs are not checked."""
    with open(path, "rb") as f:
        while True:
            header = f.read(12)
            if not header:
                break
            length = struct.unpack("<Q", header[:8])[0]
            data = f.read(length)
            if len(data) != length:
                raise IOError("File is truncated; download it again.")
            f.read(4)
            yield data


def states(s):
    """EgoTrajectoryStates -> dict of float32 arrays (only the fields that are filled)."""
    keys = ["pos_x", "pos_y", "vel_x", "vel_y", "accel_x", "accel_y"]
    return {k: np.asarray(getattr(s, k), dtype=np.float32) for k in keys if len(getattr(s, k))}


def convert(tfrecord, out, limit):
    sys.path.insert(0, str(PROTOS))
    from waymo_open_dataset import dataset_pb2
    from waymo_open_dataset.protos import end_to_end_driving_data_pb2 as e2e
    count = 0
    for raw in read_tfrecord(tfrecord):
        if limit and count >= limit:
            break
        d = e2e.E2EDFrame.FromString(raw)
        name = d.frame.context.name
        folder = Path(out) / name
        folder.mkdir(parents=True, exist_ok=True)
        for image in d.frame.images:
            camera = dataset_pb2.CameraName.Name.Name(image.name).lower()
            (folder / f"{camera}.jpg").write_bytes(image.image)
        arrays = {f"past_{k}": v for k, v in states(d.past_states).items()}
        arrays.update({f"future_{k}": v for k, v in states(d.future_states).items()})
        np.savez(folder / "ego.npz", **arrays)
        (folder / "meta.json").write_text(json.dumps({"name": name, "intent": int(d.intent)}))
        count += 1
    print(f"Converted {count} frames into {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup")
    c = sub.add_parser("convert")
    c.add_argument("tfrecord")
    c.add_argument("out")
    c.add_argument("--limit", type=int, default=0, help="0 = all frames")
    args = parser.parse_args()
    if args.command == "setup":
        setup()
    else:
        convert(args.tfrecord, args.out, args.limit)
