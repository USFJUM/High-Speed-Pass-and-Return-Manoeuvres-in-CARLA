"""Waymo imitation training for the ResNet-18 encoder (local PC or Google Colab).

  python train_waymo.py                      convert data/waymo, then train
  python train_waymo.py --convert-only       only convert TFRecords to small .npz files
  python train_waymo.py --fresh              ignore old checkpoints

Running the same command again continues from the latest checkpoint.
Checkpoints:
  waymo_imitation.pt         best validation ADE (use this one in CARLA)
  waymo_imitation_latest.pt  last epoch + optimizer (only for resuming)
"""
import argparse
import io
import math
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import wod_e2e
from planner.config import ROOT, Config
from planner.models import FUTURE, PAST, Encoder, ego_features

ARCH = "resnet18"
KEYS = ("image", "history", "future", "intent", "group")


def front_image(data, width, height):
    image = Image.open(io.BytesIO(data))
    image.draft("RGB", (width * 2, height * 2))             # faster JPEG decoding
    image = image.convert("RGB")
    w, h = image.size
    cw, ch = min(w, h * width // height), min(h, w * height // width)
    box = ((w - cw) // 2, (h - ch) // 2, (w + cw) // 2, (h + ch) // 2)
    return np.asarray(image.crop(box).resize((width, height))).transpose(2, 0, 1)


def preprocess(cfg, raw_dir, data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in raw_dir.glob("*") if "tfrecord" in p.name) if raw_dir.exists() else []
    todo = [p for p in files if not (data_dir / (p.name + ".npz")).exists()]
    if not todo:
        return
    if not (wod_e2e.PROTOS / "waymo_open_dataset" / "protos").exists():
        wod_e2e.setup()
    sys.path.insert(0, str(wod_e2e.PROTOS))
    from waymo_open_dataset.protos import end_to_end_driving_data_pb2 as e2e
    for path in todo:
        rows = {k: [] for k in KEYS}
        for raw in wod_e2e.read_tfrecord(path):
            d = e2e.E2EDFrame.FromString(raw)
            past, future = d.past_states, d.future_states
            front = [i for i in d.frame.images if i.name == 1]
            if len(past.pos_x) != PAST or len(future.pos_x) != FUTURE or not front:
                continue
            pair = lambda x, y: (np.stack([x, y], 1) if len(x) == PAST
                                 else np.zeros((PAST, 2)))
            rows["history"].append(ego_features(pair(past.pos_x, past.pos_y),
                                                pair(past.vel_x, past.vel_y),
                                                pair(past.accel_x, past.accel_y)))
            origin = np.array([past.pos_x[-1], past.pos_y[-1]])
            rows["future"].append((np.stack([future.pos_x, future.pos_y], 1)
                                   - origin).astype(np.float32))
            rows["image"].append(front_image(front[0].image, cfg.image_w, cfg.image_h))
            rows["intent"].append(d.intent)
            rows["group"].append(zlib.crc32(
                d.frame.context.name.rsplit("-", 1)[0].encode()))
        if not rows["image"]:
            print(f"{path.name}: no usable frames; skipped.")
            continue
        temporary = data_dir / (path.name + ".tmp.npz")
        np.savez(temporary, **{k: np.asarray(v) for k, v in rows.items()})
        temporary.replace(data_dir / (path.name + ".npz"))
        print(f"{path.name}: converted {len(rows['image'])} frames")


def load_data(data_dir, cache=ROOT / "cache"):
    """Images stay on the local disk (memory map), so all data fits in little RAM."""
    files = sorted(f for f in data_dir.glob("*.npz") if not f.name.endswith(".tmp.npz"))
    if not files:
        raise SystemExit(f"No processed data in {data_dir}")
    cache.mkdir(parents=True, exist_ok=True)
    done = cache / "done.txt"
    stamp = "\n".join(f"{f.name} {f.stat().st_size}" for f in files)
    if not done.exists() or done.read_text() != stamp:
        done.unlink(missing_ok=True)
        sizes = []
        for f in files:
            with np.load(f) as z:
                sizes.append(len(z["intent"]))
        out, at = {}, 0
        for number, (f, n) in enumerate(zip(files, sizes), 1):
            with np.load(f) as z:
                for k in KEYS:
                    part = z[k]
                    if k not in out:
                        out[k] = np.lib.format.open_memmap(
                            cache / f"{k}.npy", "w+", part.dtype, (sum(sizes), *part.shape[1:]))
                    out[k][at:at + n] = part
            at += n
            print(f"cached {number}/{len(files)}: {f.name}", flush=True)
        for array in out.values():
            array.flush()
        del out
        done.write_text(stamp)
    return {k: np.load(cache / f"{k}.npy", mmap_mode="r" if k == "image" else None)
            for k in KEYS}


def augment(image, history, intent, future, flip):
    """Random shift, colour, noise and cutout on the GPU. Optional mirroring."""
    n, device = len(image), image.device
    r = lambda: torch.rand(n, 1, 1, 1, device=device)
    theta = torch.eye(2, 3, device=device).repeat(n, 1, 1)
    scale = 1 - 0.08 * torch.rand(n, device=device)
    theta[:, 0, 0], theta[:, 1, 1] = scale, scale
    theta[:, :, 2] = (torch.rand(n, 2, device=device) - 0.5) * 0.08
    grid = F.affine_grid(theta, image.shape, align_corners=False)
    image = F.grid_sample(image, grid, padding_mode="border", align_corners=False)
    image = image * (0.7 + 0.6 * r())                                   # brightness
    mean = image.mean((1, 2, 3), keepdim=True)
    image = (image - mean) * (0.7 + 0.6 * r()) + mean                   # contrast
    gray = image.mean(1, keepdim=True)
    image = gray + (image - gray) * (0.6 + 0.8 * r())                   # saturation
    image = (image + 0.02 * torch.randn_like(image)).clamp(0, 1)
    h, w = image.shape[2:]
    ys, xs = torch.arange(h, device=device), torch.arange(w, device=device)
    top = torch.randint(0, h - 24, (n, 1), device=device)
    left = torch.randint(0, w - 32, (n, 1), device=device)
    hole = (((ys >= top) & (ys < top + 24))[:, None, :, None]
            & ((xs >= left) & (xs < left + 32))[:, None, None, :])
    hole = hole & (r() < 0.5)
    image = image.masked_fill(hole, 0.5)
    if flip:
        m = torch.rand(n, device=device) < 0.5
        image = torch.where(m[:, None, None, None], image.flip(-1), image)
        sign = torch.where(m, -1.0, 1.0)
        history, future = history.clone(), future.clone()
        history[:, 1::2] *= sign[:, None]                 # every y value
        future[:, :, 1] *= sign[:, None]
        swapped = torch.tensor([0, 1, 3, 2], device=device)[intent]     # left <-> right
        intent = torch.where(m, swapped, intent)
    return image, history, intent, future


def save(path, obj):
    temporary = path.with_suffix(".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


def main():
    cfg = Config()
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=ROOT / "data" / "waymo")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "waymo_processed")
    p.add_argument("--out", type=Path, default=ROOT / "checkpoints")
    p.add_argument("--convert-only", action="store_true")
    p.add_argument("--epochs", type=int, default=30, help="total epochs")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4, help="new layers")
    p.add_argument("--backbone-lr", type=float, default=5e-5, help="pretrained ResNet")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--patience", type=int, default=8, help="early stopping")
    p.add_argument("--flip", action="store_true",
                   help="mirror augmentation (also shows left-hand traffic)")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--no-pretrained", action="store_true", help="skip ImageNet weights (tests)")
    args = p.parse_args()

    preprocess(cfg, args.raw, args.data)
    if args.convert_only:
        return

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    data = load_data(args.data)
    val = data["group"] % 10 == 0                   # whole drives, never single frames
    train_ids, val_ids = np.flatnonzero(~val), np.flatnonzero(val)
    if not len(train_ids) or not len(val_ids):
        raise SystemExit("Need more drives to make train and validation sets.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    model = Encoder().to(device)
    backbone = list(model.backbone.parameters())
    ids_backbone = {id(x) for x in backbone}
    others = [x for x in model.parameters() if id(x) not in ids_backbone]
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": args.backbone_lr}, {"params": others, "lr": args.lr}],
        weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    args.out.mkdir(parents=True, exist_ok=True)
    best_path = args.out / "waymo_imitation.pt"
    latest_path = args.out / "waymo_imitation_latest.pt"
    start, best, bad = 0, float("inf"), 0
    if latest_path.exists() and not args.fresh:
        ck = torch.load(latest_path, map_location=device)
        if ck.get("arch") != ARCH:
            raise SystemExit(f"{latest_path} is from the old model. Use --fresh "
                             "(after moving the old checkpoints to another folder).")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start, best, bad = ck["epoch"], ck["best_ade"], ck["bad"]
        print(f"Resuming after epoch {start}, best ADE {best:.3f} m")
    elif not args.no_pretrained:
        model.load_imagenet()
        print("Loaded ImageNet weights.")

    def batch(ids):
        get = lambda k: torch.from_numpy(data[k][ids]).to(device)
        return (get("image").float() / 255, get("history").float(),
                get("intent").long(), get("future").float())

    velocity = data["history"][val_ids][:, -4:-2] * 30
    times = (np.arange(1, FUTURE + 1) / 4)[None, :, None]
    constant = np.linalg.norm(velocity[:, None] * times - data["future"][val_ids], axis=2)
    print(f"Device: {device}; frames: train={len(train_ids)}, val={len(val_ids)}; "
          f"constant-velocity ADE={constant.mean():.2f} m")

    steps = math.ceil(len(train_ids) / args.batch_size)

    def factor(step):                               # 1 epoch warm-up, then cosine
        if step < steps:
            return (step + 1) / steps
        x = min(1.0, (step - steps) / max(1, (args.epochs - 1) * steps))
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * x))

    for epoch in range(start + 1, args.epochs + 1):
        if bad >= args.patience:
            print("Early stopping: validation ADE no longer improves.")
            break
        model.train()
        order = np.random.permutation(train_ids)
        loss_sum, ade_sum = 0.0, 0.0
        for i, at in enumerate(range(0, len(order), args.batch_size)):
            ids = order[at:at + args.batch_size]
            for group, base in zip(optimizer.param_groups, (args.backbone_lr, args.lr)):
                group["lr"] = base * factor((epoch - 1) * steps + i)
            image, history, intent, future = augment(*batch(ids), args.flip)
            with torch.autocast(device.type, enabled=amp):
                prediction = model(image, history, intent)[1]
                loss = F.smooth_l1_loss(prediction.float(), future)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * len(ids)
            ade_sum += (prediction.detach() - future).norm(dim=2).mean().item() * len(ids)

        model.eval()
        errors = []
        with torch.no_grad():
            for at in range(0, len(val_ids), args.batch_size):
                image, history, intent, future = batch(val_ids[at:at + args.batch_size])
                errors.append((model(image, history, intent)[1] - future).norm(dim=2).cpu())
        errors = torch.cat(errors)
        ade, fde = errors.mean().item(), errors[:, -1].mean().item()
        improved = ade < best
        best, bad = (ade, 0) if improved else (best, bad + 1)
        state = {"model": model.state_dict(), "arch": ARCH, "epoch": epoch,
                 "ade": ade, "best_ade": best}
        if improved:
            save(best_path, state)
        save(latest_path, {**state, "optimizer": optimizer.state_dict(),
                           "scaler": scaler.state_dict(), "bad": bad})
        print(f"epoch {epoch:3d} | loss {loss_sum / len(order):.4f} | "
              f"train ADE {ade_sum / len(order):.3f} | val ADE {ade:.3f} | FDE {fde:.3f}"
              f"{' | BEST' if improved else ''}", flush=True)
    print(f"Finished. Best validation ADE={best:.3f} m -> {best_path}")


if __name__ == "__main__":
    main()
