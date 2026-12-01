import argparse
import math
import random
from pathlib import Path

import cv2
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

BASE = Path(__file__).resolve().parent
DATASET = Path("dataset_drones_v2")
OUTPUT_DIR = BASE / "runs" / "video_detector"
WEIGHTS_OUT = OUTPUT_DIR / "modelo_video_drones.pth"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
NUM_CLASSES = 2  # 0 = fondo (implÃ­cito), 1 = dron


def build_model(weights: bool = True):
    model = fasterrcnn_mobilenet_v3_large_320_fpn(weights="DEFAULT" if weights else None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    return model


class DroneDataset(Dataset):
    def __init__(self, split: str, augment: bool = False):
        self.images_dir = DATASET / split / "images"
        self.labels_dir = DATASET / split / "labels"
        self.paths = sorted(
            p for p in self.images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.paths:
            raise SystemExit(f"No hay imÃ¡genes en {self.images_dir}")
        self.augment = augment

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        image_path = self.paths[index]
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise RuntimeError(f"No se pudo leer {image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        boxes = []
        label_path = self.labels_dir / f"{image_path.stem}.txt"
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                _, xc, yc, bw, bh = map(float, parts)
                boxes.append([
                    (xc - bw / 2) * w,
                    (yc - bh / 2) * h,
                    (xc + bw / 2) * w,
                    (yc + bh / 2) * h,
                ])

        image = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)

        if self.augment and random.random() < 0.5:
            image = torch.flip(image, dims=[2])
            if boxes.shape[0]:
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]

        if boxes.shape[0]:
            boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
            boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)
            valid = ((boxes[:, 2] - boxes[:, 0]) > 1) & ((boxes[:, 3] - boxes[:, 1]) > 1)
            boxes = boxes[valid]

        labels = torch.ones((boxes.shape[0],), dtype=torch.int64)
        return image, {"boxes": boxes, "labels": labels}


def collate(batch):
    return tuple(zip(*batch))


@torch.no_grad()
def evaluate_loss(model, loader, device) -> float:
    # torchvision solo calcula pÃ©rdidas en modo entrenamiento; no actualiza pesos.
    model.train()
    total = 0.0
    count = 0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        losses = model(images, targets)
        loss = sum(losses.values()).item()
        if math.isfinite(loss):
            total += loss
            count += 1
    return total / count if count else float("nan")


def train(epochs: int, batch_size: int, lr: float) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    train_ds = DroneDataset("train", augment=True)
    val_ds = DroneDataset("val")
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate
    )

    model = build_model(weights=True).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=max(1, epochs // 3), gamma=0.1
    )

    best_val = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        counted = 0
        skipped = 0
        for step, (images, targets) in enumerate(train_loader, 1):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            losses = model(images, targets)
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                # Un lote con pÃ©rdida nan no debe tocar los pesos.
                optimizer.zero_grad()
                skipped += 1
                continue
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=10.0)
            optimizer.step()
            total += loss.item()
            counted += 1
            if step % 50 == 0:
                print(f"Ã©poca {epoch} paso {step}/{len(train_loader)} pÃ©rdida {loss.item():.3f}")

        scheduler.step()
        train_loss = total / counted if counted else float("nan")
        val_loss = evaluate_loss(model, val_loader, device)
        print(
            f"Ã©poca {epoch}: entrenamiento {train_loss:.3f}, validaciÃ³n {val_loss:.3f}"
            f" (lotes omitidos por nan: {skipped})"
        )

        if math.isfinite(val_loss) and val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), WEIGHTS_OUT)
            print(f"  mejor modelo guardado en {WEIGHTS_OUT}")

    print("Entrenamiento terminado.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena el detector de drones tipo Faster R-CNN.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.005)
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs debe ser mayor que cero.")
    train(args.epochs, args.batch, args.lr)


if __name__ == "__main__":
    main()
