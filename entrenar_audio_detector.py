import argparse
import random
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from scipy.signal import resample_poly

BASE = Path(__file__).resolve().parent
OUTPUT_DIR = BASE / "runs" / "audio_detector"
WEIGHTS_OUT = OUTPUT_DIR / "modelo_audio_drones.pt"

SR = 16000             # todos los audios se llevan a 16 kHz
WIN_S = 2.0            # ventanas de 2 segundos
N_FFT = 512
HOP = 256
N_MELS = 40
SILENCE_FRACTION = 0.10  # descarta el 10% de ventanas más silenciosas
CLASSES = ["dron", "ninguno"]  # índice 0 = dron (quad o hexa), 1 = sin dron


def load_mono_16k(path: Path) -> np.ndarray:
    data, sr = sf.read(str(path), always_2d=True)
    mono = data.mean(axis=1)
    if sr != SR:
        ratio = Fraction(SR, sr)
        mono = resample_poly(mono, ratio.numerator, ratio.denominator)
    return mono.astype(np.float32)


def mel_filterbank(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    def hz_to_mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel_to_hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    mels = np.linspace(hz_to_mel(0), hz_to_mel(sr / 2), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel_to_hz(mels) / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(left, center):
            fb[m - 1, k] = (k - left) / max(center - left, 1)
        for k in range(center, right):
            fb[m - 1, k] = (right - k) / max(right - center, 1)
    return fb


FB = mel_filterbank(SR, N_FFT, N_MELS)
WINDOW = np.hanning(N_FFT).astype(np.float32)


def log_mel(x: np.ndarray) -> np.ndarray:
    frames = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(frames)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * WINDOW, axis=1)) ** 2
    mel = np.log(spec @ FB.T + 1e-6).T
    # Normalizar cada ventana quita el efecto del volumen.
    mel = (mel - mel.mean()) / (mel.std() + 1e-6)
    return mel.astype(np.float32)


def split_windows(x: np.ndarray) -> list[np.ndarray]:
    n = int(WIN_S * SR)
    return [x[i * n:(i + 1) * n] for i in range(len(x) // n)]


def label_from_name(path: Path) -> int | None:
    """Clase por nombre: 'quad' o 'hexa' = 0 (dron), 'no_drone' = 1 (sin dron)."""
    name = path.stem.lower()
    if "no_drone" in name or "ninguno" in name:
        return 1
    if "hexa" in name or "quad" in name:
        return 0
    return None


def file_examples(path: Path, label: int) -> list[tuple[np.ndarray, int]]:
    """Ventanas con sonido del archivo, todas con la misma etiqueta del nombre."""
    windows = split_windows(load_mono_16k(path))
    if len(windows) < 10:
        return []
    rms = np.array([np.sqrt(np.mean(w ** 2)) for w in windows])
    n_silence = int(SILENCE_FRACTION * len(windows))
    keep = np.argsort(rms)[n_silence:]
    return [(log_mel(windows[i]), label) for i in keep]


class AudioNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, len(CLASSES)),
        )

    def forward(self, x):
        return self.net(x)


def to_tensor(items):
    x = torch.tensor(np.stack([m for m, _ in items]))[:, None, :, :]
    y = torch.tensor([label for _, label in items])
    return x, y


@torch.no_grad()
def evaluate(model, x, y) -> tuple[float, list[float]]:
    """Devuelve (exactitud total, recall de cada clase)."""
    model.eval()
    pred = model(x).argmax(dim=1)
    overall = (pred == y).float().mean().item()
    recalls = []
    for c in range(len(CLASSES)):
        mask = y == c
        recalls.append((pred[mask] == c).float().mean().item() if mask.any() else 0.0)
    return overall, recalls


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena el detector de audio: dron o sin dron.")
    parser.add_argument("carpetas", nargs="+", help="una o más carpetas con los .wav")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    files = []
    for carpeta in args.carpetas:
        files += sorted(Path(carpeta).glob("*.wav"))
    # Ignora copias con doble punto, como 'nombre..wav'.
    files = [f for f in files if ".." not in f.name]

    labeled = [(f, label_from_name(f)) for f in files]
    unknown = [f.name for f, label in labeled if label is None]
    if unknown:
        raise SystemExit(f"Estos archivos no dicen 'quad', 'hexa' ni 'no_drone' en el nombre: {unknown}")
    by_class = {c: [f for f, label in labeled if label == c] for c in range(len(CLASSES))}
    for c, name in enumerate(CLASSES):
        if len(by_class[c]) < 2:
            raise SystemExit(f"Necesito al menos 2 audios de '{name}'. Encontré {len(by_class[c])}.")

    # Separamos por archivo (no por ventana) para que el mismo audio no esté en train y val.
    val_files = [f for c in range(len(CLASSES)) for f in by_class[c][::3]]
    val_set = set(val_files)
    train_files = [f for f in files if f not in val_set]
    for c, name in enumerate(CLASSES):
        print(f"{name}: {len(by_class[c])} archivos")
    print(f"Entrenamiento: {len(train_files)} archivos. Validación: {len(val_files)} archivos.")

    train_items, val_items = [], []
    for f in train_files:
        train_items += file_examples(f, label_from_name(f))
    for f in val_files:
        val_items += file_examples(f, label_from_name(f))
    if not train_items or not val_items:
        raise SystemExit("No se generaron ejemplos. Revisa que los audios duren más de 20 segundos.")

    x_train, y_train = to_tensor(train_items)
    x_val, y_val = to_tensor(val_items)
    for c, name in enumerate(CLASSES):
        if not (y_train == c).any() or not (y_val == c).any():
            raise SystemExit(f"La clase '{name}' no aparece en train y en validación. Agrega más audios.")
    for c, name in enumerate(CLASSES):
        print(f"Ventanas {name}: train {int((y_train == c).sum())}, val {int((y_val == c).sum())}")

    # Pesos por clase: evita que la clase con más audios domine el aprendizaje.
    counts = torch.bincount(y_train, minlength=len(CLASSES)).float()
    class_weights = counts.sum() / (len(CLASSES) * counts.clamp(min=1))

    torch.manual_seed(42)
    random.seed(42)
    model = AudioNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(y_train))
        total = 0.0
        for i in range(0, len(perm), 32):
            idx = perm[i:i + 32]
            loss = loss_fn(model(x_train[idx]), y_train[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        overall, recalls = evaluate(model, x_val, y_val)
        # Se guarda según la exactitud balanceada, para no premiar predecir solo la clase mayoritaria.
        balanced = sum(recalls) / len(recalls)
        detalle = ", ".join(f"{name} {r:.3f}" for name, r in zip(CLASSES, recalls))
        print(
            f"época {epoch}: pérdida {total / len(y_train):.3f}, exactitud {overall:.3f}, "
            f"{detalle}, balanceada {balanced:.3f}"
        )
        if balanced > best:
            best = balanced
            torch.save(
                {"state_dict": model.state_dict(), "sr": SR, "win_s": WIN_S, "classes": CLASSES},
                WEIGHTS_OUT,
            )
            print(f"  mejor modelo guardado en {WEIGHTS_OUT}")

    print(f"Mejor exactitud balanceada de validación: {best:.3f}")


if __name__ == "__main__":
    main()