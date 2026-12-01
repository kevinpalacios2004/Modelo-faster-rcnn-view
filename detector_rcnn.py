import math
import sys
import threading
import time
from datetime import datetime
from fractions import Fraction

import cv2
import numpy as np
import torch
from scipy.signal import resample_poly

from entrenar_audio_detector import CLASSES, SR, WIN_S, AudioNet, log_mel
from entrenar_audio_detector import WEIGHTS_OUT as AUDIO_WEIGHTS
from entrenar_video_detector import WEIGHTS_OUT, build_model

# ---------- Cámara: Faster R-CNN ----------
CONF = 0.8                   # confianza mínima para contar una detección (0.7 marcaba caras, 0.9 no veía el dron)
DRONE_SIZE_M = 0.45          # ancho aproximado del dron, en metros
CAMERA_FOV_DEG = 60          # campo de visión horizontal aproximado de la webcam
VISION_PRINT_EVERY_S = 2.0   # imprime como máximo una vez cada 2 segundos

# ---------- Micrófono ----------
AUDIO_ENABLED = True
AUDIO_DEVICE = 24            # micrófono del audífono (Realtek HD Audio Mic Array input); cambia si el número cambia
AUDIO_DEVICE_SR = 48000      # frecuencia a la que graba ese micrófono
AUDIO_DRON_MIN = 0.8         # avisa de dron si la probabilidad de "dron" llega a este valor
AUDIO_RMS_MIN = 0.001        # ventanas más silenciosas que esto se ignoran (silencio)


def distancia_m(box_width_px: float, frame_width_px: int) -> float:
    """Distancia aproximada al dron, según qué tan ancho se ve en la imagen."""
    focal_px = frame_width_px / (2 * math.tan(math.radians(CAMERA_FOV_DEG) / 2))
    return DRONE_SIZE_M * focal_px / max(box_width_px, 1.0)


def load_model():
    if not WEIGHTS_OUT.is_file():
        raise SystemExit(f"No encuentro los pesos de Faster R-CNN: {WEIGHTS_OUT}")
    model = build_model(weights=False)
    model.load_state_dict(torch.load(WEIGHTS_OUT, map_location="cpu"))
    model.eval()
    return model


@torch.no_grad()
def detect(model, frame_bgr):
    """Devuelve las cajas y confianzas de la imagen."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    out = model([tensor])[0]
    return out["boxes"].tolist(), out["scores"].tolist()


def load_audio_model():
    if not AUDIO_WEIGHTS.is_file():
        print(f"No encuentro el modelo de audio: {AUDIO_WEIGHTS}. Sigo solo con la cámara.")
        return None
    checkpoint = torch.load(AUDIO_WEIGHTS, map_location="cpu")
    if checkpoint.get("classes") != CLASSES:
        print("El modelo de audio tiene otras clases. Sigo solo con la cámara.")
        return None
    net = AudioNet()
    net.load_state_dict(checkpoint["state_dict"])
    net.eval()
    return net


@torch.no_grad()
def classify_probs_from_audio(net, window: np.ndarray) -> tuple[float, float]:
    """Devuelve (p_dron, p_ninguno) para una ventana de audio a 16 kHz."""
    x = torch.tensor(log_mel(window))[None, None, :, :]
    p_dron, p_ninguno = torch.softmax(net(x), dim=1)[0].tolist()
    return p_dron, p_ninguno


def audio_loop(net, stop_event: threading.Event) -> None:
    """Escucha el micrófono del audífono e imprime la hora si oye un dron."""
    try:
        import sounddevice as sd
    except ImportError:
        print("Para escuchar el micrófono instala: pip install sounddevice. Sigo solo con la cámara.")
        return
    canales = min(sd.query_devices(AUDIO_DEVICE)["max_input_channels"], 2)
    n = int(WIN_S * AUDIO_DEVICE_SR)
    ratio = Fraction(SR, AUDIO_DEVICE_SR)   # 16000 / 48000 = 1/3
    while not stop_event.is_set():
        audio = sd.rec(n, samplerate=AUDIO_DEVICE_SR, channels=canales, device=AUDIO_DEVICE, dtype="float32")
        sd.wait()
        mono = audio.mean(axis=1)
        x = resample_poly(mono, ratio.numerator, ratio.denominator).astype(np.float32)
        if float(np.sqrt(np.mean(x ** 2))) < AUDIO_RMS_MIN:
            continue
        p_dron, _ = classify_probs_from_audio(net, x)
        if p_dron >= AUDIO_DRON_MIN:
            hora = datetime.now().strftime("%H:%M:%S")
            print(f"[{hora}] Dron detectado por audio (p_dron={p_dron:.2f})", flush=True)


def main() -> None:
    stop_event = threading.Event()
    if AUDIO_ENABLED:
        audio_net = load_audio_model()
        if audio_net is not None:
            threading.Thread(target=audio_loop, args=(audio_net, stop_event), daemon=True).start()
            print("Audio activo: se mostrará la hora cuando oiga un dron.", flush=True)

    model = load_model()
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(0, backend)
    if not cap.isOpened():
        stop_event.set()
        raise SystemExit("No se pudo abrir la cámara. Cierra otras apps que la estén usando.")

    last_print = 0.0
    try:
        for _ in range(15):
            cap.read()
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            boxes, scores = detect(model, frame)
            mejor = None
            for box, score in zip(boxes, scores):
                if score >= CONF and (mejor is None or score > mejor[1]):
                    mejor = (box, score)

            if mejor is not None:
                (x1, y1, x2, y2), confianza = mejor
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                dist = distancia_m(x2 - x1, frame.shape[1])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, f"dron {confianza:.2f}  {dist:.1f} m", (x1, max(y1 - 8, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                ahora = time.monotonic()
                if ahora - last_print >= VISION_PRINT_EVERY_S:
                    last_print = ahora
                    hora = datetime.now().strftime("%H:%M")
                    print(
                        f"[{hora}] Se detectó un dron (confianza {confianza:.2f}), "
                        f"distancia aprox. {dist:.1f} m",
                        flush=True,
                    )

            cv2.imshow("Detector Faster R-CNN (Q para salir)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        stop_event.set()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()