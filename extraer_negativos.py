from pathlib import Path

import cv2

DATASET = Path("dataset_drones_v2")
VIDEOS = Path(r"D:\No_UAVs\No_UAVs")
CADA_S = 2.0  # un frame cada 2 segundos

videos = sorted(p for p in VIDEOS.glob("*no_drone*.mp4") if ".." not in p.name)
print(f"Videos encontrados: {len(videos)}")
for i, video in enumerate(videos):
    split = "val" if i % 2 == 1 else "train"   # separa por video, para no mezclar train y val
    img_dir = DATASET / split / "images"
    lbl_dir = DATASET / split / "labels"
    cap = cv2.VideoCapture(str(video))
    paso = max(1, int((cap.get(cv2.CAP_PROP_FPS) or 25.0) * CADA_S))
    idx = guardados = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % paso == 0:
            nombre = f"fondo_video_{video.stem}_{idx:06d}"
            cv2.imwrite(str(img_dir / f"{nombre}.jpg"), frame)
            (lbl_dir / f"{nombre}.txt").write_text("", encoding="utf-8")
            guardados += 1
        idx += 1
    cap.release()
    print(f"{video.name} -> {split}: {guardados} negativos")
