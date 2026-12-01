# Modelo Faster R-CNN: detector de drones con cámara y audio

Detector de drones en tiempo real usando Faster R-CNN con MobileNetV3-Large 320 FPN (torchvision) para la cámara web, con un modelo de audio opcional que escucha el micrófono. Cuando detecta un dron, muestra la hora, la confianza y una distancia aproximada.

## Qué hace

- **Cámara:** detecta drones con Faster R-CNN y dibuja la caja con la distancia aproximada.
- **Audio:** un clasificador de audio (dron o ninguno) escucha un micrófono, ignora los silencios y avisa cuando detecta un dron.
- **Salida en consola:** imprime la hora, la confianza y la distancia cada 2 segundos como máximo.

## Requisitos

- Python 3.10 o superior
- Cámara web
- Micrófono (opcional, para el audio)

Instalación:

```
pip install torch torchvision opencv-python numpy scipy soundfile sounddevice
```

## Archivos

Este repositorio incluye el código, pero no los pesos entrenados. Coloca estos archivos en la misma carpeta que `detector_rcnn.py`:

```
runs/
├── video_detector/modelo_video_drones.pth      # pesos de Faster R-CNN
└── audio_detector/modelo_audio_drones.pt       # pesos del audio (opcional)
```

Los tres archivos de código deben estar en la misma carpeta:

- `detector_rcnn.py`: programa principal (cámara y audio).
- `entrenar_video_detector.py`: define la arquitectura de Faster R-CNN y la ruta de sus pesos.
- `entrenar_audio_detector.py`: define la arquitectura del audio y su procesamiento.

## Cómo ejecutarlo

```
python detector_rcnn.py
```

Para salir de la ventana de la cámara, presiona **Q**.

## Configuración

Los valores están al inicio de `detector_rcnn.py`:

| Variable | Qué hace | Valor por defecto |
|---|---|---|
| `CONF` | Confianza mínima del detector para contar una detección | `0.8` |
| `DRONE_SIZE_M` | Ancho aproximado del dron, en metros | `0.45` |
| `CAMERA_FOV_DEG` | Campo de visión horizontal de la cámara | `60` |
| `AUDIO_ENABLED` | Activa o desactiva el audio | `True` |
| `AUDIO_DEVICE` | Número del micrófono que usa el audio | `21` |
| `AUDIO_DRON_MIN` | Probabilidad mínima de dron para avisar por audio | `0.8` |
| `AUDIO_RMS_MIN` | Energía mínima; por debajo se considera silencio | `0.001` |

El número `AUDIO_DEVICE` depende de tu equipo. Para verlo, ejecuta:

```
python -c "import sounddevice as sd; [print(i, d['name']) for i, d in enumerate(sd.query_devices()) if d['max_input_channels'] > 0]"
```

## Limitaciones

- **El umbral de `CONF` es un compromiso.** Con 0.7 el detector marcaba la cara de una persona como dron; con 0.9 dejaba de ver el dron. Con 0.8 funciona en las pruebas, pero el margen es estrecho.
- **La distancia es aproximada.** Se calcula a partir del ancho de la caja y del tamaño supuesto del dron.
- **El audio puede dar falsos positivos** si el ambiente del micrófono es muy distinto al de los audios de entrenamiento.
- **El modelo se entrenó con pocos ejemplos**, por lo que puede confundir objetos parecidos a un dron. Para mejorarlo, conviene reentrenarlo con imágenes de personas como negativos.
- El audio grabado a 48 kHz se convierte a 16 kHz antes de clasificarlo.
