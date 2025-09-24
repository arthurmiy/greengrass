import os

# ======== FORÇAR CPU (antes de importar torch) ========
if os.getenv("FORCE_CPU", "1").lower() in ("1", "true", "yes"):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import json
import time
import traceback
import cv2
import torch
from ultralytics import YOLO
from imutils.video import VideoStream

# Greengrass IPC (PublishToIoTCore)
from awsiot.greengrasscoreipc.clientv2 import GreengrassCoreIPCClientV2
from awsiot.greengrasscoreipc.modelv2 import QOS

# ===== ENV =====
USE_WEBCAM = os.getenv("USE_WEBCAM", "1").lower() in ("1", "true", "yes")
WEBCAM_INDEX = int(os.getenv("WEBCAM_INDEX", "0"))
STREAM_URL = os.getenv("STREAM_URL", "rtmp://localhost:1935/voo")  # usado se USE_WEBCAM=0
MODEL_PATH = os.getenv("MODEL_PATH", "/app/pricly_pear_health3.pt")
IMG_SIZE = int(os.getenv("IMG_SIZE", "640"))
MQTT_TOPIC = os.getenv("MQTT_TOPIC", "gg/yolo/detections")
CONF_THRESH = float(os.getenv("CONF_THRESH", "0.25"))

# ===== IPC Client (Greengrass) =====
ipc_client = GreengrassCoreIPCClientV2()

def publish_detection(payload: dict):
    try:
        ipc_client.publish_to_iot_core(
            topic_name=MQTT_TOPIC,
            qos=QOS.AT_LEAST_ONCE,
            payload=json.dumps(payload).encode("utf-8"),
        )
    except Exception as e:
        print(f"[WARN] Falha ao publicar no IoT Core: {e}")

# ===== YOLO (CPU) =====
print("[INFO] carregando modelo:", MODEL_PATH)
model = YOLO(MODEL_PATH)
class_names = model.names

device = "cpu"  # força CPU
print("[INFO] usando device:", device)
model.to(device)

# ===== Vídeo =====
if USE_WEBCAM:
    print(f"[INFO] abrindo webcam: index {WEBCAM_INDEX}")
    camera = VideoStream(src=WEBCAM_INDEX).start()
    source_label = f"webcam:{WEBCAM_INDEX}"
else:
    print("[INFO] abrindo stream:", STREAM_URL)
    camera = VideoStream(STREAM_URL).start()
    source_label = STREAM_URL

time.sleep(0.8)  # pequena folga para a câmera/stream iniciar

def current_ts():
    return int(time.time() * 1000)

try:
    while True:
        frame = camera.read()
        if frame is None:
            # se webcam ainda não entregou frame, aguarde um pouco
            time.sleep(0.2)
            continue

        # Redimensiona mantendo proporção pela largura (IMG_SIZE)
        if IMG_SIZE > 0:
            h, w = frame.shape[:2]
            new_w = IMG_SIZE
            new_h = max(1, int(h * (new_w / float(w))))
            frame = cv2.resize(frame, (new_w, new_h))

        # Inferência (CPU)
        results = model(frame, imgsz=IMG_SIZE, conf=CONF_THRESH, device="cpu")

        detections = []
        if len(results) > 0 and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0].item())
                class_id = int(box.cls[0].item())
                if isinstance(class_names, dict):
                    cls_name = class_names.get(class_id, str(class_id))
                else:
                    # algumas versões retornam lista
                    cls_name = (
                        class_names[class_id] if isinstance(class_names, list) and 0 <= class_id < len(class_names)
                        else str(class_id)
                    )
                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": round(conf, 4),
                    "class_id": class_id,
                    "class_name": cls_name
                })

        payload = {
            "timestamp": current_ts(),
            "pessoas_detectadas": len(detections)
        }
        publish_detection(payload)

        # pequeno sleep para não saturar CPU/MQTT
        time.sleep(0.02)

except KeyboardInterrupt:
    print("[INFO] encerrado por teclado.")
except Exception as e:
    print("[ERROR] Loop principal:", e)
    traceback.print_exc()
finally:
    try:
        camera.stop()
    except Exception:
        pass
