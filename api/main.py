from fastapi import FastAPI, File, UploadFile, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import cv2
import numpy as np
import base64
import json
import os
from sqlalchemy.orm import Session

# Импортируем настройки БД из нашего нового файла
from database import init_db, get_db, Detection

# Конфигурация через переменные окружения
ZONES_PATH = os.getenv("ZONES_PATH", "ignored_zones.json")
MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "yolo11x.pt")
SECONDS_PER_PERSON = float(os.getenv("SECONDS_PER_PERSON", "37"))
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ALLOW_ORIGINS",
        "http://localhost:8000,http://127.0.0.1:8000,http://localhost:3000,null",
    ).split(",")
    if origin.strip()
]

# Инициализируем БД (создаем таблицы, если их нет)
init_db()

# --- Настройка FastAPI ---
app = FastAPI(
    title="Queue Detection System API",
    description="API для детекции очередей и расчёта времени ожидания",
    version="1.4.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Загружаем проверенную базовую модель (YOLO11x)
model = YOLO(MODEL_PATH)

@app.post("/predict", summary="Проанализировать фото очереди")
async def predict_queue(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """
    Принимает изображение, находит людей, сохраняет результат в БД и возвращает JSON.
    """
    # 1. Читаем изображение и проверяем декодирование
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file uploaded")
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file")

    # 2. Детекция: только люди (class 0), порог 0.4, высокое разрешение для точности
    results = model(img, classes=[0], conf=0.4, imgsz=1280)
    
    # Загружаем зоны, которые нужно игнорировать
    ignored_zones = []
    if os.path.exists(ZONES_PATH):
        with open(ZONES_PATH, "r") as f:
            ignored_zones = json.load(f)

    # Фильтруем детекции
    keep_indices = []
    for i, box in enumerate(results[0].boxes):
        # Координаты [x1, y1, x2, y2]
        coords = box.xyxy[0].tolist()
        cx = (coords[0] + coords[2]) / 2
        cy = (coords[1] + coords[3]) / 2
        
        # Проверяем, попадает ли центр человека в любую из игнорируемых зон
        is_ignored = False
        for z in ignored_zones:
            if z[0] <= cx <= z[2] and z[1] <= cy <= z[3]:
                is_ignored = True
                break
        
        if not is_ignored:
            keep_indices.append(i)

    # Оставляем в результатах только те боксы, которые не попали в игнор-зоны
    results[0] = results[0][keep_indices]
    person_count = len(results[0].boxes)

    # 3. Расчет времени (по умолчанию 37 сек на человека)
    total_seconds = person_count * SECONDS_PER_PERSON
    wait_time_minutes = round(total_seconds / 60, 2)

    # 4. Сохранение в БД через импортированную модель
    db_detection = Detection(
        person_count=person_count,
        wait_time_minutes=wait_time_minutes
    )
    db.add(db_detection)
    db.commit()

    # 5. Подготовка размеченного изображения (старый вид через .plot())
    annotated_img = results[0].plot()
    _, buffer = cv2.imencode('.jpg', annotated_img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')

    return {
        "person_count": person_count,
        "wait_time_minutes": wait_time_minutes,
        "image_base64": img_base64
    }

@app.get("/history", summary="Получить историю последних проверок")
async def get_history(db: Session = Depends(get_db)):
    """Возвращает последние 10 записей из базы данных"""
    return db.query(Detection).order_by(Detection.timestamp.desc()).limit(10).all()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)