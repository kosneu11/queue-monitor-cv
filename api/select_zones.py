import cv2
import json
import os

# Путь к изображению и файлу с зонами
IMAGE_PATH = "qe.jpeg"
ZONES_PATH = "ignored_zones.json"

# Список для хранения координат зон [[x1, y1, x2, y2], ...]
zones = []
# Текущая рисуемая зона
drawing = False
ix, iy = -1, -1

def draw_rect(event, x, y, flags, param):
    global ix, iy, drawing, zones, img_display

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            img_copy = img_display.copy()
            cv2.rectangle(img_copy, (ix, iy), (x, y), (0, 0, 255), 2)
            cv2.imshow("Select Zones", img_copy)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        # Добавляем зону в список (нормализуем координаты)
        x1, y1 = min(ix, x), min(iy, y)
        x2, y2 = max(ix, x), max(iy, y)
        zones.append([x1, y1, x2, y2])
        # Рисуем финальный прямоугольник на основном холсте
        cv2.rectangle(img_display, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.imshow("Select Zones", img_display)

def main():
    global img_display, zones
    
    if not os.path.exists(IMAGE_PATH):
        print(f"Ошибка: Файл {IMAGE_PATH} не найден!")
        return

    # Загружаем изображение
    img = cv2.imread(IMAGE_PATH)
    if img is None:
        print("Ошибка при загрузке изображения!")
        return
        
    img_display = img.copy()
    
    # Пытаемся загрузить существующие зоны
    if os.path.exists(ZONES_PATH):
        try:
            with open(ZONES_PATH, "r") as f:
                zones = json.load(f)
            for z in zones:
                cv2.rectangle(img_display, (z[0], z[1]), (z[2], z[3]), (0, 255, 0), 2)
            print(f"Загружено {len(zones)} существующих зон.")
        except Exception as e:
            print(f"Не удалось загрузить существующие зоны: {e}")

    cv2.namedWindow("Select Zones")
    cv2.setMouseCallback("Select Zones", draw_rect)

    print("\nИнструкция:")
    print("- Рисуйте прямоугольники мышкой (ЛКМ)")
    print("- 's' — Сохранить зоны в JSON и выйти")
    print("- 'c' — Очистить все зоны")
    print("- 'q' — Выйти без сохранения")

    while True:
        cv2.imshow("Select Zones", img_display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('s'):
            with open(ZONES_PATH, "w") as f:
                json.dump(zones, f)
            print(f"Зоны сохранены в {ZONES_PATH}")
            break
        elif key == ord('c'):
            zones = []
            img_display = img.copy()
            print("Зоны очищены")
        elif key == ord('q'):
            print("Выход без сохранения")
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
