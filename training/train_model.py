from ultralytics import YOLO

def main():
    # 1. Загружаем базовую модель YOLO11x (fine-tuning)
    model = YOLO('yolo11x.pt')

    print("Начинаю дообучение (Fine-tuning) на датасете очередей...")
    
    # 2. Запускаем процесс тренировки
    results = model.train(
        data='data.yaml',   # Наш файл с путями
        epochs=20,          # Количество проходов по всему датасету (20 для начала отлично)
        imgsz=640,          # Стандартный размер изображения для YOLO
        batch=8,            # Сколько картинок обрабатывать за раз (если будет ошибка памяти, поставь 4)
        plots=True,         # Сохранить красивые графики после обучения
        name='queue_model'  # Название папки с результатами
    )

    print("\nОбучение завершено!")
    print("Новая умная модель сохранена по пути: runs/detect/queue_model/weights/best.pt")

if __name__ == '__main__':
    main()
