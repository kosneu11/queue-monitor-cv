import os
from ultralytics import YOLO

def main():
    print("1. Загружаю базовую (необученную) модель YOLOv8m...")
    model = YOLO('runs/detect/queue_model/weights/best.pt')

    # Указываем путь к нашему data.yaml
    # Так как скрипт лежит в той же папке, пишем просто 'data.yaml'
    yaml_path = 'data.yaml'
    
    # Проверяем, существует ли файл, чтобы избежать ошибок
    if not os.path.exists(yaml_path):
        print(f"Ошибка: Файл {yaml_path} не найден!")
        return

    print("2. Начинаю проверку на папке 'valid'...")
    # Запускаем валидацию. 
    # Модель пройдется по картинкам из 'valid', найдет людей и сравнит с разметкой.
    metrics = model.val(
        data=yaml_path,
        split='val',   # Берем именно валидационную выборку
        conf=0.25      # Порог уверенности (стандартный)
    )

    print("\n" + "="*40)
    print("РЕЗУЛЬТАТЫ БАЗОВОЙ МОДЕЛИ (До обучения)")
    print("="*40)

    # Вытаскиваем метрики
    p = metrics.results_dict['metrics/precision(B)']
    r = metrics.results_dict['metrics/recall(B)']
    map50 = metrics.results_dict['metrics/mAP50(B)']
    
    # Считаем F1-меру по формуле
    f1 = 0
    if (p + r) > 0:
        f1 = 2 * (p * r) / (p + r)

    print(f"Precision (Точность): {p:.4f} (насколько модель не путает людей с фоном)")
    print(f"Recall (Полнота):    {r:.4f} (какую долю людей из всех модель нашла)")
    print(f"mAP50:               {map50:.4f} (средняя точность при совпадении рамок на 50%)")
    print(f"F1-score (F1-мера):  {f1:.4f} (баланс между точностью и полнотой)")
    print("="*40)
    
    print("\nГотово! Графики (в том числе график F1) сохранены в папке 'runs/detect/val'")

if __name__ == '__main__':
    main()
