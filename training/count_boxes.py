import os
import glob

splits = ['train', 'valid', 'test']
total_boxes = 0
total_images = 0

for split in splits:
    # Подсчет изображений в папке images
    image_dir = os.path.join(split, 'images')
    if os.path.exists(image_dir):
        # Ищем все файлы (jpg, png, jpeg и т.д.)
        images = glob.glob(os.path.join(image_dir, '*.*')) 
        total_images += len(images)

    # Подсчет боксов (строк в txt файлах) в папке labels
    label_dir = os.path.join(split, 'labels')
    if os.path.exists(label_dir):
        label_files = glob.glob(os.path.join(label_dir, '*.txt'))
        for label_file in label_files:
            with open(label_file, 'r') as f:
                # Каждая строка в txt - это один бокс
                total_boxes += len(f.readlines())

print("=== Статистика датасета ===")
print(f"Всего изображений: {total_images}")
print(f"Всего размеченных боксов: {total_boxes}")

if total_images > 0:
    avg_boxes = total_boxes / total_images
    print(f"В среднем боксов на одно фото: {avg_boxes:.2f}")
else:
    print("Изображения не найдены. Проверьте правильность путей.")
