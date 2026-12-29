import os
import sys
import asyncio
import datetime
import cv2
import numpy as np
from ultralytics import YOLO
from playwright.async_api import async_playwright
from vkbottle.bot import Bot, Message
from vkbottle import Keyboard, Text, PhotoMessageUploader
import logging

# --- Конфигурация ---
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API_DIR = os.path.join(ROOT_DIR, "api")
sys.path.insert(0, API_DIR)
from database import init_db, SessionLocal, Detection

MODEL_PATH = os.getenv("YOLO_MODEL_PATH", os.path.join(API_DIR, "yolo11x.pt"))
VK_OWNER_ID = int(os.getenv("VK_OWNER_ID", "0")) or None

# Инициализация БД
init_db()

# Камеры
CAMERAS = {
    "Зал Рафаэля": "https://www.geocam.ru/online/raphael-hall/",
    "Большой двор": "https://www.geocam.ru/online/large-yard/",
    "Новособорная пл.": "https://www.geocam.ru/online/novosobornaya-sq/",
    "Томский переулок": "https://www.geocam.ru/online/tomskiy-lane/",
    "Додо Ангарск": "https://www.geocam.ru/online/dodo-angarsk/",
    "Ремзона Купчино": "https://www.geocam.ru/online/remzona-sto-kupchino/",
}

CAMERAS_NEED_CLICK = {
    "https://www.geocam.ru/online/novosobornaya-sq/",
    "https://www.geocam.ru/online/tomskiy-lane/",
    "https://www.geocam.ru/online/dodo-angarsk/",
    "https://www.geocam.ru/online/remzona-sto-kupchino/",
}

AD_DOMAINS = [
    "doubleclick.net", "googlesyndication.com", "googletagmanager.com",
    "googletagservices.com", "adnxs.com", "amazon-adsystem.com",
    "an.yandex.ru", "mc.yandex.ru", "metrika.yandex.ru", "yabs.yandex.ru",
    "adfox.ru", "adfox.net", "begun.ru", "sape.ru",
    "adriver.ru", "rutarget.ru", "segmento.ru",
    "serving-sys.com", "adsystem.com", "advertising.com",
    "criteo.com", "criteo.net", "adsrvr.org",
    "propellerads.com", "trafficjunky.net", "exoclick.com",
]

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("VK_BOT")

class VKCameraBot:
    def __init__(self, token):
        self.bot = Bot(token=token)
        self.uploader = PhotoMessageUploader(self.bot.api)
        self.yolo = YOLO(MODEL_PATH)
        self.browser = None
        self.context = None
        self.camera_pages = {}
        self.owner_id = None
        self.user_locks = {} # {user_id: True} - блокировка на время обработки

    async def setup_browser(self):
        logger.info("Запуск браузера для камер...")
        p = await async_playwright().start()
        # Включаем headless=False, чтобы вы могли видеть процесс
        self.browser = await p.chromium.launch(headless=False)
        self.context = await self.browser.new_context(
            viewport={'width': 1280, 'height': 720},
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
        )
        
        # 1. Сначала открываем все вкладки по очереди
        for name, url in CAMERAS.items():
            logger.info(f"Открываю вкладку для камеры: {name}")
            page = await self.context.new_page()
            await self.setup_ad_blocking(page)
            try:
                # Загружаем страницу
                await page.goto(url, timeout=60000, wait_until="domcontentloaded")
                self.camera_pages[url] = page
            except Exception as e:
                logger.error(f"Ошибка при открытии {name}: {e}")

        # 2. Ждем 12 секунд, пока всё прогрузится (скрипты, плееры)
        logger.info("Все вкладки открыты. Жду 12 секунд для инициализации плееров...")
        await asyncio.sleep(12)

        # 3. Теперь делаем нажатия на тех камерах, где это нужно
        for name, url in CAMERAS.items():
            if url in CAMERAS_NEED_CLICK and url in self.camera_pages:
                logger.info(f"Выполняю нажатие на плеер: {name}")
                page = self.camera_pages[url]
                try:
                    await self._click_player(page, url)
                except Exception as e:
                    logger.error(f"Не удалось нажать на плеер {name}: {e}")

    async def setup_ad_blocking(self, page):
        async def route_handler(route):
            if any(domain in route.request.url for domain in AD_DOMAINS):
                await route.abort()
            else:
                await route.continue_()
        await page.route("**/*", route_handler)

    async def _click_player(self, page, url):
        try:
            # Клик по координатам как в оригинале или поиск видео
            video = await page.query_selector("video")
            if video:
                await video.click()
            else:
                await page.mouse.click(600, 705)
            logger.info(f"Клик по плееру: {url}")
        except Exception as e:
            logger.error(f"Ошибка клика: {e}")

    async def get_frame(self, url):
        page = self.camera_pages.get(url)
        if not page or page.is_closed():
            logger.error(f"Страница камеры {url} не найдена или закрыта")
            return None
        try:
            # Пытаемся найти видео в разных фреймах
            video = None
            for frame in page.frames:
                video = await frame.query_selector("video")
                if video:
                    logger.info(f"Найдено видео в фрейме: {frame.url}")
                    break
            
            if video:
                # Ждем немного, чтобы кадр прогрузился
                await asyncio.sleep(1)
                return await video.screenshot()
            
            logger.warning(f"Видео-тег не найден на {url}, делаем скриншот всей страницы")
            return await page.screenshot()
        except Exception as e:
            logger.error(f"Ошибка захвата кадра: {e}")
            return None

    def analyze_frame(self, frame_bytes):
        nparr = np.frombuffer(frame_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode camera frame")
        
        # Детекция: только люди (class 0), порог 0.3, imgsz 1280 для точности
        results = self.yolo(img, classes=[0], conf=0.3, imgsz=1280, verbose=False)
        person_count = len(results[0].boxes)
        
        # Расчет времени (37 сек на человека)
        total_seconds = person_count * 37
        wait_time_minutes = round(total_seconds / 60, 2)
        
        # Сохранение в БД
        db = SessionLocal()
        try:
            db_detection = Detection(
                person_count=person_count,
                wait_time_minutes=wait_time_minutes
            )
            db.add(db_detection)
            db.commit()
        except Exception as e:
            logger.error(f"Ошибка сохранения в БД: {e}")
        finally:
            db.close()
            
        # Рисуем результат на изображении
        annotated_img = results[0].plot()
        _, buffer = cv2.imencode(".jpg", annotated_img)
        return buffer.tobytes(), person_count, wait_time_minutes

    async def send_menu(self, peer_id, text="Выберите камеру:"):
        kb = Keyboard(one_time=False)
        # Добавляем кнопки в 2 колонки
        cam_names = list(CAMERAS.keys())
        for i in range(0, len(cam_names), 2):
            kb.add(Text(cam_names[i]))
            if i + 1 < len(cam_names):
                kb.add(Text(cam_names[i+1]))
            if i + 2 < len(cam_names):
                kb.row()
        
        await self.bot.api.messages.send(
            peer_id=peer_id,
            message=text,
            keyboard=kb.get_json(),
            random_id=0
        )

    async def find_owner(self):
        self.owner_id = VK_OWNER_ID
        return self.owner_id

    def run(self):
        @self.bot.on.message()
        async def handle_message(message: Message):
            user_id = message.peer_id
            text = message.text.strip()
            
            # Если пользователь уже что-то ждет, игнорируем новые нажатия
            if self.user_locks.get(user_id):
                # Можно отправить сообщение, что бот занят, но лучше просто игнорировать "флуд"
                return

            if text in CAMERAS:
                try:
                    self.user_locks[user_id] = True # Ставим блокировку
                    
                    await message.answer(f"⏳ Запрашиваю кадр с камеры: {text}...\nПожалуйста, подождите.")
                    url = CAMERAS[text]
                    frame = await self.get_frame(url)
                    
                    if frame:
                        processed_frame, count, wait_time = self.analyze_frame(frame)
                        
                        try:
                            photo = await self.uploader.upload(
                                processed_frame, 
                                file_name="screenshot.jpg"
                            )
                        except Exception as upload_error:
                            logger.error(f"Ошибка загрузки фото в VK: {upload_error}")
                            await message.answer(f"⚠️ Кадр получен, но не удалось отправить фото. Найдено людей: {count}")
                            photo = None
                        
                        msg = (
                            f"📷 Камера: {text}\n"
                            f"👥 Найдено людей: {count}\n"
                            f"⏳ Примерное время ожидания: {wait_time} мин.\n\n"
                            "Хотите посмотреть что-то еще?"
                        )
                        
                        if photo:
                            await message.answer(msg, attachment=photo)
                        else:
                            await message.answer(msg)
                            
                        await self.send_menu(user_id, "Выберите следующую камеру или просто напишите мне.")
                    else:
                        await message.answer("❌ Не удалось получить кадр с камеры. Попробуйте позже.")
                        await self.send_menu(user_id)
                
                finally:
                    # В любом случае снимаем блокировку в конце (успех или ошибка)
                    self.user_locks.pop(user_id, None)
            else:
                await self.send_menu(user_id, "Привет! Я бот для мониторинга камер. Выберите нужную локацию:")

        async def start_bot():
            # Сначала запускаем браузер
            try:
                await self.setup_browser()
                logger.info("Браузер и камеры успешно инициализированы")
            except Exception as e:
                logger.error(f"Критическая ошибка при запуске браузера: {e}")

            owner_id = await self.find_owner()
            if owner_id:
                logger.info(f"Отправляю приветствие владельцу: {owner_id}")
                try:
                    await self.send_menu(owner_id, "Бот запущен и готов к работе! Я подключился по вашему ID.")
                except Exception as e:
                    logger.error(f"Не удалось отправить сообщение владельцу: {e}")
            
            # Запускаем поллинг VK
            await self.bot.run_polling()

        # Используем встроенный LoopWrapper vkbottle для корректного запуска всего вместе
        self.bot.loop_wrapper.add_task(start_bot())
        self.bot.loop_wrapper.run()

if __name__ == "__main__":
    token = os.getenv("VK_TOKEN", "").strip()
    if not token:
        raise SystemExit("Set the VK_TOKEN environment variable before running vk_bot.py")
    bot = VKCameraBot(token)
    bot.run()
