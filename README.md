# 🧠 FaceDetector AI

> Система компьютерного зрения для анализа лиц и рук в реальном времени.  
> Дипломный проект · 09.02.07 «Информационные системы и программирование»

![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python)
![Flask](https://img.shields.io/badge/Flask-3.1-black?logo=flask)
![OpenCV](https://img.shields.io/badge/OpenCV-4.13-green?logo=opencv)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)
[![CI](https://github.com/090TYPE/FaceDetector/actions/workflows/ci.yml/badge.svg)](https://github.com/090TYPE/FaceDetector/actions/workflows/ci.yml)

---

## 📷 Скриншот

<p align="center">
  <img src="screenshots/dashboard.png" width="900" alt="Главная панель FaceDetector — сводка распознаваний, быстрый старт и таблица последних детекций (возраст, пол, эмоция, маска)"/>
</p>

<p align="center"><sub>Панель управления: сводка, быстрый доступ к режимам и лог последних распознаваний. Данные демонстрационные.</sub></p>

---

## 📸 Возможности

| Функция | Описание |
|---|---|
| **Детекция лиц** | OpenCV DNN (ResNet SSD) — несколько лиц одновременно |
| **Возраст** | Модель Levi-Hassner, диапазон 8 классов |
| **Пол** | Определение Мужской / Женский |
| **Эмоции** | FER+ ONNX — 7 классов: Happy, Sad, Angry, Surprise, Fear, Disgust, Neutral |
| **Детекция рук** | MediaPipe HandLandmarker — 21 точка, до 4 рук |
| **Лево / Право** | Автоопределение руки |
| **Пальцы** | Подсчёт поднятых пальцев (0–5) |
| **Веб-камера** | MJPEG-стрим в реальном времени |
| **Анализ фото** | Загрузка и анализ изображений (drag & drop) |
| **Анализ видео** | Покадровый анализ видеофайлов |
| **История** | SQLite — все распознавания с пагинацией |
| **Статистика** | Chart.js графики: эмоции, возраст, пол |
| **Экспорт** | PDF (ReportLab) и Excel (OpenPyXL) |

---

## 🖥️ Интерфейс

```
┌─────────────────────────────────────────────────────┐
│  🧠 FaceDetector                           Admin    │
├──────────┬──────────────────────────────────────────┤
│ Главная  │   Веб-камера          Информация о лице  │
│ Веб-камера│  ┌──────────────┐   Эмоция: Happy 96%  │
│ Загр.фото│  │  Faces: 2    │   Возраст: 21         │
│ Загр.видео│  │  Hands: 1    │   Пол: Мужской        │
│ История  │  │ [■ видео   ] │   Маска: Нет          │
│ Статистика│  └──────────────┘                       │
│ О проекте │  [Стоп] [Фото] [Запись]                  │
└──────────┴──────────────────────────────────────────┘
```

---

## 🏗️ Архитектура

```
Камера / Фото / Видео
        │
        ▼
   OpenCV DNN ──── Детекция лиц (ResNet SSD)
        │
        ├── Age Net (Caffe) ────── Возраст
        ├── Gender Net (Caffe) ─── Пол
        ├── FER+ ONNX ──────────── Эмоции
        │
   MediaPipe ───── Детекция рук (HandLandmarker)
        │
        ▼
    Flask API
        │
    SQLite DB
        │
    Web UI (HTML / CSS / JS / Chart.js)
```

---

## 🛠️ Стек технологий

### Backend
- **Python 3.14** — основной язык
- **Flask 3.1** — веб-сервер, REST API, MJPEG-стрим
- **SQLAlchemy + SQLite** — хранение истории распознаваний
- **OpenCV 4.13** — захват видео, детекция лиц, отрисовка
- **ONNX Runtime 1.26** — инференс модели эмоций (FER+)
- **MediaPipe 0.10** — детекция и трекинг рук (HandLandmarker)
- **Pillow** — рендеринг кириллического текста на кадрах
- **ReportLab** — экспорт PDF
- **OpenPyXL** — экспорт Excel

### Frontend
- **HTML5 / CSS3 / JavaScript** — без фреймворков
- **Chart.js** — интерактивные графики статистики
- Тёмная тема `#0B1120` / акцент `#6366F1`

### Модели CV
| Модель | Размер | Задача |
|---|---|---|
| `res10_300x300_ssd_iter_140000.caffemodel` | ~10 МБ | Детекция лиц |
| `age_net.caffemodel` | ~43 МБ | Определение возраста |
| `gender_net.caffemodel` | ~43 МБ | Определение пола |
| `emotion-ferplus-8.onnx` | ~33 МБ | Распознавание эмоций |
| `hand_landmarker.task` | ~7.8 МБ | Детекция рук (MediaPipe) |

---

## 🚀 Быстрый старт

### Требования
- Python 3.10+ (протестировано на 3.14)
- Веб-камера (для live-режима)
- Windows 10/11

### Установка

```bash
# 1. Клонировать репозиторий
git clone https://github.com/090TYPE/FaceDetector.git
cd FaceDetector

# 2. Создать виртуальное окружение
python -m venv venv
venv\Scripts\activate

# 3. Установить зависимости
pip install -r requirements.txt

# 4. Загрузить модели CV (~137 МБ, один раз)
python setup_models.py

# 5. Запустить сервер
python app.py
```

Открыть в браузере: **http://localhost:5000**

### Быстрый запуск (Windows)
Двойной клик на `run.bat` — всё сделает автоматически.

---

## 📁 Структура проекта

```
FaceDetector/
├── app.py                  # Flask-сервер, все маршруты и API
├── config.py               # Конфигурация приложения
├── extensions.py           # SQLAlchemy instance
├── models.py               # Модель БД FaceLog
├── requirements.txt        # Python-зависимости
├── setup_models.py         # Загрузка CV-моделей
├── run.bat                 # Скрипт быстрого запуска
│
├── utils/
│   ├── face_analyzer.py    # Детекция лиц + рук, анализ
│   └── export.py           # PDF и Excel экспорт
│
├── templates/
│   ├── base.html           # Базовый шаблон (сайдбар)
│   ├── index.html          # Главная / дашборд
│   ├── webcam.html         # Веб-камера (MJPEG стрим)
│   ├── upload_photo.html   # Загрузка и анализ фото
│   ├── upload_video.html   # Загрузка и анализ видео
│   ├── history.html        # История с пагинацией
│   ├── statistics.html     # Статистика и графики
│   └── about.html          # О проекте
│
├── static/
│   ├── css/style.css       # Тёмная тема
│   ├── js/main.js          # Вспомогательный JS
│   └── uploads/            # Загруженные файлы
│
└── models_cv/              # CV-модели (создаётся setup_models.py)
```

---

## 🌐 API Endpoints

| Метод | URL | Описание |
|---|---|---|
| `GET` | `/` | Главная страница |
| `GET` | `/webcam` | Страница веб-камеры |
| `GET` | `/api/video-feed` | MJPEG-стрим |
| `POST` | `/api/webcam/start` | Запуск камеры |
| `POST` | `/api/webcam/stop` | Остановка камеры |
| `POST` | `/api/webcam/snapshot` | Сделать снимок |
| `POST` | `/api/analyze-photo` | Анализ фото |
| `POST` | `/api/analyze-video` | Анализ видео |
| `GET` | `/api/faces` | История (JSON) |
| `GET` | `/api/statistics` | Статистика (JSON) |
| `GET` | `/api/export/excel` | Экспорт Excel |
| `GET` | `/api/export/pdf` | Экспорт PDF |

---

## 📊 База данных

Таблица `face_logs`:

| Поле | Тип | Описание |
|---|---|---|
| `id` | INTEGER | Первичный ключ |
| `timestamp` | DATETIME | Время распознавания |
| `age` | INTEGER | Возраст |
| `gender` | TEXT | Пол |
| `emotion` | TEXT | Эмоция |
| `mask` | BOOLEAN | Маска |
| `source` | TEXT | webcam / photo / video |
| `image_path` | TEXT | Путь к сохранённому фото |

---

## 🎓 Для дипломной защиты

### Демонстрация 1 — Веб-камера
1. Открыть `/webcam`
2. Нажать «Запустить камеру»
3. Показать: детекция лица (возраст, пол, эмоция) + детекция руки (скелет, пальцев: N)

### Демонстрация 2 — Групповое фото
1. Перейти на «Загрузка фото»
2. Загрузить фото с несколькими людьми
3. Показать: обнаружено N лиц, аннотированное изображение

### Демонстрация 3 — История
1. Открыть `/history`
2. Показать список всех распознаваний
3. Скачать отчёт в Excel / PDF

### Демонстрация 4 — Статистика
1. Открыть `/statistics`
2. Переключать периоды: Сегодня / Неделя / Месяц
3. Показать графики эмоций, возраста, пола

---

## 👤 Автор

**090TYPE** · [github.com/090TYPE](https://github.com/090TYPE)

---

© 2024 FaceDetector AI · MIT License
