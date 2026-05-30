"""
setup_models.py — одноразовая загрузка моделей для FaceDetector.

Запуск:
    .\\venv\\Scripts\\python setup_models.py
"""
import os
import sys
import urllib.request

MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models_cv')
os.makedirs(MODELS_DIR, exist_ok=True)

MODELS = {
    # (url, min_size_bytes, description)
    'age_deploy.prototxt': (
        'https://raw.githubusercontent.com/spmallick/learnopencv/'
        'master/AgeGender/age_deploy.prototxt',
        1_000, 'Конфигурация модели возраста',
    ),
    'age_net.caffemodel': (
        'https://github.com/smahesh29/Gender-and-Age-Detection/'
        'raw/master/age_net.caffemodel',
        20_000_000, 'Модель определения возраста (~30 МБ)',
    ),
    'gender_deploy.prototxt': (
        'https://raw.githubusercontent.com/spmallick/learnopencv/'
        'master/AgeGender/gender_deploy.prototxt',
        1_000, 'Конфигурация модели пола',
    ),
    'gender_net.caffemodel': (
        'https://github.com/smahesh29/Gender-and-Age-Detection/'
        'raw/master/gender_net.caffemodel',
        20_000_000, 'Модель определения пола (~28 МБ)',
    ),
    'emotion-ferplus-8.onnx': (
        'https://github.com/onnx/models/raw/main/validated/'
        'vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx',
        10_000_000, 'Модель распознавания эмоций FER+ (~33 МБ)',
    ),
    'hand_landmarker.task': (
        'https://storage.googleapis.com/mediapipe-models/hand_landmarker/'
        'hand_landmarker/float16/latest/hand_landmarker.task',
        5_000_000, 'MediaPipe HandLandmarker float16 (~7.8 МБ)',
    ),
}

MANUAL_URLS = """
Если автозагрузка не работает, скачайте файлы вручную:

  1. age_net.caffemodel (30 МБ)
     https://github.com/smahesh29/Gender-and-Age-Detection/raw/master/age_net.caffemodel

  2. age_deploy.prototxt (1 КБ)
     https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/age_deploy.prototxt

  3. gender_net.caffemodel (28 МБ)
     https://github.com/smahesh29/Gender-and-Age-Detection/raw/master/gender_net.caffemodel

  4. gender_deploy.prototxt (1 КБ)
     https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/gender_deploy.prototxt

  5. emotion-ferplus-8.onnx (33 МБ)
     https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx

Поместите все файлы в папку:
  {}
""".format(MODELS_DIR)


def _try_download(filename, url, min_size, desc):
    path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(path) and os.path.getsize(path) >= min_size:
        print(f'  ✓ {filename} уже загружен')
        return True

    print(f'  Загрузка {filename} ({desc})...')
    try:
        req = urllib.request.Request(
            url,
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'},
        )
        with urllib.request.urlopen(req, timeout=300) as resp, \
                open(path, 'wb') as f:
            total = 0
            while True:
                chunk = resp.read(1024 * 256)  # 256 KB chunks
                if not chunk:
                    break
                f.write(chunk)
                total += len(chunk)
                mb = total / 1_048_576
                print(f'\r    {mb:.1f} МБ', end='', flush=True)
            print()

        actual = os.path.getsize(path)
        if actual >= min_size:
            print(f'  ✓ {filename} ({actual // 1_048_576} МБ)')
            return True

        print(f'  ✗ {filename}: файл слишком маленький ({actual} байт)')
        os.remove(path)
        return False

    except Exception as exc:
        print(f'  ✗ {filename}: {exc}')
        if os.path.exists(path):
            os.remove(path)
        return False


def main():
    print('=' * 60)
    print('FaceDetector — загрузка моделей')
    print('=' * 60)
    print(f'Папка: {MODELS_DIR}\n')

    failed = []
    for filename, (url, min_size, desc) in MODELS.items():
        ok = _try_download(filename, url, min_size, desc)
        if not ok:
            failed.append(filename)

    print()
    if not failed:
        print('Все модели загружены успешно!')
        print('Запустите:  .\\venv\\Scripts\\python app.py')
    else:
        print(f'Не удалось загрузить: {", ".join(failed)}')
        print(MANUAL_URLS)
        sys.exit(1)


if __name__ == '__main__':
    main()
