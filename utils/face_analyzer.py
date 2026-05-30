"""
Face analysis without TensorFlow/DeepFace.

Models used (auto-downloaded on first run):
  - Face detection : OpenCV DNN  (res10_300x300 Caffe, ~10 MB)
  - Age estimation : Levi-Hassner Caffe net (~30 MB)
  - Gender         : Levi-Hassner Caffe net (~28 MB)
  - Emotion        : FER+ ONNX model from ONNX model zoo (~33 MB)
"""

import os
import urllib.request
import urllib.error

import cv2
import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────────
MODELS_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), '..', 'models_cv')
)
os.makedirs(MODELS_DIR, exist_ok=True)

# ── Download registry ──────────────────────────────────────────────────────────
_URLS = {
    # Face detector
    'deploy.prototxt': (
        'https://raw.githubusercontent.com/opencv/opencv/master'
        '/samples/dnn/face_detector/deploy.prototxt'
    ),
    'res10_300x300_ssd_iter_140000.caffemodel': (
        'https://github.com/opencv/opencv_3rdparty/raw/'
        'dnn_samples_face_detector_20170830/'
        'res10_300x300_ssd_iter_140000.caffemodel'
    ),
    # Age (Levi-Hassner)
    'age_deploy.prototxt': (
        'https://raw.githubusercontent.com/spmallick/learnopencv/'
        'master/AgeGender/age_deploy.prototxt'
    ),
    'age_net.caffemodel': (
        'https://media.githubusercontent.com/media/spmallick/learnopencv/'
        'master/AgeGender/age_net.caffemodel'
    ),
    # Gender (Levi-Hassner)
    'gender_deploy.prototxt': (
        'https://raw.githubusercontent.com/spmallick/learnopencv/'
        'master/AgeGender/gender_deploy.prototxt'
    ),
    'gender_net.caffemodel': (
        'https://media.githubusercontent.com/media/spmallick/learnopencv/'
        'master/AgeGender/gender_net.caffemodel'
    ),
    # Emotion — FER+ ONNX (8-class)
    'emotion-ferplus-8.onnx': (
        'https://media.githubusercontent.com/media/onnx/models/'
        'main/validated/vision/body_analysis/emotion_ferplus/'
        'model/emotion-ferplus-8.onnx'
    ),
}


def _download(filename: str) -> str:
    """Return local path; download if missing or empty."""
    path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(path) and os.path.getsize(path) > 4096:
        return path
    url = _URLS[filename]
    print(f'  [FaceDetector] Загрузка {filename} ...', flush=True)
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=120) as resp, \
                open(path, 'wb') as out:
            out.write(resp.read())
        print(f'  [FaceDetector] ✓ {filename}', flush=True)
    except Exception as exc:
        print(f'  [FaceDetector] ✗ не удалось загрузить {filename}: {exc}')
        if os.path.exists(path):
            os.remove(path)
        raise
    return path


# ── Lazy-loaded networks ───────────────────────────────────────────────────────
_face_net    = None
_age_net     = None
_gender_net  = None
_emotion_ses = None   # ONNX Runtime session


def _face_net_():
    global _face_net
    if _face_net is None:
        _face_net = cv2.dnn.readNetFromCaffe(
            _download('deploy.prototxt'),
            _download('res10_300x300_ssd_iter_140000.caffemodel'),
        )
    return _face_net


def _age_net_():
    global _age_net
    if _age_net is None:
        _age_net = cv2.dnn.readNetFromCaffe(
            _download('age_deploy.prototxt'),
            _download('age_net.caffemodel'),
        )
    return _age_net


def _gender_net_():
    global _gender_net
    if _gender_net is None:
        _gender_net = cv2.dnn.readNetFromCaffe(
            _download('gender_deploy.prototxt'),
            _download('gender_net.caffemodel'),
        )
    return _gender_net


def _emotion_ses_():
    global _emotion_ses
    if _emotion_ses is None:
        import onnxruntime as ort
        path = _download('emotion-ferplus-8.onnx')
        _emotion_ses = ort.InferenceSession(
            path, providers=['CPUExecutionProvider']
        )
    return _emotion_ses


# ── Constants ──────────────────────────────────────────────────────────────────
_MODEL_MEAN = (78.4263377603, 87.7689143744, 114.895847746)

# Levi-Hassner age bucket midpoints
_AGE_MEANS = [1, 5, 10, 18, 28, 40, 50, 70]

# FER+ 8 outputs: neutral, happiness, surprise, sadness, anger, disgust, fear, contempt
_FER_LABELS = ['Neutral', 'Happy', 'Surprise', 'Sad', 'Angry', 'Disgust', 'Fear', 'Neutral']


# ── Public API ─────────────────────────────────────────────────────────────────

def detect_faces_dnn(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Return list of (x, y, w, h) bounding boxes (confidence > 0.5)."""
    net = _face_net_()
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0)
    )
    net.setInput(blob)
    dets = net.forward()
    boxes = []
    for i in range(dets.shape[2]):
        conf = float(dets[0, 0, i, 2])
        if conf < 0.5:
            continue
        box = dets[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 + 10 and y2 > y1 + 10:
            boxes.append((x1, y1, x2 - x1, y2 - y1))
    return boxes


def _blob227(face_img: np.ndarray) -> np.ndarray:
    return cv2.dnn.blobFromImage(
        face_img, 1.0, (227, 227), _MODEL_MEAN, swapRB=False
    )


def _predict_age(face_img: np.ndarray) -> int:
    net = _age_net_()
    net.setInput(_blob227(face_img))
    preds = net.forward()[0]
    return int(_AGE_MEANS[int(preds.argmax())])


def _predict_gender(face_img: np.ndarray) -> str:
    net = _gender_net_()
    net.setInput(_blob227(face_img))
    preds = net.forward()[0]
    return 'Мужской' if int(preds.argmax()) == 0 else 'Женский'


def _predict_emotion(face_img: np.ndarray) -> str:
    try:
        sess = _emotion_ses_()
        gray   = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (64, 64)).astype(np.float32)
        blob   = resized.reshape(1, 1, 64, 64)
        name   = sess.get_inputs()[0].name
        preds  = sess.run(None, {name: blob})[0]
        idx    = int(preds[0].argmax())
        return _FER_LABELS[min(idx, len(_FER_LABELS) - 1)]
    except Exception:
        return 'Neutral'


def analyze_face(face_img: np.ndarray) -> dict | None:
    """
    Analyse a single cropped face.
    Returns {'age': int, 'gender': str, 'emotion': str} or None on failure.
    """
    if face_img is None or face_img.size == 0:
        return None
    try:
        return {
            'age':     _predict_age(face_img),
            'gender':  _predict_gender(face_img),
            'emotion': _predict_emotion(face_img),
        }
    except Exception as exc:
        print(f'  [analyze_face] ошибка: {exc}')
        return None


def draw_face_box(
    frame: np.ndarray,
    x: int, y: int, w: int, h: int,
    data: dict | None,
    color: tuple = (0, 255, 100),
) -> np.ndarray:
    """Draw bounding box and analysis labels on frame."""
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    if data:
        lines = [
            data.get('emotion', ''),
            f"Возраст: {data.get('age', '?')}",
            f"Пол: {data.get('gender', '?')}",
            'Маска: Нет',
        ]
        for i, line in enumerate(lines):
            y_pos = y - 8 - i * 17
            if y_pos > 5:
                cv2.putText(
                    frame, line, (x, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
                )
    return frame


def frame_to_jpeg(frame: np.ndarray) -> bytes:
    """Encode OpenCV frame to JPEG bytes."""
    _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes()
