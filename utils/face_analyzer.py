"""
Face analysis — OpenCV DNN (face detection) + Caffe/ONNX (age/gender/emotion).
No TensorFlow dependency. Compatible with Python 3.14.

Models auto-downloaded on first run into models_cv/.
If automatic download fails, run setup_models.py for manual instructions.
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

# ── Download registry (multiple mirrors per file) ──────────────────────────────
# Each entry is a list of URLs tried in order until one succeeds.
_URLS: dict[str, list[str]] = {
    # ── Face detector (ResNet SSD, reliable OpenCV mirror) ─────────────────────
    'deploy.prototxt': [
        'https://raw.githubusercontent.com/opencv/opencv/master'
        '/samples/dnn/face_detector/deploy.prototxt',
    ],
    'res10_300x300_ssd_iter_140000.caffemodel': [
        'https://github.com/opencv/opencv_3rdparty/raw/'
        'dnn_samples_face_detector_20170830/'
        'res10_300x300_ssd_iter_140000.caffemodel',
    ],

    # ── Age (Levi-Hassner 2015) ────────────────────────────────────────────────
    'age_deploy.prototxt': [
        'https://raw.githubusercontent.com/spmallick/learnopencv/'
        'master/AgeGender/age_deploy.prototxt',
        'https://raw.githubusercontent.com/smahesh29/Gender-and-Age-Detection/'
        'master/age_deploy.prototxt',
    ],
    'age_net.caffemodel': [
        # smahesh29 repo stores the file directly (no LFS)
        'https://github.com/smahesh29/Gender-and-Age-Detection/'
        'raw/master/age_net.caffemodel',
        # GitHub raw with LFS redirect
        'https://github.com/spmallick/learnopencv/'
        'raw/master/AgeGender/age_net.caffemodel',
    ],

    # ── Gender (Levi-Hassner 2015) ────────────────────────────────────────────
    'gender_deploy.prototxt': [
        'https://raw.githubusercontent.com/spmallick/learnopencv/'
        'master/AgeGender/gender_deploy.prototxt',
        'https://raw.githubusercontent.com/smahesh29/Gender-and-Age-Detection/'
        'master/gender_deploy.prototxt',
    ],
    'gender_net.caffemodel': [
        'https://github.com/smahesh29/Gender-and-Age-Detection/'
        'raw/master/gender_net.caffemodel',
        'https://github.com/spmallick/learnopencv/'
        'raw/master/AgeGender/gender_net.caffemodel',
    ],

    # ── Emotion — FER+ ONNX (8-class) ─────────────────────────────────────────
    'emotion-ferplus-8.onnx': [
        'https://github.com/onnx/models/raw/main/validated/'
        'vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx',
        'https://media.githubusercontent.com/media/onnx/models/main/validated/'
        'vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx',
    ],
}

# Minimum acceptable file sizes (bytes) to verify a real download
_MIN_SIZE = {
    'deploy.prototxt': 1_000,
    'res10_300x300_ssd_iter_140000.caffemodel': 5_000_000,
    'age_deploy.prototxt': 1_000,
    'age_net.caffemodel': 20_000_000,
    'gender_deploy.prototxt': 1_000,
    'gender_net.caffemodel': 20_000_000,
    'emotion-ferplus-8.onnx': 10_000_000,
}


def _download(filename: str) -> str | None:
    """
    Return local path to model file; try each mirror URL until one succeeds.
    Returns None if all mirrors fail (system runs in degraded mode).
    """
    path = os.path.join(MODELS_DIR, filename)
    min_sz = _MIN_SIZE.get(filename, 1_000)

    if os.path.exists(path) and os.path.getsize(path) >= min_sz:
        return path  # already cached

    urls = _URLS.get(filename, [])
    for url in urls:
        print(f'  [FaceDetector] Загрузка {filename} ...', flush=True)
        try:
            req = urllib.request.Request(
                url,
                headers={
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)',
                    'Accept': '*/*',
                },
            )
            with urllib.request.urlopen(req, timeout=180) as resp, \
                    open(path, 'wb') as out:
                out.write(resp.read())

            if os.path.exists(path) and os.path.getsize(path) >= min_sz:
                print(f'  [FaceDetector] ✓ {filename}', flush=True)
                return path

            # File too small → pointer file / redirect failed → remove & try next
            print(f'  [FaceDetector] ✗ {filename}: слишком маленький файл '
                  f'({os.path.getsize(path)} байт), пробую следующее зеркало')
            os.remove(path)

        except Exception as exc:
            print(f'  [FaceDetector] ✗ {filename} [{url[:60]}...]: {exc}')
            if os.path.exists(path):
                os.remove(path)

    # All mirrors failed
    print(
        f'\n  [FaceDetector] ⚠ НЕ УДАЛОСЬ загрузить {filename}.\n'
        f'  Запустите: .\\venv\\Scripts\\python setup_models.py\n'
        f'  для инструкций по ручной загрузке.\n',
        flush=True,
    )
    return None


# ── Lazy-loaded networks ───────────────────────────────────────────────────────
_face_net    = None
_age_net     = None
_gender_net  = None
_emotion_ses = None
_models_ok   = {'age': None, 'gender': None, 'emotion': None}  # None=未知, True/False


def _face_net_():
    global _face_net
    if _face_net is None:
        proto = _download('deploy.prototxt')
        model = _download('res10_300x300_ssd_iter_140000.caffemodel')
        if proto and model:
            _face_net = cv2.dnn.readNetFromCaffe(proto, model)
    return _face_net


def _age_net_():
    global _age_net, _models_ok
    if _models_ok['age'] is False:
        return None
    if _age_net is None:
        proto = _download('age_deploy.prototxt')
        model = _download('age_net.caffemodel')
        if proto and model:
            _age_net = cv2.dnn.readNetFromCaffe(proto, model)
            _models_ok['age'] = True
        else:
            _models_ok['age'] = False
    return _age_net


def _gender_net_():
    global _gender_net, _models_ok
    if _models_ok['gender'] is False:
        return None
    if _gender_net is None:
        proto = _download('gender_deploy.prototxt')
        model = _download('gender_net.caffemodel')
        if proto and model:
            _gender_net = cv2.dnn.readNetFromCaffe(proto, model)
            _models_ok['gender'] = True
        else:
            _models_ok['gender'] = False
    return _gender_net


def _emotion_ses_():
    global _emotion_ses, _models_ok
    if _models_ok['emotion'] is False:
        return None
    if _emotion_ses is None:
        import onnxruntime as ort
        path = _download('emotion-ferplus-8.onnx')
        if path:
            _emotion_ses = ort.InferenceSession(
                path, providers=['CPUExecutionProvider']
            )
            _models_ok['emotion'] = True
        else:
            _models_ok['emotion'] = False
    return _emotion_ses


# ── Constants ──────────────────────────────────────────────────────────────────
_MODEL_MEAN = (78.4263377603, 87.7689143744, 114.895847746)
_AGE_MEANS  = [1, 5, 10, 18, 28, 40, 50, 70]      # midpoints of age buckets
# FER+ outputs: neutral, happiness, surprise, sadness, anger, disgust, fear, contempt
_FER_LABELS = ['Neutral', 'Happy', 'Surprise', 'Sad', 'Angry', 'Disgust', 'Fear', 'Neutral']


# ── Public API ─────────────────────────────────────────────────────────────────

def detect_faces_dnn(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Return list of (x, y, w, h) bounding boxes (confidence > 0.5)."""
    net = _face_net_()
    if net is None:
        return []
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


def _predict_age(face_img: np.ndarray) -> int | None:
    net = _age_net_()
    if net is None:
        return None
    net.setInput(_blob227(face_img))
    preds = net.forward()[0]
    return int(_AGE_MEANS[int(preds.argmax())])


def _predict_gender(face_img: np.ndarray) -> str | None:
    net = _gender_net_()
    if net is None:
        return None
    net.setInput(_blob227(face_img))
    preds = net.forward()[0]
    return 'Мужской' if int(preds.argmax()) == 0 else 'Женский'


def _predict_emotion(face_img: np.ndarray) -> str | None:
    sess = _emotion_ses_()
    if sess is None:
        return None
    gray    = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64)).astype(np.float32)
    blob    = resized.reshape(1, 1, 64, 64)
    name    = sess.get_inputs()[0].name
    preds   = sess.run(None, {name: blob})[0]
    idx     = int(preds[0].argmax())
    return _FER_LABELS[min(idx, len(_FER_LABELS) - 1)]


def analyze_face(face_img: np.ndarray) -> dict | None:
    """
    Analyse a single cropped face.
    Returns {'age': int|None, 'gender': str|None, 'emotion': str|None}
    or None if the crop is invalid.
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


# ── Pillow font (loaded once) ──────────────────────────────────────────────────
_pil_font = None
_pil_font_sm = None

def _get_pil_font(size: int = 16):
    """Load a Cyrillic-capable font from Windows fonts folder."""
    global _pil_font, _pil_font_sm
    from PIL import ImageFont
    candidates = [
        'C:/Windows/Fonts/arial.ttf',
        'C:/Windows/Fonts/calibri.ttf',
        'C:/Windows/Fonts/tahoma.ttf',
        'C:/Windows/Fonts/segoeui.ttf',
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw_face_box(
    frame: np.ndarray,
    x: int, y: int, w: int, h: int,
    data: dict | None,
    color: tuple = (0, 255, 100),
) -> np.ndarray:
    """
    Draw bounding box + Cyrillic labels using Pillow.
    OpenCV's cv2.putText() cannot render Cyrillic — Pillow can.
    """
    from PIL import Image, ImageDraw

    # BGR → RGB for Pillow
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)

    # Bounding box (PIL expects [x0,y0,x1,y1])
    r, g, b = color[2], color[1], color[0]   # BGR→RGB
    draw.rectangle([x, y, x + w, y + h], outline=(r, g, b), width=2)

    if data:
        font = _get_pil_font(15)
        lines = [
            data.get('emotion') or '',
            f"Возраст: {data.get('age') or '?'}",
            f"Пол: {data.get('gender') or '?'}",
            'Маска: Нет',
        ]
        line_h = 18
        for i, line in enumerate(lines):
            y_pos = y - 8 - i * line_h
            if y_pos > 2 and line:
                # Dark shadow for readability
                draw.text((x + 1, y_pos + 1), line, font=font, fill=(0, 0, 0))
                draw.text((x, y_pos), line, font=font, fill=(r, g, b))

    # RGB → BGR back to OpenCV
    result = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    frame[:] = result
    return frame


def frame_to_jpeg(frame: np.ndarray) -> bytes:
    """Encode OpenCV frame to JPEG bytes."""
    _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes()


# ══════════════════════════════════════════════════════════════════════════════
#  HAND DETECTION  (MediaPipe Tasks API — v0.10+, no mp.solutions)
# ══════════════════════════════════════════════════════════════════════════════

# Register hand_landmarker.task in the download registry
_HAND_MODEL = 'hand_landmarker.task'
_URLS[_HAND_MODEL] = [
    'https://storage.googleapis.com/mediapipe-models/hand_landmarker/'
    'hand_landmarker/float16/latest/hand_landmarker.task'
]
_MIN_SIZE[_HAND_MODEL] = 5_000_000    # float16 ~7.8 MB, float32 ~25 MB

# Skeleton connections (pairs of landmark indices)
_HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),           # Thumb
    (0,5),(5,6),(6,7),(7,8),           # Index
    (5,9),(9,10),(10,11),(11,12),      # Middle
    (9,13),(13,14),(14,15),(15,16),    # Ring
    (13,17),(17,18),(18,19),(19,20),   # Pinky
    (0,17),(5,9),(9,13),(13,17),       # Palm
]

_hl_detector = None    # mp.tasks.vision.HandLandmarker (IMAGE mode)
_hl_init_done = False  # True after first init attempt (prevents retry loops)


def _get_hand_landmarker():
    """Lazy-load HandLandmarker (downloads model on first call, no retries)."""
    global _hl_detector, _hl_init_done
    if _hl_init_done:
        return _hl_detector   # None if init failed — don't retry every frame
    _hl_init_done = True      # mark as attempted regardless of outcome

    model_path = _download(_HAND_MODEL)
    if model_path is None:
        return None
    try:
        import mediapipe as mp
        base_opts = mp.tasks.BaseOptions(model_asset_path=model_path)
        opts = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_opts,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=4,
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        _hl_detector = mp.tasks.vision.HandLandmarker.create_from_options(opts)
        print('[FaceDetector] ✓ HandLandmarker (Tasks API) готов', flush=True)
    except Exception as exc:
        print(f'[FaceDetector] HandLandmarker ошибка: {exc}', flush=True)
        _hl_detector = None
    return _hl_detector


def _count_fingers(landmarks) -> int:
    """Count raised fingers (0-5) from a list of NormalizedLandmark."""
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    count = sum(1 for t, p in zip(tips, pips) if landmarks[t].y < landmarks[p].y)
    if abs(landmarks[4].x - landmarks[3].x) > 0.04:
        count += 1
    return count


def _hl_result_to_dicts(result, h: int, w: int) -> list[dict]:
    """Convert HandLandmarker detection result → list of hand dicts."""
    if not result or not result.hand_landmarks:
        return []
    hands = []
    for i, lm_list in enumerate(result.hand_landmarks):
        xs = [lm.x * w for lm in lm_list]
        ys = [lm.y * h for lm in lm_list]
        pad = 18
        x1 = max(0, int(min(xs)) - pad)
        y1 = max(0, int(min(ys)) - pad)
        x2 = min(w, int(max(xs)) + pad)
        y2 = min(h, int(max(ys)) + pad)

        side = 'Правая'
        if result.handedness and i < len(result.handedness):
            cat = result.handedness[i][0].category_name
            side = 'Правая' if cat == 'Right' else 'Левая'

        hands.append({
            'box':          (x1, y1, x2 - x1, y2 - y1),
            'handedness':   side,
            'fingers':      _count_fingers(lm_list),
            'landmarks_px': [(int(lm.x * w), int(lm.y * h)) for lm in lm_list],
        })
    return hands


def _bgr_to_mp_image(frame: np.ndarray):
    """Convert BGR numpy frame → mediapipe.Image (SRGB)."""
    import mediapipe as mp
    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def detect_hands(frame: np.ndarray) -> list[dict]:
    """
    Detect hands in a BGR frame (webcam or photo).
    Uses MediaPipe Tasks HandLandmarker (IMAGE mode).
    Returns [] if model unavailable or no hands found.
    """
    det = _get_hand_landmarker()
    if det is None:
        return []
    try:
        h, w = frame.shape[:2]
        result = det.detect(_bgr_to_mp_image(frame))
        return _hl_result_to_dicts(result, h, w)
    except Exception as exc:
        print(f'  [detect_hands] ошибка: {exc}', flush=True)
        return []


def detect_hands_photo(frame: np.ndarray) -> list[dict]:
    """Alias for detect_hands — same model handles both photos and webcam."""
    return detect_hands(frame)


def draw_hands(frame: np.ndarray, hands: list[dict]) -> np.ndarray:
    """
    Draw hand skeleton (pixel coordinates), bounding boxes, Cyrillic labels.
    landmarks_px: list of (x,y) pixel tuples for all 21 landmarks.
    """
    if not hands:
        return frame

    # 1. Draw skeleton with OpenCV (ASCII → cv2.line is fine)
    for hand in hands:
        pts = hand['landmarks_px']
        for (i, j) in _HAND_CONNECTIONS:
            if i < len(pts) and j < len(pts):
                cv2.line(frame, pts[i], pts[j], (150, 0, 255), 2)
        for pt in pts:
            cv2.circle(frame, pt, 4, (0, 220, 255), -1)

    # 2. Bounding boxes + Cyrillic labels via Pillow
    from PIL import Image, ImageDraw
    rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil  = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    font = _get_pil_font(15)
    R, G, B = 255, 165, 0   # orange (RGB)

    for hand in hands:
        x, y, w, h = hand['box']
        draw.rectangle([x, y, x + w, y + h], outline=(R, G, B), width=2)
        lines = [
            f"Рука: {hand['handedness']}",
            f"Пальцев: {hand['fingers']}",
        ]
        for i, line in enumerate(lines):
            y_pos = y - 8 - i * 18
            if y_pos > 2:
                draw.text((x + 1, y_pos + 1), line, font=font, fill=(0, 0, 0))
                draw.text((x, y_pos),          line, font=font, fill=(R, G, B))

    frame[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return frame
