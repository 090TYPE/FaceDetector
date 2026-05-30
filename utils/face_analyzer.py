import cv2
import numpy as np
from deepface import DeepFace


# Load OpenCV DNN face detector once at module level
_net = None
_proto = None
_model = None


def _get_detector():
    """Lazy-load the OpenCV DNN face detector."""
    global _net
    if _net is None:
        import urllib.request, os
        base = os.path.join(os.path.dirname(__file__), '..', 'models_cv')
        os.makedirs(base, exist_ok=True)
        proto = os.path.join(base, 'deploy.prototxt')
        caffemodel = os.path.join(base, 'res10_300x300_ssd_iter_140000.caffemodel')

        if not os.path.exists(proto):
            urllib.request.urlretrieve(
                'https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt',
                proto,
            )
        if not os.path.exists(caffemodel):
            urllib.request.urlretrieve(
                'https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel',
                caffemodel,
            )
        _net = cv2.dnn.readNetFromCaffe(proto, caffemodel)
    return _net


def detect_faces_dnn(frame):
    """Return list of (x, y, w, h) bounding boxes using DNN detector."""
    net = _get_detector()
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)), 1.0, (300, 300),
        (104.0, 177.0, 123.0),
    )
    net.setInput(blob)
    detections = net.forward()
    boxes = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            boxes.append((x1, y1, x2 - x1, y2 - y1))
    return boxes


def analyze_face(face_img):
    """
    Run DeepFace analysis on a single cropped face image.
    Returns dict with age, gender, emotion or None on failure.
    """
    try:
        result = DeepFace.analyze(
            face_img,
            actions=['age', 'gender', 'emotion'],
            enforce_detection=False,
            silent=True,
        )
        if isinstance(result, list):
            result = result[0]
        gender_raw = result.get('dominant_gender', 'Unknown')
        gender = 'Мужской' if gender_raw in ('Man', 'Male') else 'Женский'
        emotion_map = {
            'happy': 'Happy', 'sad': 'Sad', 'angry': 'Angry',
            'surprise': 'Surprise', 'fear': 'Fear',
            'disgust': 'Disgust', 'neutral': 'Neutral',
        }
        emotion_raw = result.get('dominant_emotion', 'neutral').lower()
        emotion = emotion_map.get(emotion_raw, emotion_raw.capitalize())
        return {
            'age': int(result.get('age', 0)),
            'gender': gender,
            'emotion': emotion,
        }
    except Exception:
        return None


def draw_face_box(frame, x, y, w, h, data, color=(0, 255, 100)):
    """Draw bounding box and label on frame."""
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    if data:
        lines = [
            data.get('emotion', ''),
            f"Возраст: {data.get('age', '?')}",
            f"Пол: {data.get('gender', '?')}",
            'Маска: Нет',
        ]
        for i, line in enumerate(lines):
            cv2.putText(
                frame, line,
                (x, y - 10 - i * 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
            )
    return frame


def frame_to_jpeg(frame):
    """Encode OpenCV frame to JPEG bytes."""
    _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes()
