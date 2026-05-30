import json
import os
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from flask import (Flask, render_template, request, jsonify,
                   Response, send_file, abort)
from flask.json.provider import DefaultJSONProvider
from sqlalchemy import func
import numpy as np

from config import Config
from extensions import db
from models import FaceLog
from utils.face_analyzer import (detect_faces_dnn, analyze_face,
                                  draw_face_box, frame_to_jpeg,
                                  detect_hands, draw_hands)
from utils.export import export_to_excel, export_to_pdf


# ── Custom JSON provider: handles numpy int64/float32 etc. ────────────────────
class NumpyJSONProvider(DefaultJSONProvider):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


app = Flask(__name__)
app.json_provider_class = NumpyJSONProvider
app.json = NumpyJSONProvider(app)
app.config.from_object(Config)
db.init_app(app)

with app.app_context():
    db.create_all()
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ── Webcam stream state ────────────────────────────────────────────────────────
_cam_lock = threading.Lock()
_cam = None          # cv2.VideoCapture
_cam_active = False
_last_faces = []     # cached analysis results for the current frame


def _webcam_generator():
    """MJPEG generator that yields annotated frames from webcam."""
    import cv2
    global _cam, _cam_active, _last_faces

    frame_idx    = 0
    analyze_every = app.config['WEBCAM_ANALYZE_EVERY']
    _last_hands: list = []   # cached hand results between analysis frames

    while True:
        with _cam_lock:
            if not _cam_active or _cam is None:
                break
            ok, frame = _cam.read()

        if not ok:
            time.sleep(0.05)
            continue

        frame_idx += 1
        boxes = detect_faces_dnn(frame)

        if frame_idx % analyze_every == 0:
            # ── Face analysis ──────────────────────────────────────────────
            results = []
            for (x, y, w, h) in boxes:
                face_crop = frame[y:y+h, x:x+w]
                if face_crop.size == 0:
                    continue
                data = analyze_face(face_crop)
                results.append({'box': (x, y, w, h), 'data': data})
            _last_faces = results

            # ── Hand detection ─────────────────────────────────────────────
            _last_hands = detect_hands(frame)

            # ── Save faces to DB ───────────────────────────────────────────
            if results:
                with app.app_context():
                    for r in results:
                        if r['data']:
                            log = FaceLog(
                                age=r['data']['age'],
                                gender=r['data']['gender'],
                                emotion=r['data']['emotion'],
                                mask=False,
                                source='webcam',
                            )
                            db.session.add(log)
                    db.session.commit()

        # ── Draw face boxes from cache ─────────────────────────────────────
        colors_cycle = [
            (0, 255, 100), (100, 200, 255), (255, 180, 0),
            (200, 100, 255), (0, 200, 200),
        ]
        for i, r in enumerate(_last_faces):
            x, y, w, h = r['box']
            draw_face_box(frame, x, y, w, h, r['data'], colors_cycle[i % len(colors_cycle)])

        # ── Draw hands ─────────────────────────────────────────────────────
        draw_hands(frame, _last_hands)

        # ── Overlay counters (ASCII only → cv2.putText is fine) ───────────
        import cv2 as cv
        cv.putText(frame, f'Faces: {len(boxes)}   Hands: {len(_last_hands)}',
                   (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        jpeg = frame_to_jpeg(frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg + b'\r\n')

        time.sleep(0.03)  # ~30 fps cap


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    total = FaceLog.query.count()
    today = FaceLog.query.filter(
        FaceLog.timestamp >= datetime.now(timezone.utc).replace(hour=0, minute=0, second=0)
    ).count()
    last = FaceLog.query.order_by(FaceLog.timestamp.desc()).first()
    avg_age = db.session.query(func.avg(FaceLog.age)).scalar()
    return render_template('index.html',
                           total=total, today=today,
                           last=last,
                           avg_age=round(avg_age) if avg_age else 0)


@app.route('/webcam')
def webcam():
    return render_template('webcam.html')


@app.route('/upload-photo')
def upload_photo():
    return render_template('upload_photo.html')


@app.route('/upload-video')
def upload_video():
    return render_template('upload_video.html')


@app.route('/history')
def history():
    page = request.args.get('page', 1, type=int)
    per_page = 20
    pagination = FaceLog.query.order_by(FaceLog.timestamp.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )
    return render_template('history.html', pagination=pagination)


@app.route('/statistics')
def statistics():
    return render_template('statistics.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/settings')
def settings():
    return render_template('about.html')  # placeholder


# ── API ────────────────────────────────────────────────────────────────────────

@app.route('/api/webcam/start', methods=['POST'])
def webcam_start():
    import cv2
    global _cam, _cam_active
    with _cam_lock:
        if not _cam_active:
            _cam = cv2.VideoCapture(0)
            if not _cam.isOpened():
                return jsonify({'ok': False, 'error': 'Камера недоступна'})
            _cam_active = True
    return jsonify({'ok': True})


@app.route('/api/webcam/stop', methods=['POST'])
def webcam_stop():
    global _cam, _cam_active
    with _cam_lock:
        _cam_active = False
        if _cam:
            _cam.release()
            _cam = None
    return jsonify({'ok': True})


@app.route('/api/video-feed')
def video_feed():
    return Response(_webcam_generator(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/webcam/snapshot', methods=['POST'])
def webcam_snapshot():
    import cv2
    global _cam, _cam_active
    with _cam_lock:
        if not _cam_active or _cam is None:
            return jsonify({'ok': False, 'error': 'Камера не активна'})
        ok, frame = _cam.read()
    if not ok:
        return jsonify({'ok': False, 'error': 'Не удалось захватить кадр'})

    fname = f'snap_{uuid.uuid4().hex[:8]}.jpg'
    fpath = os.path.join(app.config['UPLOAD_FOLDER'], fname)
    cv2.imwrite(fpath, frame)
    return jsonify({'ok': True, 'image': f'/static/uploads/{fname}'})


@app.route('/api/analyze-photo', methods=['POST'])
def analyze_photo():
    import cv2

    if 'file' not in request.files:
        return jsonify({'ok': False, 'error': 'Файл не передан'})

    f = request.files['file']
    ext = f.filename.rsplit('.', 1)[-1].lower()
    if ext not in app.config['ALLOWED_IMAGES']:
        return jsonify({'ok': False, 'error': 'Неверный формат'})

    fname = f'photo_{uuid.uuid4().hex[:8]}.{ext}'
    fpath = os.path.join(app.config['UPLOAD_FOLDER'], fname)
    f.save(fpath)

    frame = cv2.imread(fpath)
    if frame is None:
        return jsonify({'ok': False, 'error': 'Не удалось прочитать изображение'})

    boxes = detect_faces_dnn(frame)
    faces_result = []

    for (x, y, w, h) in boxes:
        face_crop = frame[y:y+h, x:x+w]
        data = analyze_face(face_crop)
        if data:
            faces_result.append({
                'box': [int(x), int(y), int(w), int(h)],
                'age': int(data['age']) if data['age'] is not None else None,
                'gender': data['gender'],
                'emotion': data['emotion'],
                'mask': False,
            })
            log = FaceLog(
                age=data['age'], gender=data['gender'],
                emotion=data['emotion'], mask=False,
                source='photo', image_path=f'/static/uploads/{fname}',
            )
            db.session.add(log)

    if faces_result:
        db.session.commit()

    # ── Draw faces ──────────────────────────────────────────────────────────
    colors_cycle = [
        (0, 255, 100), (100, 200, 255), (255, 180, 0),
        (200, 100, 255), (0, 200, 200),
    ]
    for i, r in enumerate(faces_result):
        x, y, w, h = r['box']
        draw_face_box(frame, x, y, w, h, r, colors_cycle[i % len(colors_cycle)])

    # ── Detect & draw hands ─────────────────────────────────────────────────
    hands_result = detect_hands(frame)
    draw_hands(frame, hands_result)
    hands_info = [
        {'handedness': h['handedness'], 'fingers': h['fingers']}
        for h in hands_result
    ]

    annotated_name = f'annotated_{fname}'
    cv2.imwrite(os.path.join(app.config['UPLOAD_FOLDER'], annotated_name), frame)

    return jsonify({
        'ok': True,
        'faces': faces_result,
        'count': len(faces_result),
        'hands': hands_info,
        'hands_count': len(hands_info),
        'annotated': f'/static/uploads/{annotated_name}',
    })


@app.route('/api/analyze-video', methods=['POST'])
def analyze_video():
    import cv2

    if 'file' not in request.files:
        return jsonify({'ok': False, 'error': 'Файл не передан'})

    f = request.files['file']
    ext = f.filename.rsplit('.', 1)[-1].lower()
    if ext not in app.config['ALLOWED_VIDEOS']:
        return jsonify({'ok': False, 'error': 'Неверный формат видео'})

    fname = f'video_{uuid.uuid4().hex[:8]}.{ext}'
    fpath = os.path.join(app.config['UPLOAD_FOLDER'], fname)
    f.save(fpath)

    cap = cv2.VideoCapture(fpath)
    analyze_every = app.config['VIDEO_ANALYZE_EVERY']
    frame_idx = 0
    total_faces = 0
    emotions = {}
    genders = {}

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_idx % analyze_every != 0:
            continue

        boxes = detect_faces_dnn(frame)
        for (x, y, w, h) in boxes:
            face_crop = frame[y:y+h, x:x+w]
            data = analyze_face(face_crop)
            if data:
                total_faces += 1
                emo = data['emotion'] or 'Unknown'
                gen = data['gender'] or 'Unknown'
                emotions[emo] = emotions.get(emo, 0) + 1
                genders[gen] = genders.get(gen, 0) + 1
                log = FaceLog(
                    age=data['age'], gender=data['gender'],
                    emotion=data['emotion'], mask=False,
                    source='video',
                )
                db.session.add(log)

    cap.release()
    if total_faces:
        db.session.commit()

    return jsonify({
        'ok': True,
        'frames_analyzed': frame_idx // analyze_every,
        'total_detections': total_faces,
        'emotions': emotions,
        'genders': genders,
    })


@app.route('/api/faces')
def api_faces():
    limit = request.args.get('limit', 50, type=int)
    records = FaceLog.query.order_by(FaceLog.timestamp.desc()).limit(limit).all()
    return jsonify([r.to_dict() for r in records])


@app.route('/api/statistics')
def api_statistics():
    period = request.args.get('period', 'today')
    if period == 'today':
        since = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0)
    elif period == 'week':
        since = datetime.now(timezone.utc) - timedelta(days=7)
    elif period == 'month':
        since = datetime.now(timezone.utc) - timedelta(days=30)
    else:
        since = datetime(2000, 1, 1)

    base = FaceLog.query.filter(FaceLog.timestamp >= since)
    total = base.count()
    males = base.filter(FaceLog.gender == 'Мужской').count()
    females = base.filter(FaceLog.gender == 'Женский').count()
    masked = base.filter(FaceLog.mask == True).count()

    emotions_raw = db.session.query(
        FaceLog.emotion, func.count(FaceLog.emotion)
    ).filter(FaceLog.timestamp >= since).group_by(FaceLog.emotion).all()
    emotions = {e: c for e, c in emotions_raw}

    age_buckets = {'0-18': 0, '18-25': 0, '25-35': 0, '35-50': 0, '50+': 0}
    ages = db.session.query(FaceLog.age).filter(
        FaceLog.timestamp >= since, FaceLog.age != None
    ).all()
    for (a,) in ages:
        if a < 18:
            age_buckets['0-18'] += 1
        elif a < 25:
            age_buckets['18-25'] += 1
        elif a < 35:
            age_buckets['25-35'] += 1
        elif a < 50:
            age_buckets['35-50'] += 1
        else:
            age_buckets['50+'] += 1

    return jsonify({
        'total': total,
        'males': males,
        'females': females,
        'masked': masked,
        'emotions': emotions,
        'age_buckets': age_buckets,
    })


@app.route('/api/export/excel')
def export_excel():
    records = FaceLog.query.order_by(FaceLog.timestamp.desc()).all()
    buf = export_to_excel(records)
    return send_file(
        buf, as_attachment=True,
        download_name=f'facedetector_{datetime.now().strftime("%Y%m%d")}.xlsx',
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
    )


@app.route('/api/export/pdf')
def export_pdf():
    records = FaceLog.query.order_by(FaceLog.timestamp.desc()).all()
    buf = export_to_pdf(records)
    return send_file(
        buf, as_attachment=True,
        download_name=f'facedetector_{datetime.now().strftime("%Y%m%d")}.pdf',
        mimetype='application/pdf',
    )


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
