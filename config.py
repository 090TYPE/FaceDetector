import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY', 'facedetector-secret-2024')
    SQLALCHEMY_DATABASE_URI = f'sqlite:///{os.path.join(BASE_DIR, "facedetector.db")}'
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
    MAX_CONTENT_LENGTH = 200 * 1024 * 1024  # 200 MB
    ALLOWED_IMAGES = {'png', 'jpg', 'jpeg', 'bmp', 'webp'}
    ALLOWED_VIDEOS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}
    WEBCAM_ANALYZE_EVERY = 15   # analyze every N-th frame
    VIDEO_ANALYZE_EVERY = 30    # analyze every N-th frame in uploaded video
