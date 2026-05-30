from datetime import datetime
from extensions import db


class FaceLog(db.Model):
    __tablename__ = 'face_logs'

    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    age = db.Column(db.Integer, nullable=True)
    gender = db.Column(db.String(20), nullable=True)
    emotion = db.Column(db.String(30), nullable=True)
    mask = db.Column(db.Boolean, default=False)
    source = db.Column(db.String(20), default='webcam')  # webcam | photo | video
    image_path = db.Column(db.String(255), nullable=True)

    def to_dict(self):
        return {
            'id': self.id,
            'time': self.timestamp.strftime('%H:%M:%S'),
            'date': self.timestamp.strftime('%d.%m.%Y'),
            'age': self.age,
            'gender': self.gender,
            'emotion': self.emotion,
            'mask': 'Да' if self.mask else 'Нет',
            'source': self.source,
            'image_path': self.image_path,
        }
