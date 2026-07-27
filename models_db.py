from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from itsdangerous import URLSafeTimedSerializer
import datetime
from flask import current_app
import json

db = SQLAlchemy()

class User(UserMixin, db.Model):
    __tablename__ = 'users'

    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    username = db.Column(db.String(50), nullable=False)
    password_hash = db.Column(db.String(256), nullable=True) # Nullable for OAuth users
    google_id = db.Column(db.String(100), unique=True, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.datetime.utcnow)

    # Relationships
    reports = db.relationship('Report', backref='user', lazy=True, order_by="desc(Report.created_at)")
    image_reports = db.relationship('ImageReport', backref='user', lazy=True, order_by="desc(ImageReport.created_at)")

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        if self.password_hash is None:
            return False
        return check_password_hash(self.password_hash, password)

    def get_reset_token(self):
        s = URLSafeTimedSerializer(current_app.config['SECRET_KEY'])
        return s.dumps(self.email, salt='password-reset-salt')

    @staticmethod
    def verify_reset_token(token, max_age=3600):
        s = URLSafeTimedSerializer(current_app.config['SECRET_KEY'])
        try:
            email = s.loads(token, salt='password-reset-salt', max_age=max_age)
        except:
            return None
        return User.query.filter_by(email=email).first()

class Report(db.Model):
    __tablename__ = 'reports'

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.datetime.utcnow)
    
    # Store scores
    pcos_score = db.Column(db.Float, nullable=True)
    thyroid_score = db.Column(db.Float, nullable=True)
    infertility_score = db.Column(db.Float, nullable=True)
    menopause_score = db.Column(db.Float, nullable=True)

    # Store raw input dictionary as JSON 
    input_data = db.Column(db.Text, nullable=True)

    # Store levels (Low, Moderate, High)
    pcos_level = db.Column(db.String(20), nullable=True)
    thyroid_level = db.Column(db.String(20), nullable=True)
    infertility_level = db.Column(db.String(20), nullable=True)
    menopause_level = db.Column(db.String(20), nullable=True)

    # Store factors as JSON strings to avoid creating separate tables for them
    pcos_factors = db.Column(db.Text, nullable=True)
    thyroid_factors = db.Column(db.Text, nullable=True)
    infertility_factors = db.Column(db.Text, nullable=True)
    menopause_factors = db.Column(db.Text, nullable=True)

    # Store recommendations (Option 3 enhancements)
    pcos_recommendations = db.Column(db.Text, nullable=True)
    thyroid_recommendations = db.Column(db.Text, nullable=True)
    infertility_recommendations = db.Column(db.Text, nullable=True)
    menopause_recommendations = db.Column(db.Text, nullable=True)

    def get_input_data(self):
        if self.input_data:
            try:
                return json.loads(self.input_data)
            except:
                return {}
        return {}

    def get_factors(self, disease):
        factors_str = getattr(self, f"{disease.lower()}_factors", None)
        if factors_str:
            try:
                return json.loads(factors_str)
            except:
                return []
        return []

    def get_recommendations(self, disease):
        recs_str = getattr(self, f"{disease.lower()}_recommendations", None)
        if recs_str:
            try:
                return json.loads(recs_str)
            except:
                return []
        return []

class ImageReport(db.Model):
    __tablename__ = 'image_reports'

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.datetime.utcnow)
    
    model_type = db.Column(db.String(20), nullable=False) # 'pcos' or 'thyroid'
    
    # PCOS results
    prediction = db.Column(db.String(50), nullable=True)  # NORMAL or PCOS
    confidence = db.Column(db.Float, nullable=True)
    
    # Thyroid results
    detections = db.Column(db.Text, nullable=True) # JSON string of detection dicts
    
    # Images (base64 encoded strings) - In a real prod app, store paths to S3, but base64 is fine for this standalone SQLite setup
    original_image = db.Column(db.Text, nullable=False)
    result_image = db.Column(db.Text, nullable=True)

    def get_detections(self):
        if self.detections:
            try:
                return json.loads(self.detections)
            except:
                return []
        return []
