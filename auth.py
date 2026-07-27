from flask import Blueprint, render_template, redirect, url_for, flash, request, current_app, session
from flask_login import login_user, logout_user, login_required, current_user
from models_db import db, User
from authlib.integrations.flask_client import OAuth
from urllib.parse import urlparse

auth_bp = Blueprint('auth', __name__)
oauth = OAuth()

# Google OAuth setup function to be called from app.py
def setup_oauth(app):
    oauth.init_app(app)
    oauth.register(
        name='google',
        client_id=app.config.get('GOOGLE_CLIENT_ID'),
        client_secret=app.config.get('GOOGLE_CLIENT_SECRET'),
        server_metadata_url='https://accounts.google.com/.well-known/openid-configuration',
        client_kwargs={
            'scope': 'openid email profile'
        }
    )

@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('home'))

    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        remember = True if request.form.get('remember') else False

        user = User.query.filter_by(email=email).first()

        if not user or not user.check_password(password):
            flash('Please check your login details and try again.', 'danger')
            return redirect(url_for('auth.login'))

        login_user(user, remember=remember)
        
        # Handle next parameter for redirecting back to intended page
        next_page = request.args.get('next')
        if not next_page or urlparse(next_page).netloc != '':
            next_page = url_for('home')
            
        # If they came from image analysis and weren't logged in, redirect them back there
        if next_page == url_for('image_analysis'):
            return redirect(url_for('image_analysis'))
            
        return redirect(url_for('dashboard.index'))

    return render_template('login.html')

@auth_bp.route('/signup', methods=['GET', 'POST'])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for('home'))

    if request.method == 'POST':
        email = request.form.get('email')
        username = request.form.get('username')
        password = request.form.get('password')

        user = User.query.filter_by(email=email).first()

        if user:
            flash('Email address already exists. Please login.', 'danger')
            return redirect(url_for('auth.signup'))

        new_user = User(email=email, username=username)
        new_user.set_password(password)

        db.session.add(new_user)
        db.session.commit()

        login_user(new_user)
        flash('Account created successfully!', 'success')
        
        next_page = request.args.get('next')
        if next_page and urlparse(next_page).netloc == '':
            return redirect(next_page)
            
        return redirect(url_for('dashboard.index'))

    return render_template('signup.html')

@auth_bp.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('home'))

# --- Password Reset ---

@auth_bp.route('/forgot-password', methods=['GET', 'POST'])
def forgot_password():
    if current_user.is_authenticated:
        return redirect(url_for('home'))

    if request.method == 'POST':
        email = request.form.get('email')
        user = User.query.filter_by(email=email).first()
        
        if user:
            token = user.get_reset_token()
            reset_url = url_for('auth.reset_password', token=token, _external=True)
            # In a real app, send an email here. For demo, we flash the URL.
            flash(f'Reset link generated! <a href="{reset_url}">Click here to reset your password</a>', 'info')
        else:
            # Prevent user enumeration by showing generic message
            flash('If an account with that email exists, a reset link has been generated.', 'info')
            
    return render_template('forgot_password.html')

@auth_bp.route('/reset-password/<token>', methods=['GET', 'POST'])
def reset_password(token):
    if current_user.is_authenticated:
        return redirect(url_for('home'))

    user = User.verify_reset_token(token)
    if not user:
        flash('That is an invalid or expired token', 'warning')
        return redirect(url_for('auth.forgot_password'))

    if request.method == 'POST':
        password = request.form.get('password')
        user.set_password(password)
        db.session.commit()
        flash('Your password has been updated! You are now able to log in', 'success')
        return redirect(url_for('auth.login'))

    return render_template('reset_password.html')

# --- Google OAuth ---

@auth_bp.route('/auth/google')
def google_auth():
    if not current_app.config.get('GOOGLE_CLIENT_ID'):
        flash('Google Sign-In is not currently configured.', 'warning')
        return redirect(url_for('auth.login'))
        
    redirect_uri = url_for('auth.google_callback', _external=True)
    return oauth.google.authorize_redirect(redirect_uri)

@auth_bp.route('/auth/google/callback')
def google_callback():
    try:
        token = oauth.google.authorize_access_token()
        user_info = token.get('userinfo')
        if not user_info:
            flash('Could not fetch user information from Google.', 'danger')
            return redirect(url_for('auth.login'))
            
        email = user_info.get('email')
        name = user_info.get('name')
        google_id = user_info.get('sub') # Google user ID

        # Check if user already exists
        user = User.query.filter_by(email=email).first()

        if not user:
            # Create new user
            user = User(email=email, username=name, google_id=google_id)
            db.session.add(user)
            db.session.commit()
        elif not user.google_id:
            # Link existing account to Google
            user.google_id = google_id
            db.session.commit()

        login_user(user)
        return redirect(url_for('dashboard.index'))
        
    except Exception as e:
        current_app.logger.error(f'Google Auth Error: {e}')
        flash('Login failed. Please try again.', 'danger')
        return redirect(url_for('auth.login'))
