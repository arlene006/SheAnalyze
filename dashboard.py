from flask import Blueprint, render_template, abort, send_file, jsonify
from flask_login import login_required, current_user
from models_db import Report, ImageReport
from pdf_generator import generate_assessment_pdf, generate_image_assessment_pdf
from recommendations import generate_image_recommendations
import json

dashboard_bp = Blueprint('dashboard', __name__, url_prefix='/dashboard')

@dashboard_bp.route('/')
@login_required
def index():
    # Get user's reports, descending order by date
    reports = Report.query.filter_by(user_id=current_user.id).order_by(Report.created_at.desc()).all()
    image_reports = ImageReport.query.filter_by(user_id=current_user.id).order_by(ImageReport.created_at.desc()).all()
    
    return render_template('dashboard.html', 
                           reports=reports, 
                           image_reports=image_reports)

@dashboard_bp.route('/report/<int:report_id>')
@login_required
def view_report(report_id):
    report = Report.query.get_or_404(report_id)
    
    # Ensure user owns this report
    if report.user_id != current_user.id:
        abort(403)
        
    # Reconstruct the 'final' dictionary structure expected by report_detail.html
    # This mirrors what was generated in app.py's /predict route
    results = {}
    
    if report.pcos_score is not None:
        results['PCOS'] = {
            'score': report.pcos_score,
            'level': report.pcos_level,
            'factors_sentence': "Key factors identified during assessment.",
            'factors': report.get_factors('pcos'),
            'desc': _get_desc(report.pcos_level),
            'recommendations': report.get_recommendations('pcos')
        }
        
    if report.thyroid_score is not None:
        results['THYROID'] = {
            'score': report.thyroid_score,
            'level': report.thyroid_level,
            'factors_sentence': "Key factors identified during assessment.",
            'factors': report.get_factors('thyroid'),
            'desc': _get_desc(report.thyroid_level),
            'recommendations': report.get_recommendations('thyroid')
        }
        
    if report.infertility_score is not None:
        results['INFERTILITY'] = {
            'score': report.infertility_score,
            'level': report.infertility_level,
            'factors_sentence': "Key factors identified during assessment.",
            'factors': report.get_factors('infertility'),
            'desc': _get_desc(report.infertility_level),
            'recommendations': report.get_recommendations('infertility')
        }
        
    if report.menopause_score is not None:
        results['MENOPAUSE'] = {
            'score': report.menopause_score,
            'level': report.menopause_level,
            'factors_sentence': "Key factors identified during assessment.",
            'factors': report.get_factors('menopause'),
            'desc': _get_desc(report.menopause_level),
            'recommendations': report.get_recommendations('menopause')
        }
        
    return render_template('report_detail.html', results=results, report_date=report.created_at, report_id=report.id)

@dashboard_bp.route('/report/<int:report_id>/pdf')
@login_required
def download_assessment_pdf(report_id):
    """
    Generate and download a clinical PDF for a specific assessment.
    """
    report = Report.query.get_or_404(report_id)
    
    if report.user_id != current_user.id:
        abort(403)
        
    pdf_buffer = generate_assessment_pdf(report, current_user)
    
    return send_file(
        pdf_buffer,
        as_attachment=True,
        download_name=f'SheAnalyze_Clinical_Report_{report.created_at.strftime("%Y%m%d")}.pdf',
        mimetype='application/pdf'
    )

@dashboard_bp.route('/image-report/<int:report_id>')
@login_required
def view_image_report(report_id):
    report = ImageReport.query.get_or_404(report_id)
    
    # Ensure user owns this report
    if report.user_id != current_user.id:
        abort(403)
        
    detections = report.get_detections()
    
    if report.model_type == 'pcos':
        recs = generate_image_recommendations('pcos', report.prediction, report.confidence)
    else:
        recs = generate_image_recommendations('thyroid', detection_count=len(detections))
        
    return render_template('image_report_detail.html', 
                           model_type=report.model_type,
                           prediction=report.prediction,
                           confidence=report.confidence,
                           detections=detections,
                           detection_count=len(detections),
                           original_image=report.original_image,
                           result_image=report.result_image,
                           report_date=report.created_at,
                           report_id=report.id,
                           recommendations=recs)

@dashboard_bp.route('/image-report/<int:report_id>/pdf')
@login_required
def download_image_assessment_pdf(report_id):
    """
    Generate and download a clinical PDF for a specific image analysis.
    """
    report = ImageReport.query.get_or_404(report_id)
    
    if report.user_id != current_user.id:
        abort(403)
        
    pdf_buffer = generate_image_assessment_pdf(report, current_user)
    
    return send_file(
        pdf_buffer,
        as_attachment=True,
        download_name=f'SheAnalyze_Image_Analysis_Report_{report.created_at.strftime("%Y%m%d")}.pdf',
        mimetype='application/pdf'
    )


# =====================================================
#  Temporal Health Tracking — Trends API
# =====================================================

CONDITIONS = ['pcos', 'thyroid', 'infertility', 'menopause']

CONDITION_DISPLAY = {
    'pcos': 'PCOS',
    'thyroid': 'Thyroid',
    'infertility': 'Infertility',
    'menopause': 'Menopause',
}

# Trackable input metrics from the assessment form
TRACKED_METRICS = ['BMI', 'Age', 'TSH', 'T3', 'T4', 'FSH', 'LH', 'Testosterone',
                   'Hemoglobin', 'Vitamin_D', 'Fasting_Glucose', 'HbA1c',
                   'Total_Cholesterol', 'Sleep_Hours', 'Water_Intake']


def _compute_alerts(reports):
    """
    Analyse a user's chronological report history and return
    deterioration alerts when risk scores are trending upwards.
    
    Alert types:
      - rising_trend  : score increased ≥10 pts from first to latest (2+ reports)
      - rapid_spike   : score jumped ≥20 pts in a single step
      - high_streak   : 2+ consecutive assessments at 'High' level
    """
    alerts = []

    for cond in CONDITIONS:
        score_attr = f'{cond}_score'
        level_attr = f'{cond}_level'
        display = CONDITION_DISPLAY[cond]

        # Collect non-null scores in chronological order
        scores = []
        levels = []
        for r in reports:
            s = getattr(r, score_attr)
            l = getattr(r, level_attr)
            if s is not None:
                scores.append(s)
                levels.append(l)

        if len(scores) < 2:
            continue

        # --- Rising trend: first → latest increase ≥10 pts ---
        delta_total = scores[-1] - scores[0]
        if delta_total >= 10:
            alerts.append({
                'type': 'rising_trend',
                'condition': display,
                'severity': 'warning',
                'icon': '⚠️',
                'message': (
                    f'{display} risk has risen by {delta_total:.1f} points '
                    f'(from {scores[0]:.1f}% to {scores[-1]:.1f}%) '
                    f'over your last {len(scores)} assessments.'
                ),
            })

        # --- Rapid spike: last step ≥20 pts ---
        delta_last = scores[-1] - scores[-2]
        if delta_last >= 20:
            alerts.append({
                'type': 'rapid_spike',
                'condition': display,
                'severity': 'danger',
                'icon': '🔴',
                'message': (
                    f'{display} risk spiked by {delta_last:.1f} points '
                    f'in your latest assessment. Please consult a healthcare professional.'
                ),
            })

        # --- High streak: 2+ consecutive "High" ---
        if len(levels) >= 2 and all(l == 'High' for l in levels[-2:]):
            streak_len = 0
            for l in reversed(levels):
                if l == 'High':
                    streak_len += 1
                else:
                    break
            alerts.append({
                'type': 'high_streak',
                'condition': display,
                'severity': 'danger' if streak_len >= 3 else 'warning',
                'icon': '🟡' if streak_len == 2 else '🔴',
                'message': (
                    f'{display} risk has remained at High level for '
                    f'{streak_len} consecutive assessments. '
                    f'Continuous monitoring and professional guidance is strongly recommended.'
                ),
            })

    return alerts


def _extract_metrics(reports):
    """
    Pull trackable numeric metrics from reports' input_data JSON.
    Returns {metric_name: [value_or_null, ...]} aligned with reports order.
    """
    metrics = {m: [] for m in TRACKED_METRICS}

    for r in reports:
        input_data = r.get_input_data()
        for m in TRACKED_METRICS:
            val = input_data.get(m)
            if val is not None:
                try:
                    val = float(val)
                    # Treat 0 as null for optional lab fields
                    if val == 0 and m not in ('Age', 'BMI', 'Sleep_Hours', 'Water_Intake'):
                        val = None
                except (ValueError, TypeError):
                    val = None
            metrics[m].append(val)

    # Filter out metrics that are entirely null
    return {k: v for k, v in metrics.items() if any(x is not None for x in v)}


@dashboard_bp.route('/api/trends')
@login_required
def api_trends():
    """
    JSON API returning the current user's health trend data:
    - dates, risk scores per condition, levels
    - input metrics (BMI, hormones, etc.) when available
    - computed deterioration alerts
    """
    # Chronological order (ascending)
    reports = (Report.query
               .filter_by(user_id=current_user.id)
               .order_by(Report.created_at.asc())
               .all())

    dates = [r.created_at.strftime('%Y-%m-%d') for r in reports]

    scores = {}
    levels = {}
    for cond in CONDITIONS:
        score_attr = f'{cond}_score'
        level_attr = f'{cond}_level'
        scores[cond] = [getattr(r, score_attr) for r in reports]
        levels[cond] = [getattr(r, level_attr) for r in reports]

    metrics = _extract_metrics(reports)
    alerts = _compute_alerts(reports)

    return jsonify({
        'dates': dates,
        'scores': scores,
        'levels': levels,
        'metrics': metrics,
        'alerts': alerts,
        'total_assessments': len(reports),
    })


def _get_desc(level):
    if level == 'Low':
        return "Currently low risk. Maintain healthy lifestyle habits."
    elif level == 'Moderate':
        return "You have a moderate risk. Keep monitoring your health."
    elif level == 'High':
        return "High risk detected. Consult a healthcare professional."
    return "No data available."
