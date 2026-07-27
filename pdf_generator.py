import io
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.colors import HexColor

def generate_assessment_pdf(report, user):
    """
    Generates an in-memory PDF using ReportLab containing the results, factors, 
    and recommendations from a tabular assessment report.
    """
    buffer = io.BytesIO()
    
    # Create the document template
    doc = SimpleDocTemplate(
        buffer, 
        pagesize=letter,
        rightMargin=50, 
        leftMargin=50, 
        topMargin=50, 
        bottomMargin=50
    )
    
    elements = []
    
    # Define styles
    styles = getSampleStyleSheet()
    
    # Custom Styles
    styles.add(ParagraphStyle(name='MainTitle', parent=styles['Heading1'],
                              fontSize=24, spaceAfter=20, textColor=HexColor('#7a00cc'), alignment=1)) # Center aligned
    styles.add(ParagraphStyle(name='SubTitle', parent=styles['Normal'],
                              fontSize=12, spaceAfter=20, textColor=HexColor('#666666'), alignment=1))
    styles.add(ParagraphStyle(name='SectionHeader', parent=styles['Heading2'],
                              fontSize=18, spaceBefore=20, spaceAfter=10, textColor=HexColor('#333333')))
    styles.add(ParagraphStyle(name='RiskLevel', parent=styles['Normal'],
                              fontSize=14, spaceAfter=15, fontName='Helvetica-Bold'))
    styles.add(ParagraphStyle(name='NormalText', parent=styles['Normal'],
                              fontSize=11, spaceAfter=8, leading=16))
    styles.add(ParagraphStyle(name='FactorItem', parent=styles['Normal'],
                              fontSize=11, leftIndent=20, spaceAfter=4, bulletIndent=10))
    styles.add(ParagraphStyle(name='RecommendationItem', parent=styles['Normal'],
                              fontSize=11, leftIndent=20, spaceAfter=10, bulletIndent=10, textColor=HexColor('#444444'), leading=14))
    styles.add(ParagraphStyle(name='Disclaimer', parent=styles['Normal'],
                              fontSize=9, textColor=HexColor('#888888'), spaceBefore=40, fontName='Helvetica-Oblique'))

    # Build Header
    elements.append(Paragraph("SheAnalyze AI Health Assessment", styles['MainTitle']))
    date_str = report.created_at.strftime('%B %d, %Y - %H:%M')
    username = user.username if user else "Anonymous Patient"
    elements.append(Paragraph(f"Patient: {username} | Generated on: {date_str}", styles['SubTitle']))
    elements.append(HRFlowable(width="100%", thickness=2, color=HexColor('#a14ddb'), spaceAfter=20, spaceBefore=10))

    # Disease Sections
    diseases = [
        ('PCOS', report.pcos_score, report.pcos_level, report.get_factors('pcos'), report.get_recommendations('pcos')),
        ('Thyroid', report.thyroid_score, report.thyroid_level, report.get_factors('thyroid'), report.get_recommendations('thyroid')),
        ('Infertility', report.infertility_score, report.infertility_level, report.get_factors('infertility'), report.get_recommendations('infertility')),
        ('Menopause', report.menopause_score, report.menopause_level, report.get_factors('menopause'), report.get_recommendations('menopause'))
    ]

    for name, score, level, factors, recs in diseases:
        # Check if the disease was assessed (usually they all are, but just in case)
        if score is None:
            continue

        # Color-code risk levels
        color = '#10b981' # Green (Low)
        if level == 'High':
            color = '#ef4444' # Red
        elif level == 'Moderate':
            color = '#f59e0b' # Orange

        # Section Header
        elements.append(Paragraph(name, styles['SectionHeader']))
        
        # Risk Score
        risk_text = f"<font color='{color}'>Risk Level: {level} ({score:.1f}%)</font>"
        elements.append(Paragraph(risk_text, styles['RiskLevel']))
        
        # Contributing Factors
        if factors and len(factors) > 0:
            elements.append(Paragraph("<b>Top Contributing Factors:</b>", styles['NormalText']))
            for factor in factors:
                elements.append(Paragraph(f"• {factor}", styles['FactorItem']))
            elements.append(Spacer(1, 10))
        
        # Personalized Recommendations
        if recs and len(recs) > 0:
            elements.append(Paragraph("<b>Personalized Action Plan:</b>", styles['NormalText']))
            for rec in recs:
                elements.append(Paragraph(f"• {rec}", styles['RecommendationItem']))
            elements.append(Spacer(1, 10))
            
        # If risk level is High, append the specialized Diet & Exercise Plan based on triggers
        if level == 'High' and factors and len(factors) > 0:
            from recommendations import get_trigger_based_plan
            plan = get_trigger_based_plan(name, factors)
            
            elements.append(Paragraph("<b>🥗 Tailored Diet Plan (Trigger-Based):</b>", styles['NormalText']))
            for item in plan['diet']:
                elements.append(Paragraph(f"• {item}", styles['RecommendationItem']))
            elements.append(Spacer(1, 5))
                
            elements.append(Paragraph("<b>🏃‍♀️ Tailored Exercise Plan (Trigger-Based):</b>", styles['NormalText']))
            for item in plan['exercise']:
                elements.append(Paragraph(f"• {item}", styles['RecommendationItem']))
            elements.append(Spacer(1, 5))
                
            elements.append(Paragraph("<b>🚫 Guidelines of What to Avoid:</b>", styles['NormalText']))
            for item in plan['avoid']:
                elements.append(Paragraph(f"• {item}", styles['RecommendationItem']))
        
        elements.append(Spacer(1, 15))
        elements.append(HRFlowable(width="100%", thickness=1, color=HexColor('#eeeeee'), spaceAfter=15))

    # Footer Disclaimer
    elements.append(Spacer(1, 30))
    disclaimer_text = "Important Medical Disclaimer: This report is for informational purposes only and is generated by an Artificial Intelligence model. It is not a clinical diagnosis, medical advice, or treatment plan. Please consult with a healthcare professional before making any medical decisions."
    elements.append(Paragraph(disclaimer_text, styles['Disclaimer']))

    # Build the PDF
    doc.build(elements)
    
    # Reset buffer position to start
    buffer.seek(0)
    return buffer

def generate_image_assessment_pdf(report, user):
    """
    Generates an in-memory PDF using ReportLab for an Image Analysis Report.
    """
    from recommendations import generate_image_recommendations
    
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, 
        pagesize=letter,
        rightMargin=50, 
        leftMargin=50, 
        topMargin=50, 
        bottomMargin=50
    )
    
    elements = []
    styles = getSampleStyleSheet()
    
    # Custom Styles
    styles.add(ParagraphStyle(name='MainTitle', parent=styles['Heading1'],
                              fontSize=24, spaceAfter=20, textColor=HexColor('#7a00cc'), alignment=1))
    styles.add(ParagraphStyle(name='SubTitle', parent=styles['Normal'],
                              fontSize=12, spaceAfter=20, textColor=HexColor('#666666'), alignment=1))
    styles.add(ParagraphStyle(name='SectionHeader', parent=styles['Heading2'],
                              fontSize=18, spaceBefore=20, spaceAfter=10, textColor=HexColor('#333333')))
    styles.add(ParagraphStyle(name='NormalText', parent=styles['Normal'],
                              fontSize=11, spaceAfter=8, leading=16))
    styles.add(ParagraphStyle(name='RecommendationItem', parent=styles['Normal'],
                              fontSize=11, leftIndent=20, spaceAfter=10, bulletIndent=10, textColor=HexColor('#444444'), leading=14))
    styles.add(ParagraphStyle(name='Disclaimer', parent=styles['Normal'],
                              fontSize=9, textColor=HexColor('#888888'), spaceBefore=40, fontName='Helvetica-Oblique'))

    # Build Header
    elements.append(Paragraph("SheAnalyze Image Analysis Report", styles['MainTitle']))
    date_str = report.created_at.strftime('%B %d, %Y - %H:%M')
    username = user.username if user else "Anonymous Patient"
    elements.append(Paragraph(f"Patient: {username} | Generated on: {date_str}", styles['SubTitle']))
    elements.append(HRFlowable(width="100%", thickness=2, color=HexColor('#a14ddb'), spaceAfter=20, spaceBefore=10))

    if report.model_type == 'pcos':
        elements.append(Paragraph("🔬 PCOS Ultrasound Classification", styles['SectionHeader']))
        elements.append(Paragraph(f"<b>Result:</b> {report.prediction}", styles['NormalText']))
        elements.append(Paragraph(f"<b>Confidence:</b> {report.confidence:.1f}%", styles['NormalText']))
        recs = generate_image_recommendations('pcos', report.prediction, report.confidence)
        
    elif report.model_type == 'thyroid':
        elements.append(Paragraph("🦋 Thyroid Nodule Detection", styles['SectionHeader']))
        detections = report.get_detections()
        count = len(detections)
        elements.append(Paragraph(f"<b>Nodules Detected:</b> {count}", styles['NormalText']))
        
        for idx, d in enumerate(detections):
            elements.append(Paragraph(f"  • #{idx+1} | Class: {d['class']} | Confidence: {d['confidence']}%", styles['NormalText']))
            
        recs = generate_image_recommendations('thyroid', detection_count=count)
    
    if recs:
        elements.append(Spacer(1, 15))
        elements.append(Paragraph("📋 Personalized Recommendation Engine & Lifestyle Plan", styles['SectionHeader']))
        elements.append(Paragraph(recs['summary'], styles['NormalText']))
        
        if recs.get('diet'):
            elements.append(Paragraph("<b>🥗 Dietary Modifications</b>", styles['NormalText']))
            for section in recs['diet']:
                elements.append(Paragraph(f"<i>{section['title']}</i>", styles['NormalText']))
                for item in section['items']:
                    elements.append(Paragraph(f"• {item}", styles['RecommendationItem']))
                    
        if recs.get('exercise'):
            elements.append(Paragraph("<b>🏃‍♀️ Exercise & Activity Plan</b>", styles['NormalText']))
            for item in recs['exercise']:
                elements.append(Paragraph(f"• {item}", styles['RecommendationItem']))
                
        if recs.get('avoid'):
            elements.append(Paragraph("<b>🚫 Things to Avoid (Risk Factors)</b>", styles['NormalText']))
            for item in recs['avoid']:
                elements.append(Paragraph(f"• {item}", styles['RecommendationItem']))
                
        if recs.get('medical'):
            elements.append(Paragraph("<b>🏥 Suggested Next Steps</b>", styles['NormalText']))
            for item in recs['medical']:
                elements.append(Paragraph(f"• {item}", styles['RecommendationItem']))

    # Footer Disclaimer
    elements.append(Spacer(1, 30))
    elements.append(HRFlowable(width="100%", thickness=1, color=HexColor('#eeeeee'), spaceAfter=15))
    disclaimer_text = "⚠️ Important Medical Disclaimer: This historical report is for informational purposes only and is generated by an Artificial Intelligence model. It is not a clinical diagnosis or medical advice. Please consult with a healthcare professional before making any medical decisions."
    elements.append(Paragraph(disclaimer_text, styles['Disclaimer']))

    # Build the PDF
    doc.build(elements)
    
    # Reset buffer position to start
    buffer.seek(0)
    return buffer

