def generate_recommendations(disease, risk_level, factors):
    """
    Generates personalized lifestyle and medical recommendations based on the 
    assessed disease risk level and the specific SHAP factors that drove the prediction.
    """
    recommendations = []
    
    # 1. Add base recommendation based on overall risk level
    if risk_level == 'High':
        recommendations.append("URGENT: Your risk profile is High. Please schedule a consultation with an endocrinologist or gynecologist immediately for a formal diagnosis.")
    elif risk_level == 'Moderate':
        recommendations.append("Your risk profile is Moderate. It is advisable to monitor your symptoms and discuss these results with your primary healthcare provider during your next visit.")
    else:
        recommendations.append("Your risk profile is Low. Continue maintaining a healthy lifestyle, but stay vigilant if new symptoms arise.")

    # 2. Add specific recommendations based on identified SHAP factors
    if not factors:
        return recommendations
        
    # Convert factors to lowercase for easier keyword matching
    factors_lower = [str(f).lower() for f in factors]
    
    # Keyword-based mapping rules
    rules = {
        "weight": "Weight Management: Consider a low-glycemic index (GI) diet rich in fiber and lean proteins. Aim for at least 30 minutes of moderate exercise daily to improve insulin sensitivity.",
        "bmi": "BMI Optimization: Maintaining a healthy BMI can significantly reduce reproductive and endocrine complications. A balanced diet and regular physical activity are recommended.",
        "fast food": "Dietary Adjustments: Reduce your intake of processed foods and fast food. Focus on whole foods, fresh vegetables, and home-cooked meals.",
        "hair": "Symptom Management (Hirsutism/Hair Loss): These symptoms are often linked to hormonal imbalances (like high androgens). A specialist can prescribe targeted anti-androgen therapies.",
        "period": "Menstrual Health: Irregular cycles require tracking. Use a calendar or app to track cycle length, flow, and symptoms to share with your doctor.",
        "cycle": "Menstrual Tracking: Keep a detailed log of your menstrual cycles to help your doctor identify patterns of irregularity.",
        "pregnant": "Pregnancy Planning: If you are trying to conceive, a pre-conception checkup is highly recommended to manage any underlying risks early.",
        "tsh": "Thyroid Function: TSH levels are a critical indicator of thyroid health. Ensure you get a comprehensive thyroid panel (TSH, Free T3, Free T4) test done.",
        "t3": "Thyroid Hormone Levels: Your T3 levels were flagged. Consult an endocrinologist for potential medication adjustments.",
        "t4": "Thyroid Hormone Levels: Your T4 levels were flagged. This may require medical intervention to balance your thyroid function.",
        "age": "Age-related Health: As bodies change over time, regular screenings become more critical. Discuss age-appropriate health milestones with your doctor.",
        "fsh": "Hormonal Balance (FSH): Follicle-Stimulating Hormone levels play a key role in fertility and menopause. An endocrinologist can help interpret these specific hormonal pathways.",
        "lh": "Hormonal Balance (LH): Luteinizing Hormone levels are crucial for ovulation. High LH/FSH ratios are common in PCOS and should be medically reviewed.",
        "stress": "Stress Management: Chronic stress affects hormone levels (cortisol). Incorporate mindfulness, yoga, or meditation into your daily routine.",
        "sleep": "Sleep Hygiene: Aim for 7-9 hours of quality sleep per night. Poor sleep can exacerbate hormonal imbalances and insulin resistance.",
        "acne": "Skin Health: Adult acne is often linked to hormonal imbalances. A dermatologist or endocrinologist can recommend treatments targeting the root cause.",
        "fatigue": "Energy Management: Persistent fatigue may indicate thyroid dysfunction or anemia. Get your iron levels and thyroid function checked.",
        "anxiety": "Mental Wellbeing: Anxiety and mood changes can be driven by hormonal shifts. Consider cognitive behavioral therapy (CBT) alongside medical evaluation.",
        "insulin": "Insulin Resistance: Consider reducing refined carbohydrates and sugar intake. Metformin may be prescribed by your doctor to improve insulin sensitivity.",
        "cholesterol": "Cardiovascular Health: High cholesterol increases heart disease risk. Focus on omega-3 rich foods (fish, nuts) and regular cardio exercise.",
        "vitamin d": "Vitamin D: Low Vitamin D is associated with hormonal imbalances. Consider supplementation (1000-4000 IU daily) after consulting your doctor.",
        "iron": "Iron Levels: Monitor your iron intake through leafy greens, lentils, and fortified foods. Iron deficiency can worsen fatigue and menstrual issues.",
        "pale skin": "Anemia Screening: Pale skin may indicate iron-deficiency anemia. Include iron-rich foods like spinach, red meat, and legumes in your diet.",
        "hot flash": "Menopause Symptom Relief: For hot flashes, stay hydrated, avoid spicy foods, wear breathable fabrics, and discuss HRT options with your provider.",
        "bone": "Bone Health: Include calcium-rich foods (dairy, leafy greens) and weight-bearing exercises. Get a bone density scan if recommended.",
        "mood": "Emotional Health: Mood swings can be managed through regular exercise, adequate sleep, and mindfulness practices. Seek professional support if needed.",
        "pelvic": "Pelvic Health: Pelvic pain warrants a thorough gynecological evaluation. Ultrasound imaging may help identify underlying causes.",
        "breast": "Breast Health: Breast tenderness linked to hormonal changes is common. Regular self-exams and annual mammograms (age 40+) are recommended.",
        "libido": "Sexual Health: Changes in libido are often related to hormonal shifts. Discuss hormone testing and potential therapies with your healthcare provider.",
    }

    # Match rules
    applied_rules = set() # Use a set to prevent duplicate recommendations
    
    for factor in factors_lower:
        for keyword, advice in rules.items():
            if keyword in factor and advice not in applied_rules:
                applied_rules.add(advice)
                recommendations.append(advice)
                
    # 3. Add disease-specific fallback recommendations if not enough rules matched
    if len(applied_rules) == 0 and risk_level in ['Moderate', 'High']:
        if disease == 'PCOS':
            recommendations.append("PCOS Management: Focus on managing insulin resistance through a balanced diet (low refined carbs) and regular cardiovascular exercise.")
        elif disease == 'THYROID':
            recommendations.append("Thyroid Care: Ensure adequate intake of iodine and selenium in your diet, and avoid excessive consumption of raw goitrogenic foods (like cabbage or broccoli).")
        elif disease == 'INFERTILITY':
            recommendations.append("Fertility Support: Consider taking a prenatal vitamin with folic acid and discussing preconception health strategies with a fertility specialist.")
        elif disease == 'MENOPAUSE':
            recommendations.append("Menopause Transition: To manage symptoms, consider calcium and vitamin D supplementation for bone health, and discuss hormone replacement therapy (HRT) options with your provider.")

    return recommendations


# =====================================================
#  Image Analysis Recommendations Engine
# =====================================================

def generate_image_recommendations(model_type, prediction=None, confidence=None, detection_count=None):
    """
    Generates personalized lifestyle recommendations for image analysis results.
    Returns a dict with 'diet', 'exercise', 'avoid', 'medical', and 'summary' keys.
    """
    
    if model_type == 'pcos':
        if prediction == 'PCOS':
            return {
                'summary': (
                    f"Our AI detected signs consistent with PCOS in your ultrasound "
                    f"(Confidence: {confidence}%). Below are personalized lifestyle recommendations "
                    f"that can help manage PCOS symptoms and improve hormonal balance."
                ),
                'risk_label': 'PCOS Indicators Detected',
                'diet': [
                    {
                        'title': 'Anti-Inflammatory & Low-GI Diet',
                        'items': [
                            'Focus on complex carbohydrates: brown rice, quinoa, oats, sweet potatoes',
                            'Increase omega-3 fatty acids: salmon, sardines, walnuts, flaxseeds',
                            'Eat plenty of leafy greens: spinach, kale, broccoli for folate & iron',
                            'Include lean proteins: chicken breast, tofu, lentils, Greek yogurt',
                            'Add anti-inflammatory spices: turmeric, cinnamon, ginger daily',
                            'Stay hydrated: 2.5-3 liters of water per day',
                            'Include chromium-rich foods: broccoli, grapes, whole grains (improves insulin sensitivity)',
                        ]
                    },
                    {
                        'title': 'Hormone-Balancing Foods',
                        'items': [
                            'Spearmint tea (2 cups/day) — shown to reduce androgen levels',
                            'Berries (blueberries, strawberries) — rich in antioxidants',
                            'Seeds rotation: flax & pumpkin seeds (Days 1-14), sunflower & sesame (Days 15-28)',
                            'Fermented foods: yogurt, kefir, kimchi — supports gut-hormone axis',
                        ]
                    }
                ],
                'exercise': [
                    '🏃‍♀️ Moderate cardio: 30 minutes brisk walking, swimming, or cycling 5x/week',
                    '🧘 Yoga: Especially poses for hormonal balance (Supta Baddha Konasana, Bridge Pose)',
                    '🏋️ Strength training: 2-3 sessions/week to improve insulin sensitivity & metabolism',
                    '💃 HIIT workouts: 20-minute sessions 2x/week for fat burning (if BMI > 25)',
                    '🧘‍♀️ Stress-reducing exercises: tai chi, pilates, deep breathing 10 min daily',
                ],
                'avoid': [
                    '🚫 Refined sugar & sugary drinks (colas, packaged juices, candy)',
                    '🚫 White bread, white rice, pasta made from refined flour',
                    '🚫 Processed and fried foods (chips, fast food, packaged snacks)',
                    '🚫 Excess dairy — especially full-fat milk (may increase androgens)',
                    '🚫 Red meat in excess — opt for lean proteins instead',
                    '🚫 Caffeine beyond 1-2 cups/day (can spike cortisol)',
                    '🚫 Alcohol — disrupts hormone metabolism and liver function',
                    '🚫 Soy-based products in excess (may interfere with hormones)',
                    '🚫 Stress & sleep deprivation — aim for 7-8 hours of sleep',
                ],
                'medical': [
                    '🏥 Schedule a pelvic ultrasound with a gynecologist to confirm diagnosis',
                    '🩸 Get a complete hormonal panel: LH, FSH, Testosterone, DHEA-S, Prolactin',
                    '🩸 Check insulin & fasting glucose levels (rule out insulin resistance)',
                    '🩸 Thyroid panel (TSH, T3, T4) — thyroid issues often co-occur with PCOS',
                    '📅 Track menstrual cycles using an app (Flo, Clue) for 3+ months',
                    '👩‍⚕️ Discuss Metformin or Inositol supplementation with your doctor',
                ]
            }
        else:  # NORMAL
            return {
                'summary': (
                    f"Your ultrasound appears normal (Confidence: {confidence}%). "
                    f"Here are preventive lifestyle tips to maintain your reproductive health."
                ),
                'risk_label': 'Normal — Preventive Care',
                'diet': [
                    {
                        'title': 'Maintain Balanced Nutrition',
                        'items': [
                            'Continue eating a balanced diet rich in fruits, vegetables, and whole grains',
                            'Include omega-3 sources: fish, nuts, seeds for hormonal health',
                            'Ensure adequate iron intake through leafy greens, lentils, and fortified cereals',
                            'Stay hydrated with 2-2.5 liters of water daily',
                            'Include probiotic-rich foods for gut health (yogurt, kefir)',
                        ]
                    }
                ],
                'exercise': [
                    '🏃‍♀️ Regular moderate exercise: 150 minutes/week of brisk walking or cycling',
                    '🧘 Yoga or pilates for flexibility and stress management',
                    '🏋️ Light strength training 2x/week for bone and metabolic health',
                ],
                'avoid': [
                    '🚫 Excessive processed food and added sugars',
                    '🚫 Sedentary lifestyle — aim for 8,000+ steps daily',
                    '🚫 Skipping regular health check-ups (annual gynecological exam recommended)',
                    '🚫 Ignoring menstrual irregularities — track and report any changes',
                ],
                'medical': [
                    '📅 Continue regular annual gynecological check-ups',
                    '📅 Monitor menstrual cycle regularity',
                    '🩸 Routine bloodwork annually (CBC, thyroid, vitamins)',
                ]
            }
    
    elif model_type == 'thyroid':
        if detection_count is not None and detection_count > 0:
            return {
                'summary': (
                    f"Our AI detected {detection_count} potential thyroid nodule(s) in your ultrasound. "
                    f"While most thyroid nodules are benign, follow these lifestyle recommendations "
                    f"and consult an endocrinologist for a thorough evaluation."
                ),
                'risk_label': f'{detection_count} Nodule(s) Detected',
                'diet': [
                    {
                        'title': 'Thyroid-Supportive Nutrition',
                        'items': [
                            'Ensure adequate iodine intake: iodized salt, seaweed, dairy, eggs',
                            'Selenium-rich foods: Brazil nuts (2-3/day), sunflower seeds, mushrooms',
                            'Zinc sources: pumpkin seeds, chickpeas, cashews, lean meat',
                            'Vitamin D foods: fatty fish, fortified milk, egg yolks, or supplements',
                            'Anti-inflammatory foods: berries, leafy greens, turmeric, green tea',
                            'Iron-rich foods: spinach, lentils, red meat (if iron levels are low)',
                        ]
                    },
                    {
                        'title': 'Thyroid-Healing Beverages',
                        'items': [
                            'Green tea (moderate) — contains antioxidants supportive for thyroid',
                            'Bone broth — rich in amino acids for gut & thyroid health',
                            'Lemon water — aids detoxification and metabolism',
                            'Ashwagandha tea (consult doctor first) — adaptogenic herb for thyroid',
                        ]
                    }
                ],
                'exercise': [
                    '🏃‍♀️ Low to moderate cardio: 30 min brisk walking, swimming 4-5x/week',
                    '🧘 Yoga: Shoulder stand (Sarvangasana), Fish pose (Matsyasana) — stimulate thyroid',
                    '🏋️ Light strength training: 2x/week to support metabolism',
                    '🧘‍♀️ Deep breathing & meditation: 15 min daily to manage stress (cortisol affects thyroid)',
                    '🚶 Avoid over-exercising — excessive cardio can worsen thyroid function',
                ],
                'avoid': [
                    '🚫 Raw goitrogenic vegetables in excess (raw cabbage, cauliflower, broccoli, kale — cook them instead)',
                    '🚫 Soy products in excess (tofu, soy milk) — may interfere with thyroid hormone absorption',
                    '🚫 Gluten (if you have Hashimoto\'s — discuss with doctor)',
                    '🚫 Excess caffeine (>2 cups/day) — can interfere with thyroid medication absorption',
                    '🚫 Processed foods high in sodium and preservatives',
                    '🚫 Fluoride-heavy toothpaste and unfiltered tap water (fluoride may affect thyroid)',
                    '🚫 Stress — chronic stress directly impacts thyroid hormone production',
                    '🚫 Taking calcium or iron supplements within 4 hours of thyroid medication',
                ],
                'medical': [
                    '🏥 URGENT: Consult an endocrinologist for a professional evaluation of detected nodule(s)',
                    '🩸 Get a comprehensive thyroid panel: TSH, Free T3, Free T4, TPO antibodies',
                    '🔬 Fine-Needle Aspiration (FNA) biopsy may be recommended for nodules > 1 cm',
                    '📊 Thyroid ultrasound follow-up in 6-12 months to monitor changes',
                    '🩸 Check calcium and parathyroid hormone levels',
                    '📋 Keep a symptom diary: fatigue, weight changes, mood, temperature sensitivity',
                ]
            }
        else:  # No nodules detected
            return {
                'summary': (
                    "No thyroid nodules were detected in your ultrasound. "
                    "Here are preventive tips to maintain optimal thyroid health."
                ),
                'risk_label': 'No Nodules — Preventive Care',
                'diet': [
                    {
                        'title': 'Thyroid Maintenance Diet',
                        'items': [
                            'Maintain adequate iodine through iodized salt and seafood',
                            'Include selenium-rich foods: Brazil nuts, fish, eggs',
                            'Eat antioxidant-rich fruits and vegetables daily',
                            'Ensure sufficient vitamin D through sun exposure and diet',
                        ]
                    }
                ],
                'exercise': [
                    '🏃‍♀️ Regular moderate exercise: 150 minutes/week',
                    '🧘 Yoga and stretching for neck & throat area health',
                    '🏋️ Balanced strength and cardio training',
                ],
                'avoid': [
                    '🚫 Excessive raw cruciferous vegetables (cook them to reduce goitrogenic effect)',
                    '🚫 Over-consuming soy-based products',
                    '🚫 Chronic stress without management techniques',
                    '🚫 Skipping annual thyroid screening (especially if family history exists)',
                ],
                'medical': [
                    '📅 Annual thyroid function test (TSH) recommended',
                    '📅 Ultrasound follow-up if you have family history of thyroid issues',
                    '🩸 Monitor for symptoms: unexplained weight changes, fatigue, temperature sensitivity',
                ]
            }
    
    # Fallback
    return {
        'summary': 'No specific recommendations available for this analysis type.',
        'risk_label': 'Unknown',
        'diet': [],
        'exercise': [],
        'avoid': [],
        'medical': []
    }


def get_trigger_based_plan(disease, factors):
    """
    Returns a personalized diet, exercise, and avoidance plan based on the 
    specific combination of contributing factors (SHAP triggers) for a disease.
    """
    diet_plan = []
    exercise_plan = []
    avoid_plan = []
    
    factors_lower = [str(f).lower() for f in factors]
    
    # 1. Check for weight/BMI triggers
    has_weight = any("weight" in f or "bmi" in f for f in factors_lower)
    # 2. Check for irregular periods / menstrual cycle triggers
    has_period = any("period" in f or "cycle" in f for f in factors_lower)
    # 3. Check for dietary triggers (fast food, poor diet)
    has_diet = any("fast food" in f or "diet" in f for f in factors_lower)
    # 4. Check for hormonal triggers (lh, fsh)
    has_hormone = any("lh" in f or "fsh" in f for f in factors_lower)
    # 5. Check for thyroid triggers (tsh, t3, t4)
    has_thyroid = any("tsh" in f or "t3" in f or "t4" in f for f in factors_lower)
    # 6. Check for lifestyle/stress/sleep triggers
    has_stress = any("stress" in f or "sleep" in f or "fatigue" in f for f in factors_lower)

    # Compile personalized diet plan
    if has_weight:
        diet_plan.append("Low-GI, Calorie-Controlled Diet: Focus on complex carbohydrates (quinoa, oats), lean proteins, and non-starchy vegetables to support weight management.")
    if has_period:
        diet_plan.append("Cycle-Supporting Nutrients: Ensure adequate healthy fats (avocados, extra virgin olive oil, nuts) and check out seed cycling (flax/pumpkin seeds).")
    if has_diet:
        diet_plan.append("Whole Foods Focus: Swap out processed foods and refined sugars for fresh fruits, vegetables, and home-cooked meals.")
    if has_hormone:
        diet_plan.append("Hormone Balance Boosters: Drink 1-2 cups of spearmint tea daily to help regulate androgen levels and eat cooked cruciferous vegetables.")
    if has_thyroid:
        diet_plan.append("Thyroid-Friendly Foods: Ensure adequate iodine (iodized salt, dairy) and selenium (Brazil nuts, sunflower seeds). Avoid raw goitrogens (cook broccoli/cabbage).")
    if has_stress:
        diet_plan.append("Magnesium-Rich Diet: Incorporate dark leafy greens, pumpkin seeds, and almonds to help regulate cortisol and support the nervous system.")

    # Fallback diet if none matched
    if not diet_plan:
        diet_plan.append("Balanced Plate Method: Fill half your plate with non-starchy vegetables, one-quarter with lean protein, and one-quarter with complex carbs.")

    # Compile exercise plan
    if has_weight:
        exercise_plan.append("Strength Training: Perform full-body resistance training 2-3 times per week to build lean muscle mass and enhance insulin sensitivity.")
        exercise_plan.append("Active Walking: Aim for a minimum of 8,000 steps daily, especially taking 10-15 minute walks right after main meals.")
    if has_period:
        exercise_plan.append("Cycle-Syncing Workouts: Match workout intensity to cycle phases: gentle yoga during menstruation, strength/cardio in follicular/ovulatory phases.")
    if has_thyroid:
        exercise_plan.append("Moderate Aerobic Activity: Engage in swimming, cycling, or brisk walking for 30 minutes 4x/week to support metabolic rate without overfatiguing.")
    if has_stress:
        exercise_plan.append("Restorative Workouts: Opt for mindful movement like Pilates, Hatha yoga, and walking in nature to control cortisol spikes.")
    
    # Fallback exercise if none matched
    if not exercise_plan:
        exercise_plan.append("General Health Activity: Aim for 150 minutes of moderate-intensity exercise per week (e.g. brisk walking, yoga, light jogging).")

    # Compile avoidance list
    if has_weight or has_diet:
        avoid_plan.append("Avoid refined sugars, sweetened sodas, and baked treats to prevent high insulin spikes.")
    if has_period or has_hormone:
        avoid_plan.append("Limit caffeine and alcohol consumption as they interfere with reproductive hormone metabolism.")
    if has_thyroid:
        avoid_plan.append("Avoid raw goitrogenic vegetables (cabbage, broccoli, kale) in large quantities; cook them thoroughly.")
    if has_stress:
        avoid_plan.append("Avoid late-night screen time and sleep deprivation, aiming for 7-8 hours of sound sleep.")
    
    if not avoid_plan:
        avoid_plan.append("Avoid processed foods, extreme low-calorie diets, and chronic unmanaged stress.")

    return {
        'diet': diet_plan,
        'exercise': exercise_plan,
        'avoid': avoid_plan
    }


