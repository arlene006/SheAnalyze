import io
import base64
import json
import tempfile
import os
import numpy as np
import pandas as pd
from PIL import Image
from fastapi import FastAPI, UploadFile, Form, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator

import inference
from image_validator import is_likely_ultrasound
from shap_explainer import explain_with_shap, NUMERIC_COLS

app = FastAPI(title="SheAnalyze ML Inference Microservice")

# CORS middleware config
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def startup_event():
    inference.load_all_models()

class TabularInput(BaseModel):
    age: float = 25.0
    bmi: float = 22.0
    cycle: str = "Regular"
    flow: str = "Normal"
    symptoms: list = []
    thyroid: list = []
    menopause: list = []
    infertility: list = []
    family_history: list = []
    hemoglobin: float = 0.0
    ferritin: float = 0.0
    serum_iron: float = 0.0
    vitamin_b12: float = 0.0
    tsh: float = 0.0
    t3: float = 0.0
    t4: float = 0.0
    testosterone: float = 0.0
    lh: float = 0.0
    fsh: float = 0.0
    prolactin: float = 0.0
    fasting_glucose: float = 0.0
    hba1c: float = 0.0
    vitamin_d: float = 0.0
    total_cholesterol: float = 0.0
    exercise_frequency: str = "Never"
    diet_quality: str = "Fair"
    stress_level: str = "Moderate"
    sleep_hours: float = 7.0
    water_intake: float = 2.0

    @field_validator(
        'age', 'bmi', 'hemoglobin', 'ferritin', 'serum_iron', 'vitamin_b12',
        'tsh', 't3', 't4', 'testosterone', 'lh', 'fsh', 'prolactin',
        'fasting_glucose', 'hba1c', 'vitamin_d', 'total_cholesterol',
        'sleep_hours', 'water_intake', mode='before'
    )
    def parse_float(cls, v):
        if v is None or v == '':
            return 0.0
        try:
            return float(v)
        except (ValueError, TypeError):
            return 0.0

@app.post("/predict")
def predict_tabular(data: TabularInput):
    try:
        # Build check list
        checked_values = set()
        for item in (data.symptoms + data.thyroid + data.menopause + data.infertility + data.family_history):
            checked_values.add(item.lower().replace(" ", "_"))

        # Helper lookups
        def is_checked(name):
            return 1.0 if name.lower() in checked_values else 0.0

        def fh_checked(token):
            return 1.0 if any(token in v for v in checked_values) else 0.0

        row = {
            'Age': data.age,
            'BMI': data.bmi,
            'Sleep_Hours': data.sleep_hours,
            'Water_Intake': data.water_intake,
            'Hemoglobin': data.hemoglobin,
            'Ferritin': data.ferritin,
            'Serum_Iron': data.serum_iron,
            'Vitamin_B12': data.vitamin_b12,
            'TSH': data.tsh,
            'T3': data.t3,
            'T4': data.t4,
            'Testosterone': data.testosterone,
            'LH': data.lh,
            'FSH': data.fsh,
            'Prolactin': data.prolactin,
            'Fasting_Glucose': data.fasting_glucose,
            'HbA1c': data.hba1c,
            'Vitamin_D': data.vitamin_d,
            'Total_Cholesterol': data.total_cholesterol,
            'Irregular_or_absent_periods': is_checked('irregular_or_absent_periods'),
            'Excessive_hair_growth': is_checked('excessive_hair_growth'),
            'Weight_gain': is_checked('weight_gain'),
            'Acne': is_checked('acne'),
            'Hair_loss_thinning': is_checked('hair_loss_thinning'),
            'Dark_patches_skin': is_checked('dark_patches_skin'),
            'Difficulty_getting_pregnant': is_checked('difficulty_getting_pregnant'),
            'Unexplained_weight_changes': is_checked('unexplained_weight_changes'),
            'Extreme_fatigue': is_checked('extreme_fatigue'),
            'Cold_or_heat_sensitivity': is_checked('cold_or_heat_sensitivity'),
            'Dry_skin_or_sweating': is_checked('dry_skin_or_sweating'),
            'Heart_palpitations': is_checked('heart_palpitations'),
            'Anxiety_depression': is_checked('anxiety_depression'),
            'Constipation_or_frequent_bowel': is_checked('constipation_or_frequent_bowel'),
            'Memory_issues': is_checked('memory_issues'),
            'Pale_skin': is_checked('pale_skin'),
            'Shortness_of_breath': is_checked('shortness_of_breath'),
            'Cold_hands_feet': is_checked('cold_hands_feet'),
            'Brittle_nails': is_checked('brittle_nails'),
            'Unusual_cravings': is_checked('unusual_cravings'),
            'Restless_leg_syndrome': is_checked('restless_leg_syndrome'),
            'Heavy_menstrual_periods': is_checked('heavy_menstrual_periods'),
            'Hot_flashes': is_checked('hot_flashes'),
            'Vaginal_dryness': is_checked('vaginal_dryness'),
            'Joint_pain': is_checked('joint_pain'),
            'Reduced_fertility': is_checked('reduced_fertility'),
            'Bone_loss': is_checked('bone_loss'),
            'Mood_swings': is_checked('mood_swings'),
            'Sleep_problems': is_checked('sleep_problems'),
            'Decreased_libido': is_checked('decreased_libido'),
            'Breast_tenderness': is_checked('breast_tenderness'),
            'Pelvic_pain': is_checked('pelvic_pain'),
            'FH_PCOS': fh_checked('pcos'),
            'FH_Thyroid': fh_checked('thyroid'),
            'FH_Diabetes': fh_checked('diabetes'),
            'FH_Infertility': fh_checked('infertility'),
            'FH_Anemia': fh_checked('anemia'),
            'FH_Early_Menopause': fh_checked('early_menopause'),
            'Cycle_Regularity': data.cycle,
            'Menstrual_Flow': data.flow,
            'Exercise_Frequency': data.exercise_frequency,
            'Diet_Quality': data.diet_quality,
            'Stress_Level': data.stress_level
        }

        df_input = pd.DataFrame([row])
        row_title = {col: row.get(col, 0) for col in NUMERIC_COLS}

        results = {}
        for key, model in inference.tab_models.items():
            if model is None:
                results[key] = {"risk": 0.0, "factors": ["Model not loaded"]}
                continue

            prep = inference.tab_preprocessors.get(key)
            try:
                if prep is not None:
                    X = prep.transform(df_input)
                else:
                    # fallback column alignment
                    cols = inference.tab_columns.get(key) or []
                    base = {c: 0.0 for c in cols}
                    base.update({c.lower(): v for c, v in row.items()})
                    X = pd.DataFrame([base])[cols].values

                risk_score = model.predict_proba(X)[0][1] * 100
                risk_score = round(float(risk_score), 2)
                factors = explain_with_shap(model, X, row_title)
                results[key] = {"risk": risk_score, "factors": factors}
            except Exception as e:
                print(f"[ERROR] Tabular {key} predict: {e}")
                results[key] = {"risk": 0.0, "factors": ["Unable to calculate key factors"]}

        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/image-predict")
async def predict_image(image: UploadFile = File(...), model_type: str = Form("pcos")):
    try:
        contents = await image.read()
        img = Image.open(io.BytesIO(contents)).convert('RGB')

        # Encode original scan as base64
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        original_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')

        # Run ultrasound validity heuristics
        is_us, us_score, us_details = is_likely_ultrasound(img)
        if not is_us:
            raise HTTPException(
                status_code=400,
                detail="The uploaded image does not appear to be a medical ultrasound. Please upload a valid scan."
            )

        # Cross-validation helper routines
        def get_pcos_check(image_obj):
            if inference.pcos_image_model is None:
                return None
            try:
                tensor = inference.pcos_inference_tf(image_obj).unsqueeze(0).to(inference.DEVICE)
                import torch
                with torch.no_grad():
                    out = inference.pcos_image_model(tensor)
                    p = torch.softmax(out, dim=1)[0]
                    idx = torch.argmax(p).item()
                    conf = p[idx].item() * 100
                return (inference.PCOS_CLASSES[idx].upper(), round(conf, 1))
            except:
                return None

        def get_thyroid_check(image_obj):
            if inference.thyroid_yolo_model is None:
                return None
            try:
                with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_file:
                    image_obj.save(tmp_file.name)
                    tmp_path = tmp_file.name
                res = inference.thyroid_yolo_model.predict(source=tmp_path, conf=0.25, save=False, verbose=False)
                os.unlink(tmp_path)
                return len(res[0].boxes)
            except:
                return None

        if model_type == "pcos":
            if inference.pcos_image_model is None:
                raise HTTPException(status_code=500, detail="PCOS image classifier is offline.")

            import torch
            input_tensor = inference.pcos_inference_tf(img).unsqueeze(0).to(inference.DEVICE)
            with torch.no_grad():
                outputs = inference.pcos_image_model(input_tensor)
                probs = torch.softmax(outputs, dim=1)[0]
                pred_idx = torch.argmax(probs).item()
                confidence = probs[pred_idx].item() * 100

            pred_label = inference.PCOS_CLASSES[pred_idx].upper()

            # Cross validation warnings
            cross_warning = None
            thyroid_det = get_thyroid_check(img)
            if thyroid_det is not None and thyroid_det > 0:
                cross_warning = f"🔄 Cross-Validation Alert: Our thyroid model detected {thyroid_det} thyroid nodule(s) in this scan. Verify that you uploaded the correct target."
            elif confidence < 60:
                cross_warning = f"⚠️ Low Confidence Alert: The model confidence is only {round(confidence, 1)}%. Ensure scan is high quality."

            return {
                "modelType": "pcos",
                "prediction": pred_label,
                "confidence": round(confidence, 1),
                "originalImage": original_b64,
                "resultImage": None,
                "crossWarning": cross_warning
            }

        elif model_type == "thyroid":
            if inference.thyroid_yolo_model is None:
                raise HTTPException(status_code=500, detail="Thyroid YOLO detector is offline.")

            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_file:
                img.save(tmp_file.name)
                tmp_path = tmp_file.name

            results = inference.thyroid_yolo_model.predict(source=tmp_path, conf=0.25, save=False, verbose=False)
            os.unlink(tmp_path)

            result = results[0]
            detections = []
            for box in result.boxes:
                cls_id = int(box.cls[0])
                cls_name = result.names.get(cls_id, f'Class {cls_id}')
                conf = float(box.conf[0]) * 100
                coords = box.xyxy[0].tolist()
                detections.append({
                    'class': cls_name,
                    'confidence': round(conf, 1),
                    'bbox': [round(c, 1) for c in coords]
                })

            # Plot annotated BBOX image
            annotated = result.plot()
            annotated_rgb = annotated[:, :, ::-1] # BGR -> RGB
            annotated_pil = Image.fromarray(annotated_rgb)
            buf2 = io.BytesIO()
            annotated_pil.save(buf2, format='PNG')
            result_b64 = base64.b64encode(buf2.getvalue()).decode('utf-8')

            # Cross validation checks
            cross_warning = None
            pcos_res = get_pcos_check(img)
            if pcos_res is not None:
                pcos_label, pcos_conf = pcos_res
                if len(detections) == 0 and pcos_label == "PCOS" and pcos_conf >= 65:
                    cross_warning = f"🔄 Cross-Validation Alert: No thyroid nodules detected, but scan resembles PCOS indicators ({pcos_conf}% confidence). Verify scan type."

            return {
                "modelType": "thyroid",
                "prediction": None,
                "confidence": None,
                "detections": detections,
                "originalImage": original_b64,
                "resultImage": result_b64,
                "crossWarning": cross_warning
            }

        else:
            raise HTTPException(status_code=400, detail=f"Invalid analysis model: {model_type}")

    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
