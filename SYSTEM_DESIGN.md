# sheAnalyse — System Design (Simple Box Diagram)

## For PPT: Copy this layout into your slide

```
                    USER
                      |
                      v
    +--------------------------------------+
    |     User Interface Layer             |
    |   (17 HTML Templates + CSS + JS)     |
    |                                      |
    |  Home | Assessment | Dashboard       |
    |  Image Upload | Results | Login      |
    +--------------------------------------+
                      |
                      v
    +--------------------------------------+
    |     Flask Web Server                 |
    |                                      |
    |  app.py          auth.py             |
    |  dashboard.py    models_db.py        |
    |  recommendations.py                  |
    |  pdf_generator.py                    |
    +--------------------------------------+
                      |
        +-------------+-------------+
        |             |             |
        v             v             v
  +-----------+ +-----------+ +-----------+
  | Clinical  | |  Image    | |   SHAP    |
  | ML Models | | Analysis  | | Explain-  |
  |           | |  Models   | | ability   |
  | Gradient  | |           | |           |
  | Boosting  | | Efficient | | Tree      |
  | x4        | | Net-B0    | | Explainer |
  |           | |           | |           |
  | PCOS      | | YOLOv11n  | | Top 3     |
  | Thyroid   | | (Thyroid  | | Risk      |
  | Infertil. | |  Nodule)  | | Factors   |
  | Menopause | |           | |           |
  +-----------+ +-----------+ +-----------+
        |             |             |
        +-------------+-------------+
                      |
                      v
    +--------------------------------------+
    |     SQLite Database (whara.db)       |
    |                                      |
    |  Users | Reports | ImageReports      |
    +--------------------------------------+
                      |
                      v
    +--------------------------------------+
    |          Output Layer                |
    |                                      |
    |  Risk Scores | PDF Reports           |
    |  Recommendations | Annotated Images  |
    +--------------------------------------+
```

## Data Flow (Simple):

```
User Input --> Flask Server --> ML Models --> SHAP Analysis
    |                                            |
    v                                            v
Database Storage <-------- Results + Recommendations
    |
    v
Dashboard / PDF Report / Screen Display
```
