# Migrate SheAnalyze to React + Node.js Professional Architecture

Convert the existing Flask/Jinja2 monolith into a modern React frontend + Node.js/Express backend, while keeping the Python ML inference layer intact as a microservice.

## User Review Required

> [!IMPORTANT]
> **This is a major architectural rewrite.** The existing 18 Jinja2 templates, Flask routes, SQLite DB, and Python ML inference will be restructured into a 3-tier architecture. The existing Python ML code (SHAP, PyTorch, YOLO, sklearn) stays as-is in a Python microservice — Node.js acts as the API gateway + business logic layer.

> [!WARNING]
> **Breaking change:** The existing `app.py` monolith will be superseded. The old Flask app will remain in the repo for reference but will no longer be the entry point. All new work goes into `server/` (Node.js) and `client/` (React).

> [!CAUTION]
> **ML model files** (`.pkl`, `.pth`, `.pt`) total ~150 MB. They stay in `models/` and are loaded by the Python ML service only. They should NOT be committed to git if not already tracked.

## Decisions (User Approved)

- ✅ **Database**: PostgreSQL (production-grade) via Prisma ORM
- ✅ **Authentication**: JWT-based auth with refresh tokens + Google OAuth
- ✅ **Deployment**: Cloud deployment (Vercel for frontend, Railway/Render for backend + ML service)
- ✅ **Architecture**: React + Node.js + Python ML microservice

---

## Proposed Architecture

```
e:\WomensHealthApp\
├── client/                    # React Frontend (Vite + React 19)
│   ├── public/
│   ├── src/
│   │   ├── assets/            # Images, videos, fonts
│   │   ├── components/        # Reusable UI components
│   │   │   ├── common/        # Button, Card, Modal, Navbar, Footer
│   │   │   ├── assessment/    # Multi-step form components
│   │   │   ├── dashboard/     # Charts, trends, alerts
│   │   │   ├── chatbot/       # AI chatbot widget
│   │   │   └── image-analysis/ # Upload, results display
│   │   ├── pages/             # Route-level page components
│   │   │   ├── Home.jsx
│   │   │   ├── Login.jsx
│   │   │   ├── Signup.jsx
│   │   │   ├── Assessment.jsx # Multi-step wizard
│   │   │   ├── Results.jsx
│   │   │   ├── ImageAnalysis.jsx
│   │   │   ├── ImageResult.jsx
│   │   │   ├── Dashboard.jsx
│   │   │   ├── ReportDetail.jsx
│   │   │   ├── ImageReportDetail.jsx
│   │   │   ├── ForgotPassword.jsx
│   │   │   ├── ResetPassword.jsx
│   │   │   └── BMICalculator.jsx
│   │   ├── hooks/             # Custom React hooks
│   │   │   ├── useAuth.js
│   │   │   └── useApi.js
│   │   ├── context/           # React Context providers
│   │   │   └── AuthContext.jsx
│   │   ├── services/          # API client functions
│   │   │   └── api.js
│   │   ├── styles/            # Global CSS & design tokens
│   │   │   └── index.css
│   │   ├── utils/             # Helper functions
│   │   ├── App.jsx            # Root component with routing
│   │   └── main.jsx           # Entry point
│   ├── index.html
│   ├── vite.config.js
│   └── package.json
│
├── server/                    # Node.js Backend (Express)
│   ├── prisma/
│   │   └── schema.prisma      # Database schema (SQLite → PostgreSQL ready)
│   ├── src/
│   │   ├── routes/
│   │   │   ├── auth.js        # Login, Signup, Google OAuth, Password Reset
│   │   │   ├── assessment.js  # Symptom form submission → ML prediction
│   │   │   ├── imageAnalysis.js # Image upload → ML inference
│   │   │   ├── dashboard.js   # Reports, trends, alerts
│   │   │   ├── chat.js        # Chatbot proxy (Gemini API)
│   │   │   └── pdf.js         # PDF generation endpoints
│   │   ├── middleware/
│   │   │   ├── auth.js        # JWT verification middleware
│   │   │   └── upload.js      # Multer file upload config
│   │   ├── services/
│   │   │   ├── mlService.js   # HTTP client to Python ML microservice
│   │   │   ├── chatService.js # Gemini AI integration
│   │   │   ├── pdfService.js  # PDF generation (PDFKit)
│   │   │   └── recommendationService.js # Ported from Python
│   │   ├── utils/
│   │   │   └── helpers.js
│   │   └── index.js           # Express server entry point
│   ├── package.json
│   └── .env
│
├── ml-service/                # Python ML Microservice (FastAPI)
│   ├── main.py                # FastAPI app exposing /predict and /image-predict
│   ├── inference.py           # Model loading + prediction logic (from app.py)
│   ├── image_validator.py     # Ultrasound validation (from app.py)
│   ├── shap_explainer.py      # SHAP explanation logic (from app.py)
│   └── requirements.txt
│
├── models/                    # ML model files (unchanged)
├── data/                      # Training datasets (unchanged)
└── package.json               # Root workspace (npm workspaces)
```

---

## Proposed Changes

### 1. Root Workspace Setup

#### [NEW] [package.json](file:///e:/WomensHealthApp/package.json)
- npm workspaces configuration pointing to `client/` and `server/`
- Shared scripts: `dev` (runs both client + server concurrently), `build`, `start`

---

### 2. React Frontend (`client/`)

#### [NEW] `client/` — Vite + React 19 SPA

All 18 existing Jinja2 templates will be converted to React components:

| Jinja2 Template | React Component | Key Changes |
|---|---|---|
| `home.html` | `pages/Home.jsx` | Hero section with video bg, animated stats, glassmorphism cards |
| `login.html` | `pages/Login.jsx` | JWT auth, Google OAuth button, form validation |
| `signup.html` | `pages/Signup.jsx` | Client-side validation, auto-redirect |
| `index.html` | `pages/Assessment.jsx` | Multi-step wizard with progress indicator |
| `lifestyle.html` | Merged into `Assessment.jsx` | Step 2 of wizard |
| `health_fitness.html` | Merged into `Assessment.jsx` | Step 3 of wizard |
| `lab_reports.html` | Merged into `Assessment.jsx` | Step 4 of wizard |
| `result.html` | `pages/Results.jsx` | Animated risk gauges, expandable recommendation cards |
| `image_analysis.html` | `pages/ImageAnalysis.jsx` | Drag-and-drop upload, real-time preview |
| `image_result.html` | `pages/ImageResult.jsx` | Side-by-side original/annotated, recommendation tabs |
| `dashboard.html` | `pages/Dashboard.jsx` | Chart.js/Recharts for trends, alert cards |
| `report_detail.html` | `pages/ReportDetail.jsx` | Full report view with PDF download |
| `image_report_detail.html` | `pages/ImageReportDetail.jsx` | Historical image report view |
| `bmi_calculator.html` | `pages/BMICalculator.jsx` | Interactive calculator with visual BMI scale |
| `forgot_password.html` | `pages/ForgotPassword.jsx` | Email form |
| `reset_password.html` | `pages/ResetPassword.jsx` | Token-based reset form |
| `chatbot_widget.html` | `components/chatbot/ChatWidget.jsx` | Floating widget, markdown rendering |
| `error.html` | `components/common/ErrorPage.jsx` | 404/500 error pages |

**Design System**: 
- Dark/light mode toggle
- CSS custom properties for theming (purple-pink gradient palette matching current brand)
- Inter/Poppins typography from Google Fonts
- Glassmorphism card components
- Micro-animations (Framer Motion)
- Responsive: mobile-first breakpoints

**Routing** (React Router v7):
- `/` → Home
- `/login`, `/signup`, `/forgot-password`, `/reset-password/:token`
- `/assessment` → Multi-step wizard
- `/results` → Assessment results
- `/image-analysis` → Upload page
- `/image-result` → Image analysis results
- `/dashboard` → User dashboard (protected)
- `/dashboard/report/:id` → Report detail (protected)
- `/dashboard/image-report/:id` → Image report detail (protected)
- `/bmi-calculator` → BMI tool

---

### 3. Node.js Backend (`server/`)

#### [NEW] `server/` — Express.js API Server

**Auth System** (`routes/auth.js`):
- `POST /api/auth/signup` — Create account, return JWT
- `POST /api/auth/login` — Verify credentials, return JWT + refresh token
- `POST /api/auth/logout` — Invalidate refresh token
- `GET /api/auth/google` — Initiate Google OAuth
- `GET /api/auth/google/callback` — Handle OAuth callback
- `POST /api/auth/forgot-password` — Generate reset token
- `POST /api/auth/reset-password` — Reset with token

**Assessment** (`routes/assessment.js`):
- `POST /api/assessment/predict` — Forward form data to Python ML service, save results to DB, return JSON response
- `GET /api/assessment/reports` — List user's assessment reports
- `GET /api/assessment/reports/:id` — Get specific report detail
- `GET /api/assessment/reports/:id/pdf` — Generate and download PDF

**Image Analysis** (`routes/imageAnalysis.js`):
- `POST /api/image/predict` — Multer upload → forward to Python ML service → save to DB → return JSON
- `GET /api/image/reports` — List user's image reports
- `GET /api/image/reports/:id` — Get specific image report
- `GET /api/image/reports/:id/pdf` — Generate and download PDF

**Dashboard** (`routes/dashboard.js`):
- `GET /api/dashboard/trends` — Health trend data with alerts (ported from `dashboard.py`)
- `GET /api/dashboard/summary` — Summary stats

**Chat** (`routes/chat.js`):
- `POST /api/chat` — Forward message to Gemini API, return HTML response

**Database** (Prisma ORM):
- Schema mirrors current `models_db.py` (User, Report, ImageReport)
- SQLite provider initially, one-line change to PostgreSQL

**Key Dependencies**:
- `express`, `cors`, `helmet`, `morgan`
- `@prisma/client` + `prisma`
- `jsonwebtoken`, `bcrypt`
- `multer` (file uploads)
- `pdfkit` or `@react-pdf/renderer` (PDF generation)
- `axios` (HTTP client to ML service)
- `passport` + `passport-google-oauth20` (Google OAuth)
- `dotenv`

---

### 4. Python ML Microservice (`ml-service/`)

#### [NEW] `ml-service/` — FastAPI Microservice

Extract the ML inference logic from the existing `app.py` (lines 86–351, 470–813, 901–1133) into a clean FastAPI service:

- `POST /predict` — Receives form data JSON, runs all 4 models (PCOS, Thyroid, Infertility, Menopause), returns risk scores + SHAP factors
- `POST /image-predict` — Receives image file, runs PCOS or Thyroid model, returns prediction + cross-validation results
- Model loading happens once at startup (same as current `app.py`)
- Ultrasound image validation logic preserved
- SHAP explanation logic preserved
- Runs on `localhost:8001` (internal only, not exposed to client)

**Why keep Python?**: The ML stack (PyTorch, scikit-learn, SHAP, ultralytics YOLO, torchvision) is Python-native. Rewriting in Node.js would be impractical. The FastAPI service is a thin wrapper — 95% of the code is directly from the existing `app.py`.

---

### 5. Recommendation Engine

#### [NEW] `server/src/services/recommendationService.js`

Port the `recommendations.py` logic (366 lines) to JavaScript. This runs in Node.js since it's pure business logic (string matching, rule engine) with no ML dependencies.

---

## Implementation Order

1. **Phase 1**: Root workspace + Vite React scaffold + basic routing + design system
2. **Phase 2**: Node.js Express server + Prisma schema + auth endpoints
3. **Phase 3**: Python ML microservice (extract from `app.py`)
4. **Phase 4**: React pages — Home, Login, Signup, Assessment wizard
5. **Phase 5**: React pages — Results, Image Analysis, Image Results
6. **Phase 6**: Dashboard, Reports, Trends, PDF download
7. **Phase 7**: Chatbot widget, BMI calculator, polish
8. **Phase 8**: Integration testing, error handling, final polish

---

## Verification Plan

### Automated Tests
```bash
# Server unit tests
cd server && npm test

# Client build check
cd client && npm run build

# ML service health check
cd ml-service && python -m pytest
```

### Manual Verification
- Run all three services concurrently and verify end-to-end flow:
  1. Register → Login → Complete assessment → View results → View dashboard
  2. Upload ultrasound image → View analysis results
  3. Chat with AI assistant
  4. Download PDF report
  5. View historical trends
- Verify responsive layout on mobile/tablet viewports
- Test Google OAuth flow
