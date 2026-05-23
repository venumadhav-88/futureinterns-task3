# 🎯 RecruitIQ — ML Resume Screening System
### Machine Learning Task 3 · Future Interns (2026)

> An end-to-end NLP-powered resume screening system that automatically reads, scores, ranks, and identifies skill gaps in candidate resumes against job descriptions.

---

## 📌 Overview

Hiring teams receive hundreds of resumes per role. Manual screening is slow, inconsistent, and error-prone. **RecruitIQ** solves this with a machine-learning pipeline that:

- **Cleans & preprocesses** resume text with NLTK
- **Extracts 100+ skills** across 10 ML/DS categories using regex taxonomy
- **Vectorizes** resumes and job descriptions with TF-IDF (scikit-learn)
- **Scores candidates** using Cosine Similarity + Skill Overlap + Experience + Education
- **Ranks applicants** by fit percentage with clear shortlist/review/reject tiers
- **Identifies skill gaps** — exactly what each candidate is missing

---

## 🏗️ Project Structure

```
resume_screener/
├── data/
│   └── resumes.py          # Synthetic resume + JD dataset (8 candidates, 4 roles)
├── notebooks/
│   └── analysis.py         # Full pipeline: runs scoring + generates all 5 charts
├── output/
│   ├── chart1_rankings.png          # Candidate rankings per role
│   ├── chart2_score_breakdown.png   # Score component bars
│   ├── chart3_heatmap.png           # Candidate × Role fit matrix
│   ├── chart4_skill_frequency.png   # Top skills in candidate pool
│   ├── chart5_scatter.png           # Skill match vs composite score
│   ├── screening_results.json       # Full structured output (JSON)
│   └── screening_report.txt         # Plain-text report
├── resume_screener_dashboard.html   # 🌐 Interactive web dashboard (no server needed)
├── resume_screener.py               # Core ML engine
├── requirements.txt
└── README.md
```

---

## ⚙️ How the ML Scoring Works

The system computes a **weighted composite score** out of 100%:

| Component | Method | Weight |
|---|---|---|
| **Semantic Similarity** | TF-IDF + Cosine Similarity (bigrams, 5000 features) | 40% |
| **Skill Match** | Keyword taxonomy overlap (JD skills ∩ resume skills) | 35% |
| **Experience Bonus** | Regex year-of-experience extraction, normalized 0–10 yrs | 15% |
| **Education Bonus** | Degree-level keyword scoring (PhD → B.Sc.) | 10% |

**Shortlist thresholds:**
- ✅ `≥ 50%` — Shortlist (recommended for interview)
- 🔍 `30–50%` — Review (borderline, closer look needed)
- ❌ `< 30%` — Pass (insufficient match)

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.10+ | Core language |
| NLTK | Text preprocessing (stopwords, lemmatization, tokenization) |
| scikit-learn | TF-IDF vectorization, cosine similarity |
| spaCy | NLP pipeline (extensible) |
| pandas / NumPy | Data manipulation |
| matplotlib / seaborn | Chart generation |
| Vanilla JS + HTML | Interactive dashboard (no server) |

---

## 🚀 Quick Start

```bash
# 1. Clone
git clone https://github.com/yourusername/resume-screener
cd resume-screener

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download NLTK data
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('wordnet')"

# 4. Run the full pipeline
python notebooks/analysis.py

# 5. Open the interactive dashboard
open resume_screener_dashboard.html    # macOS
start resume_screener_dashboard.html   # Windows
xdg-open resume_screener_dashboard.html  # Linux
```

---

## 📊 Sample Results

### Senior Data Scientist
| Rank | Candidate | Score | Skill Match | Status |
|---|---|---|---|---|
| #1 | Vikram Nair | 51.1% | 82.6% | ✅ Shortlist |
| #2 | Arjun Sharma | 40.4% | 73.9% | 🔍 Review |
| #3 | Sneha Patel | 33.1% | 43.5% | 🔍 Review |
| #4 | Kiran Reddy | 32.3% | 43.5% | 🔍 Review |
| #5 | Priya Mehta | 26.3% | 39.1% | ❌ Pass |

### NLP Research Engineer
| Rank | Candidate | Score | Skill Match | Status |
|---|---|---|---|---|
| #1 | Vikram Nair | 55.3% | 86.7% | ✅ Shortlist |
| #2 | Arjun Sharma | 32.6% | 60.0% | 🔍 Review |
| #3 | Kiran Reddy | 24.1% | 26.7% | ❌ Pass |

---

## 🔍 Skill Gap Analysis Example

**Vikram Nair** (Top candidate for Data Scientist role):
- ✅ Matched: `aws`, `azure`, `bert`, `docker`, `gcp`, `gpt`, `hugging face`, `kubernetes`, `mlflow`, `nltk`, `numpy`, `pandas`, `python`, `pytorch`, `spacy`, `sql`, `t5`, `tensorflow`, `transformers` (19/23)
- ❌ Missing: `apache spark`, `communication`, `scikit-learn`, `spark` (4 gaps)

---

## 📈 Charts Generated

1. **chart1_rankings.png** — Horizontal bar chart of candidate scores per role
2. **chart2_score_breakdown.png** — Grouped bars showing TF-IDF / Skill / Exp / Edu per candidate
3. **chart3_heatmap.png** — Full candidate × role fit matrix (colour-coded)
4. **chart4_skill_frequency.png** — Top 10 most common skills in the candidate pool
5. **chart5_scatter.png** — Skill match % vs composite score (all roles, all candidates)

---

## 🌐 Interactive Dashboard

Open `resume_screener_dashboard.html` in any browser:
- Switch between 4 job roles
- Click any candidate for detailed profile
- See score breakdown, matched skills, missing skills
- View skill frequency chart for the pool

No server required — fully self-contained HTML/CSS/JS.

---

## 📦 Dataset

This project uses **synthetic resumes** modelled on realistic Indian ML/DS job market profiles. Candidates span:
- Senior roles (4–6 years experience)
- Mid-level roles (2–3 years)
- Fresh graduates / interns

To use real data: replace `RESUMES` in `data/resumes.py` with parsed resume text from:
- [Kaggle Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset)
- [Job Description Dataset](https://www.kaggle.com/datasets/ravindrasinghrana/job-description-dataset)

---

## 🔮 Possible Extensions

- PDF resume parsing (`pdfplumber` / `pdfminer`)
- BERT-based semantic similarity (replace TF-IDF)
- Skill weighting (must-have vs nice-to-have)
- Web UI with Flask/FastAPI
- Export shortlisted candidates to CSV / email

---

## 👤 Author

Built for **Future Interns — ML Task 3 (2026)**  
Share your results: tag [@FutureInterns](https://www.linkedin.com/company/future-interns/) on LinkedIn

---

*RecruitIQ — Making hiring smarter, one vector at a time.*
