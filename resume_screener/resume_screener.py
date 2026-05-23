"""
resume_screener.py
==================
Core ML Resume Screening Engine
- Text preprocessing (NLTK)
- Skill extraction (keyword matching + NLP)
- TF-IDF vectorization + Cosine Similarity scoring
- Candidate ranking with skill gap analysis
"""

import re
import json
import math
from collections import Counter, defaultdict

import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

# ─── COMPREHENSIVE SKILL TAXONOMY ──────────────────────────────────────────
SKILL_TAXONOMY = {
    "programming_languages": [
        "python", "r", "java", "scala", "c++", "c", "go", "golang", "bash",
        "javascript", "typescript", "sql", "matlab", "julia", "rust"
    ],
    "ml_frameworks": [
        "tensorflow", "pytorch", "keras", "scikit-learn", "sklearn", "xgboost",
        "lightgbm", "catboost", "jax", "mxnet", "caffe"
    ],
    "nlp_tools": [
        "spacy", "nltk", "hugging face", "transformers", "gensim", "bert",
        "gpt", "t5", "roberta", "llama", "mistral", "word2vec", "fasttext"
    ],
    "data_tools": [
        "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly",
        "bokeh", "tableau", "power bi", "looker", "excel"
    ],
    "big_data": [
        "apache spark", "spark", "hadoop", "kafka", "hive", "hbase",
        "flink", "storm", "pig", "mapreduce"
    ],
    "cloud_platforms": [
        "aws", "gcp", "azure", "sagemaker", "vertex ai", "azure ml",
        "s3", "ec2", "bigquery", "redshift", "databricks"
    ],
    "mlops_tools": [
        "docker", "kubernetes", "mlflow", "airflow", "kubeflow", "dvc",
        "seldon", "bentoml", "feast", "terraform", "jenkins", "github actions",
        "prometheus", "grafana", "weights & biases", "wandb"
    ],
    "databases": [
        "postgresql", "mysql", "mongodb", "cassandra", "redis", "elasticsearch",
        "sqlite", "oracle", "dynamodb"
    ],
    "cv_tools": [
        "opencv", "yolo", "resnet", "vgg", "inception", "efficientnet",
        "object detection", "image classification", "cnn"
    ],
    "soft_skills": [
        "leadership", "communication", "teamwork", "problem solving",
        "mentoring", "collaboration", "agile", "scrum"
    ]
}

# Flat skill list for fast lookup
ALL_SKILLS = {}
for category, skills in SKILL_TAXONOMY.items():
    for skill in skills:
        ALL_SKILLS[skill] = category


class TextPreprocessor:
    """Clean and normalize resume/JD text."""

    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        # Keep these tech terms even if they look like stopwords
        self.keep_words = {"r", "c", "go"}

    def clean(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r'[^\w\s\+\#]', ' ', text)   # keep +, # for C++, C#
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def tokenize_and_lemmatize(self, text: str) -> list:
        tokens = word_tokenize(self.clean(text))
        result = []
        for tok in tokens:
            if tok in self.keep_words:
                result.append(tok)
            elif tok not in self.stop_words and len(tok) > 1:
                result.append(self.lemmatizer.lemmatize(tok))
        return result

    def processed_text(self, text: str) -> str:
        return ' '.join(self.tokenize_and_lemmatize(text))


class SkillExtractor:
    """Extract skills from text using keyword matching."""

    def __init__(self):
        self.preprocessor = TextPreprocessor()

    def extract(self, text: str) -> dict:
        """Returns dict: {category: [matched_skills]}"""
        text_lower = text.lower()
        found = defaultdict(list)

        for skill, category in ALL_SKILLS.items():
            # Multi-word skills
            if ' ' in skill:
                if skill in text_lower:
                    found[category].append(skill)
            else:
                # Whole-word match
                pattern = r'\b' + re.escape(skill) + r'\b'
                if re.search(pattern, text_lower):
                    found[category].append(skill)

        return dict(found)

    def flat_skills(self, text: str) -> list:
        extracted = self.extract(text)
        return [s for skills in extracted.values() for s in skills]

    def skill_count(self, text: str) -> int:
        return len(self.flat_skills(text))


class ResumeScorer:
    """
    Multi-dimensional scoring:
      1. TF-IDF Cosine Similarity (semantic match)
      2. Skill overlap score
      3. Experience weight bonus
      4. Education bonus
    """

    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.skill_extractor = SkillExtractor()
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True
        )

    def _experience_bonus(self, text: str) -> float:
        """Estimate years of experience from text."""
        text_lower = text.lower()
        # Look for patterns like "4 years", "5+ years"
        patterns = [
            r'(\d+)\+?\s*years?\s+(?:of\s+)?experience',
            r'(\d+)\+?\s*years?\s+(?:in|as|with)',
        ]
        years = []
        for pat in patterns:
            matches = re.findall(pat, text_lower)
            years.extend([int(m) for m in matches])

        if not years:
            return 0.0
        max_years = min(max(years), 10)  # cap at 10
        return max_years / 10.0  # normalized 0–1

    def _education_bonus(self, text: str) -> float:
        """Score based on education level."""
        text_lower = text.lower()
        if any(kw in text_lower for kw in ['phd', 'ph.d', 'doctorate']):
            return 1.0
        if any(kw in text_lower for kw in ['m.tech', 'mtech', 'm.s.', 'ms ', 'm.e.', 'mba', 'master']):
            return 0.75
        if any(kw in text_lower for kw in ['b.tech', 'btech', 'b.e.', 'b.sc', 'bsc', 'bachelor', 'b.com']):
            return 0.5
        return 0.25

    def _skill_overlap_score(self, resume_text: str, jd_text: str) -> tuple:
        """Returns (score, matched_skills, missing_skills)"""
        jd_skills = set(self.skill_extractor.flat_skills(jd_text))
        resume_skills = set(self.skill_extractor.flat_skills(resume_text))

        if not jd_skills:
            return 0.5, [], []

        matched = jd_skills & resume_skills
        missing = jd_skills - resume_skills

        score = len(matched) / len(jd_skills)
        return score, sorted(matched), sorted(missing)

    def score_candidates(self, resumes: list, job_description: str) -> pd.DataFrame:
        """
        Score all resumes against a job description.
        Returns a sorted DataFrame with scores and insights.
        """
        # Preprocess all texts
        jd_processed = self.preprocessor.processed_text(job_description)
        resume_processed = [
            self.preprocessor.processed_text(r['text']) for r in resumes
        ]

        # TF-IDF vectorization
        all_texts = [jd_processed] + resume_processed
        tfidf_matrix = self.vectorizer.fit_transform(all_texts)
        jd_vector = tfidf_matrix[0]
        resume_vectors = tfidf_matrix[1:]

        # Cosine similarity scores
        cos_scores = cosine_similarity(resume_vectors, jd_vector).flatten()

        records = []
        for i, resume in enumerate(resumes):
            # Component scores
            tfidf_score = float(cos_scores[i])
            skill_score, matched_skills, missing_skills = self._skill_overlap_score(
                resume['text'], job_description
            )
            exp_bonus = self._experience_bonus(resume['text'])
            edu_bonus = self._education_bonus(resume['text'])

            # Weighted composite score
            composite = (
                0.40 * tfidf_score +
                0.35 * skill_score +
                0.15 * exp_bonus +
                0.10 * edu_bonus
            )

            # All extracted skills from resume
            all_resume_skills = self.skill_extractor.flat_skills(resume['text'])

            records.append({
                "id": resume['id'],
                "name": resume['name'],
                "email": resume['email'],
                "composite_score": round(composite * 100, 1),
                "tfidf_similarity": round(tfidf_score * 100, 1),
                "skill_match_pct": round(skill_score * 100, 1),
                "experience_score": round(exp_bonus * 100, 1),
                "education_score": round(edu_bonus * 100, 1),
                "matched_skills": matched_skills,
                "missing_skills": missing_skills,
                "all_resume_skills": all_resume_skills,
                "total_skills_found": len(all_resume_skills),
                "jd_skills_matched": len(matched_skills),
                "jd_skills_missing": len(missing_skills),
            })

        df = pd.DataFrame(records)
        df = df.sort_values('composite_score', ascending=False).reset_index(drop=True)
        df['rank'] = df.index + 1

        return df

    def generate_report(self, df: pd.DataFrame, job_title: str) -> dict:
        """Generate a structured screening report."""
        report = {
            "job_title": job_title,
            "total_candidates": len(df),
            "shortlisted": df[df['composite_score'] >= 50].shape[0],
            "top_candidates": [],
            "skill_frequency": {},
            "summary": ""
        }

        # Skill frequency across all candidates
        all_skills = []
        for skills in df['all_resume_skills']:
            all_skills.extend(skills)
        report['skill_frequency'] = dict(Counter(all_skills).most_common(15))

        # Top candidate details
        for _, row in df.head(5).iterrows():
            report['top_candidates'].append({
                "rank": int(row['rank']),
                "name": row['name'],
                "score": float(row['composite_score']),
                "skill_match": float(row['skill_match_pct']),
                "matched_skills": row['matched_skills'][:8],
                "missing_skills": row['missing_skills'][:5],
            })

        # Summary
        top = df.iloc[0]
        report['summary'] = (
            f"Screened {len(df)} candidates for {job_title}. "
            f"{report['shortlisted']} candidates meet ≥50% match threshold. "
            f"Top candidate: {top['name']} with {top['composite_score']}% overall fit. "
            f"Most common skill across candidates: {list(report['skill_frequency'].keys())[0] if report['skill_frequency'] else 'N/A'}."
        )

        return report


def run_screening(resumes, job_descriptions):
    """Run full screening pipeline and return results."""
    scorer = ResumeScorer()
    results = {}

    for jd_key, jd_data in job_descriptions.items():
        print(f"\n{'='*60}")
        print(f"JOB ROLE: {jd_data['title']}")
        print(f"{'='*60}")

        df = scorer.score_candidates(resumes, jd_data['text'])
        report = scorer.generate_report(df, jd_data['title'])

        results[jd_key] = {
            "dataframe": df,
            "report": report,
            "job_title": jd_data['title']
        }

        # Console output
        print(f"\nRANKINGS:")
        print(f"{'Rank':<5} {'Name':<20} {'Score':<8} {'Skill%':<10} {'Skills Found':<14} {'Missing'}")
        print("-" * 75)
        for _, row in df.iterrows():
            status = "✅ SHORTLIST" if row['composite_score'] >= 50 else "❌ Reject"
            print(f"{row['rank']:<5} {row['name']:<20} {row['composite_score']:<8} "
                  f"{row['skill_match_pct']:<10} {row['jd_skills_matched']:<14} "
                  f"{row['jd_skills_missing']}")

        print(f"\n📊 SUMMARY: {report['summary']}")

    return results


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/home/claude/resume_screener')
    from data.resumes import RESUMES, JOB_DESCRIPTIONS

    results = run_screening(RESUMES, JOB_DESCRIPTIONS)
    print("\n✅ Screening complete!")
