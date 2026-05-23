"""
ML Resume Screening System — Full Analysis
==========================================
Generates charts, skill gap analysis, and exportable report.
Run this script to reproduce all results.
"""

import sys, os, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns

from data.resumes import RESUMES, JOB_DESCRIPTIONS
from resume_screener import ResumeScorer

# ── Colors ──────────────────────────────────────────────────
BG      = '#0a0c10'
BG2     = '#0f1219'
CARD    = '#111520'
BORDER  = '#1e2638'
BLUE    = '#5b8cff'
PURPLE  = '#7c5bff'
TEAL    = '#5bffe0'
GREEN   = '#22d46a'
RED     = '#ff5b7a'
YELLOW  = '#ffcc5b'
TEXT    = '#e8edf7'
TEXT2   = '#8a94b0'
TEXT3   = '#555f7a'

PALETTE = [BLUE, PURPLE, TEAL, GREEN, YELLOW, RED, '#ff9f5b', '#c45bff']

def style_ax(ax, title='', xlabel='', ylabel=''):
    ax.set_facecolor(CARD)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.spines['bottom'].set_color(BORDER)
    ax.spines['left'].set_color(BORDER)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if title:  ax.set_title(title, color=TEXT, fontsize=11, fontweight='bold', pad=10)
    if xlabel: ax.set_xlabel(xlabel, color=TEXT2, fontsize=9)
    if ylabel: ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
    ax.yaxis.label.set_color(TEXT2)
    ax.xaxis.label.set_color(TEXT2)

# ── Run screening ────────────────────────────────────────────
print("Running ML screening pipeline...")
scorer = ResumeScorer()
results = {}
dfs = {}

for jd_key, jd_data in JOB_DESCRIPTIONS.items():
    df = scorer.score_candidates(RESUMES, jd_data['text'])
    report = scorer.generate_report(df, jd_data['title'])
    results[jd_key] = {'df': df, 'report': report, 'title': jd_data['title'], 'company': jd_data['company']}
    dfs[jd_key] = df
    print(f"  ✓ {jd_data['title']}: top={df.iloc[0]['name']} ({df.iloc[0]['composite_score']}%)")

out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
os.makedirs(out_dir, exist_ok=True)

# ════════════════════════════════════════════════════════════
# CHART 1 — Candidate Rankings per Job Role (4 subplots)
# ════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(16, 10), facecolor=BG)
fig.suptitle('Candidate Rankings by Job Role', color=TEXT, fontsize=16, fontweight='bold', y=0.98)

for ax, (jd_key, res) in zip(axes.flat, results.items()):
    df = res['df']
    names  = df['name'].str.split().str[0]   # first names for brevity
    scores = df['composite_score']
    colors = [GREEN if s >= 50 else YELLOW if s >= 30 else RED for s in scores]

    bars = ax.barh(range(len(names)), scores, color=colors, height=0.6,
                   edgecolor='none', zorder=3)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9, color=TEXT)
    ax.invert_yaxis()
    ax.axvline(50, color=GREEN, linewidth=1, linestyle='--', alpha=0.5, zorder=4)
    ax.axvline(30, color=YELLOW, linewidth=1, linestyle='--', alpha=0.4, zorder=4)
    ax.set_xlim(0, 80)
    ax.grid(axis='x', color=BORDER, linewidth=0.5, zorder=0)
    style_ax(ax, title=res['title'], xlabel='Overall Fit Score (%)')

    for i, (bar, s) in enumerate(zip(bars, scores)):
        ax.text(bar.get_width() + 1, i, f'{s}%',
                va='center', ha='left', color=TEXT2, fontsize=8,
                fontfamily='monospace')

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig(f'{out_dir}/chart1_rankings.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()
print("✓ Chart 1 saved: candidate_rankings.png")

# ════════════════════════════════════════════════════════════
# CHART 2 — Score Component Breakdown (Data Scientist role)
# ════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor=BG)

for ax, jd_key in zip(axes, ['data_scientist', 'nlp_engineer']):
    df = dfs[jd_key]
    names = df['name'].str.split().str[0]
    x = np.arange(len(names))
    w = 0.2

    components = [
        ('TF-IDF Sim.', 'tfidf_similarity', BLUE),
        ('Skill Match', 'skill_match_pct', TEAL),
        ('Experience', 'experience_score', YELLOW),
        ('Education', 'education_score', PURPLE),
    ]
    for i, (label, col, color) in enumerate(components):
        bars = ax.bar(x + i*w, df[col], w, label=label, color=color,
                      alpha=0.85, edgecolor='none', zorder=3)

    ax.set_xticks(x + w * 1.5)
    ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8, color=TEXT2)
    ax.set_ylim(0, 110)
    ax.legend(fontsize=8, labelcolor=TEXT2, facecolor=BG2, edgecolor=BORDER, framealpha=0.9)
    ax.grid(axis='y', color=BORDER, linewidth=0.5, zorder=0)
    style_ax(ax, title=f'Score Components — {results[jd_key]["title"]}', ylabel='Score (%)')

plt.tight_layout()
plt.savefig(f'{out_dir}/chart2_score_breakdown.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()
print("✓ Chart 2 saved: score_breakdown.png")

# ════════════════════════════════════════════════════════════
# CHART 3 — Skill Gap Heatmap (all roles × all candidates)
# ════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 7), facecolor=BG)

# Build matrix: candidate × job-role → composite score
all_names = [r['name'] for r in RESUMES]
role_keys  = list(results.keys())
role_labels = [results[k]['title'].replace(' ', '\n') for k in role_keys]

matrix = np.zeros((len(all_names), len(role_keys)))
for j, key in enumerate(role_keys):
    df = dfs[key]
    for i, name in enumerate(all_names):
        row = df[df['name'] == name]
        if not row.empty:
            matrix[i, j] = row.iloc[0]['composite_score']

im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=70)
ax.set_xticks(range(len(role_keys)))
ax.set_xticklabels(role_labels, color=TEXT, fontsize=9)
ax.set_yticks(range(len(all_names)))
ax.set_yticklabels(all_names, color=TEXT, fontsize=9)
ax.set_facecolor(CARD)
ax.tick_params(colors=TEXT2)

for i in range(len(all_names)):
    for j in range(len(role_keys)):
        val = matrix[i, j]
        ax.text(j, i, f'{val:.0f}', ha='center', va='center',
                fontsize=9, color='white' if val < 35 else 'black',
                fontfamily='monospace', fontweight='bold')

cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cbar.ax.tick_params(colors=TEXT2, labelsize=8)
cbar.set_label('Fit Score (%)', color=TEXT2, fontsize=9)
ax.set_title('Candidate × Role Fit Matrix (Overall Score %)', color=TEXT,
             fontsize=13, fontweight='bold', pad=12)
ax.spines[:].set_color(BORDER)

plt.tight_layout()
plt.savefig(f'{out_dir}/chart3_heatmap.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()
print("✓ Chart 3 saved: heatmap.png")

# ════════════════════════════════════════════════════════════
# CHART 4 — Top-10 Skill Frequency (Data Scientist)
# ════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor=BG)

for ax, jd_key in zip(axes, ['data_scientist', 'ml_engineer']):
    freq = results[jd_key]['report']['skill_frequency']
    skills = list(freq.keys())[:10]
    counts = [freq[s] for s in skills]

    bar_colors = [PALETTE[i % len(PALETTE)] for i in range(len(skills))]
    bars = ax.bar(skills, counts, color=bar_colors, edgecolor='none', zorder=3)
    ax.set_xticklabels(skills, rotation=40, ha='right', fontsize=8, color=TEXT2)
    ax.set_ylim(0, max(counts) + 2)
    ax.grid(axis='y', color=BORDER, linewidth=0.5, zorder=0)
    style_ax(ax, title=f'Top Skills in Pool — {results[jd_key]["title"]}',
             ylabel='# Candidates with Skill')
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                str(count), ha='center', va='bottom', color=TEXT2, fontsize=8,
                fontfamily='monospace')

plt.tight_layout()
plt.savefig(f'{out_dir}/chart4_skill_frequency.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()
print("✓ Chart 4 saved: skill_frequency.png")

# ════════════════════════════════════════════════════════════
# CHART 5 — Skill Match vs Composite Score (scatter)
# ════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG)
ax.set_facecolor(CARD)

for jd_key, marker in zip(results.keys(), ['o','s','D','^']):
    df = dfs[jd_key]
    sc = ax.scatter(df['skill_match_pct'], df['composite_score'],
                    s=80, marker=marker, alpha=0.85,
                    label=results[jd_key]['title'], zorder=4)

ax.axhline(50, color=GREEN, linewidth=1.2, linestyle='--', alpha=0.5, label='Shortlist threshold (50%)')
ax.axvline(50, color=YELLOW, linewidth=1.2, linestyle='--', alpha=0.5)
ax.set_xlim(-5, 110)
ax.set_ylim(-2, 75)
ax.grid(color=BORDER, linewidth=0.5, zorder=0)
ax.spines['bottom'].set_color(BORDER)
ax.spines['left'].set_color(BORDER)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_xlabel('Skill Match %', color=TEXT2, fontsize=10)
ax.set_ylabel('Composite Fit Score %', color=TEXT2, fontsize=10)
ax.set_title('Skill Match vs. Overall Fit Score', color=TEXT, fontsize=13, fontweight='bold')
ax.tick_params(colors=TEXT2)
leg = ax.legend(fontsize=8, labelcolor=TEXT2, facecolor=BG2, edgecolor=BORDER, framealpha=0.9)
ax.text(52, 51, '← Shortlist Zone →', color=GREEN, fontsize=8, alpha=0.7)

plt.tight_layout()
plt.savefig(f'{out_dir}/chart5_scatter.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()
print("✓ Chart 5 saved: scatter.png")

# ════════════════════════════════════════════════════════════
# TEXT REPORT — save plain-text summary
# ════════════════════════════════════════════════════════════
lines = []
lines.append("=" * 65)
lines.append("  RECRUITIQ — ML RESUME SCREENING SYSTEM")
lines.append("  By Future Interns · Machine Learning Task 3 (2026)")
lines.append("=" * 65)
lines.append("")
lines.append("METHODOLOGY")
lines.append("-" * 40)
lines.append("1. Text Preprocessing   — NLTK stopword removal + lemmatization")
lines.append("2. TF-IDF Vectorization — n-gram (1,2), max_features=5000")
lines.append("3. Cosine Similarity    — sklearn pairwise (40% weight)")
lines.append("4. Skill Extraction     — 100+ skill taxonomy, regex matching (35%)")
lines.append("5. Experience Bonus     — regex year-of-experience parsing (15%)")
lines.append("6. Education Bonus      — degree-level keyword scoring (10%)")
lines.append("")

for jd_key, res in results.items():
    df = res['df']
    r  = res['report']
    lines.append("=" * 65)
    lines.append(f"  JOB ROLE : {r['job_title']}")
    lines.append(f"  COMPANY  : {res['company']}")
    lines.append("=" * 65)
    lines.append(f"{'Rank':<5} {'Name':<20} {'Score':>7} {'Skill%':>8} {'Skills':>7} {'Status'}")
    lines.append("-" * 60)
    for _, row in df.iterrows():
        status = "✅ SHORTLIST" if row['composite_score'] >= 50 else \
                 "🔍 REVIEW"   if row['composite_score'] >= 30 else "❌ PASS"
        lines.append(
            f"{row['rank']:<5} {row['name']:<20} {row['composite_score']:>6.1f}% "
            f"{row['skill_match_pct']:>7.1f}% {row['total_skills_found']:>6}  {status}"
        )
    lines.append("")
    top = df.iloc[0]
    lines.append(f"  TOP CANDIDATE : {top['name']} — {top['composite_score']}% overall fit")
    lines.append(f"  SHORTLISTED   : {df[df['composite_score']>=50].shape[0]} / {len(df)} candidates")
    lines.append(f"  TOP SKILLS MISSING FOR #1:")
    for s in top['missing_skills'][:5]:
        lines.append(f"    · {s}")
    lines.append("")

report_text = "\n".join(lines)
with open(f'{out_dir}/screening_report.txt', 'w') as f:
    f.write(report_text)

print("✓ Text report saved: screening_report.txt")
print()
print(report_text[:800])
print("\n✅ All outputs saved to:", out_dir)
