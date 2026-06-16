import os
import re
import io
import json
import time
from datetime import datetime
from pathlib import Path

import streamlit as st
import plotly.graph_objects as go
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import google.generativeai as genai
from pypdf import PdfReader
from docx import Document


SKILL_VOCABULARY = [
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
    "ruby", "php", "swift", "kotlin", "scala", "r", "matlab", "perl", "dart",
    "html", "css", "sass", "tailwind", "bootstrap",
    "react", "angular", "vue", "svelte", "next.js", "nuxt", "redux", "jquery",
    "node.js", "express", "django", "flask", "fastapi", "spring", "spring boot",
    "rails", "laravel", "asp.net", ".net", "graphql", "rest", "rest api", "grpc",
    "sql", "mysql", "postgresql", "postgres", "sqlite", "mongodb", "redis",
    "cassandra", "dynamodb", "elasticsearch", "snowflake", "bigquery", "redshift",
    "aws", "azure", "gcp", "google cloud", "heroku", "digitalocean", "vercel",
    "netlify", "firebase", "cloudflare",
    "docker", "kubernetes", "terraform", "ansible", "jenkins", "github actions",
    "gitlab ci", "circleci", "travis", "ci/cd", "devops", "linux", "unix", "bash",
    "shell scripting",
    "git", "github", "gitlab", "bitbucket", "jira", "confluence", "slack",
    "machine learning", "deep learning", "neural networks", "nlp",
    "natural language processing", "computer vision", "data science",
    "data analysis", "data engineering", "data visualization", "etl",
    "tensorflow", "pytorch", "keras", "scikit-learn", "sklearn", "pandas",
    "numpy", "scipy", "matplotlib", "seaborn", "plotly", "tableau", "power bi",
    "excel", "spark", "hadoop", "kafka", "airflow", "dbt",
    "agile", "scrum", "kanban", "tdd", "bdd", "oop", "functional programming",
    "design patterns", "system design", "microservices", "monolith",
    "serverless", "event driven", "ddd",
    "communication", "leadership", "teamwork", "problem solving",
    "critical thinking", "collaboration", "mentoring", "presentation",
    "stakeholder management", "project management", "product management",
    "selenium", "cypress", "jest", "mocha", "pytest", "junit", "playwright",
    "cucumber",
    "figma", "sketch", "adobe xd", "photoshop", "illustrator",
    "cybersecurity", "penetration testing", "owasp", "encryption", "oauth",
    "jwt", "saml", "sso",
    "blockchain", "solidity", "ethereum", "web3",
    "android", "ios", "react native", "flutter", "xamarin",
    "websocket", "webrtc", "rabbitmq", "celery", "nginx", "apache",
    "openai", "llm", "langchain", "rag", "prompt engineering", "embeddings",
    "vector database", "pinecone", "huggingface",
]

SKILL_VOCABULARY = sorted(set(s.lower() for s in SKILL_VOCABULARY), key=len, reverse=True)


# ---------- Page setup ----------

st.set_page_config(
    page_title="Skill Gap Analyzer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=DM+Serif+Display&display=swap" rel="stylesheet">
<style>
    /* ── Reset & Base ─────────────────────────────────────── */
    #MainMenu { visibility: hidden; }
    footer     { visibility: hidden; }

    html, body, [class*="css"], .stMarkdown,
    .stTextInput, .stTextArea, .stButton {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    /* ── App background: clean off-white ─────────────────── */
    .stApp {
        background: #f5f6fa;
        color: #1a1d2e;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 4rem;
        max-width: 1320px;
    }

    /* ── Sidebar ──────────────────────────────────────────── */
    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e4e7f0;
    }
    [data-testid="stSidebar"] h3 {
        font-size: 15px;
        font-weight: 700;
        color: #1a1d2e;
        letter-spacing: -0.2px;
        margin-bottom: 12px;
    }

    /* Sidebar collapse button */
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="collapsedControl"] {
        background: #f0f0ff !important;
        border: 1px solid #c7b8ff !important;
        border-radius: 10px !important;
        color: #5b4cdb !important;
    }

    /* ── Hero ─────────────────────────────────────────────── */
    .hero {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 45%, #a21caf 100%);
        border-radius: 24px;
        padding: 44px 48px;
        margin-bottom: 28px;
        position: relative;
        overflow: hidden;
        box-shadow: 0 12px 40px rgba(79,70,229,0.22), 0 4px 16px rgba(0,0,0,0.06);
    }
    .hero::after {
        content: "";
        position: absolute;
        right: -80px; top: -80px;
        width: 320px; height: 320px;
        background: radial-gradient(circle, rgba(255,255,255,0.10) 0%, transparent 70%);
        pointer-events: none;
    }
    .hero h1 {
        margin: 0 0 12px 0;
        font-family: 'DM Serif Display', Georgia, serif;
        font-size: 42px;
        font-weight: 400;
        letter-spacing: -0.5px;
        color: #ffffff;
        line-height: 1.15;
        position: relative;
    }
    .hero p {
        margin: 0;
        color: rgba(255,255,255,0.85);
        font-size: 15px;
        max-width: 680px;
        line-height: 1.75;
        position: relative;
    }
    .hero-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 5px 14px;
        background: rgba(255,255,255,0.18);
        border: 1px solid rgba(255,255,255,0.35);
        border-radius: 999px;
        color: #ffffff;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.4px;
        text-transform: uppercase;
        margin-bottom: 16px;
        position: relative;
        backdrop-filter: blur(6px);
    }
    .hero-pill::before {
        content: "";
        width: 6px; height: 6px;
        border-radius: 50%;
        background: #facc15;
        box-shadow: 0 0 8px #facc15;
        animation: pulse-dot 2s ease-in-out infinite;
    }
    @keyframes pulse-dot {
        0%, 100% { opacity: 1; }
        50%       { opacity: 0.4; }
    }

    /* ── Panel labels ─────────────────────────────────────── */
    .panel-label {
        display: flex;
        align-items: center;
        gap: 9px;
        font-size: 12px;
        font-weight: 700;
        color: #374151;
        margin-bottom: 10px;
        text-transform: uppercase;
        letter-spacing: 1.1px;
    }
    .panel-label .dot {
        width: 9px; height: 9px;
        border-radius: 50%;
        background: #6d28d9;
        box-shadow: 0 0 8px rgba(109,40,217,0.5);
    }
    .panel-label .dot.blue {
        background: #0891b2;
        box-shadow: 0 0 8px rgba(8,145,178,0.5);
    }

    /* ── File uploader & text areas ───────────────────────── */
    [data-testid="stFileUploader"] section,
    .stTextArea textarea,
    .stTextInput input {
        background: #ffffff !important;
        border: 1.5px solid #dde1ec !important;
        border-radius: 12px !important;
        color: #1a1d2e !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .stTextArea textarea:focus,
    .stTextInput input:focus {
        border-color: #6d28d9 !important;
        box-shadow: 0 0 0 3px rgba(109,40,217,0.12) !important;
        outline: none !important;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: #a78bfa !important;
    }
    [data-testid="stFileUploader"] button {
        background: #f5f3ff !important;
        color: #6d28d9 !important;
        border: 1px solid #c4b5fd !important;
        border-radius: 9px !important;
        font-weight: 600 !important;
    }

    /* ── Primary CTA button ───────────────────────────────── */
    .stButton > button[kind="primary"],
    .stButton > button {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 60%, #a21caf 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 13px 26px !important;
        font-weight: 700 !important;
        font-size: 15px !important;
        letter-spacing: 0.3px !important;
        box-shadow: 0 6px 20px rgba(79,70,229,0.35) !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 10px 28px rgba(79,70,229,0.48) !important;
    }
    .stButton > button:active {
        transform: translateY(0) !important;
    }

    /* Sidebar buttons — smaller, outlined style */
    [data-testid="stSidebar"] .stButton > button {
        background: #f5f3ff !important;
        color: #6d28d9 !important;
        border: 1px solid #c4b5fd !important;
        padding: 7px 12px !important;
        font-size: 12px !important;
        font-weight: 600 !important;
        box-shadow: none !important;
        border-radius: 9px !important;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background: #ede9fe !important;
        box-shadow: 0 2px 8px rgba(109,40,217,0.15) !important;
        transform: none !important;
    }

    /* ── Score card ───────────────────────────────────────── */
    .score-card {
        background: #ffffff;
        border: 1.5px solid #e4e7f0;
        border-radius: 20px;
        padding: 32px 20px;
        text-align: center;
        box-shadow: 0 4px 18px rgba(0,0,0,0.06);
    }
    .score-value {
        font-family: 'DM Serif Display', Georgia, serif;
        font-size: 90px;
        font-weight: 400;
        line-height: 1;
        margin: 8px 0;
        letter-spacing: -2px;
    }
    .score-percent {
        font-size: 30px;
        font-weight: 600;
        opacity: 0.65;
        margin-left: 3px;
    }
    .score-label {
        font-size: 11px;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 1.4px;
        font-weight: 700;
    }
    .score-verdict {
        display: inline-block;
        padding: 5px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 13px;
        margin-top: 6px;
    }

    /* ── Section headings ─────────────────────────────────── */
    .section-title {
        display: flex;
        align-items: center;
        gap: 10px;
        font-family: 'Inter', sans-serif;
        font-size: 19px;
        font-weight: 700;
        color: #1a1d2e;
        margin: 8px 0 16px 0;
        letter-spacing: -0.2px;
    }
    .section-title .bar {
        width: 4px;
        height: 22px;
        background: linear-gradient(180deg, #6d28d9, #a21caf);
        border-radius: 4px;
    }

    /* ── Resource cards ───────────────────────────────────── */
    .resource-card {
        background: #ffffff;
        border: 1.5px solid #e4e7f0;
        border-radius: 18px;
        padding: 24px;
        height: 100%;
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        position: relative;
        overflow: hidden;
    }
    .resource-card::before {
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: linear-gradient(90deg, #4f46e5, #7c3aed, #a21caf);
        opacity: 0;
        transition: opacity 0.2s ease;
    }
    .resource-card:hover {
        transform: translateY(-4px);
        border-color: #c4b5fd;
        box-shadow: 0 12px 32px rgba(109,40,217,0.12);
    }
    .resource-card:hover::before { opacity: 1; }
    .resource-type {
        display: inline-block;
        padding: 3px 11px;
        background: #f5f3ff;
        color: #6d28d9;
        border: 1px solid #c4b5fd;
        border-radius: 999px;
        font-size: 10px;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 12px;
    }
    .resource-title {
        font-size: 17px;
        font-weight: 700;
        color: #1a1d2e;
        margin-bottom: 5px;
        line-height: 1.35;
    }
    .resource-provider {
        font-size: 11px;
        color: #9ca3af;
        margin-bottom: 12px;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        font-weight: 600;
    }
    .resource-desc {
        font-size: 13px;
        color: #4b5563;
        line-height: 1.65;
        margin-bottom: 16px;
        min-height: 56px;
    }
    .resource-link {
        color: #6d28d9;
        text-decoration: none;
        font-size: 13px;
        font-weight: 700;
        display: inline-flex;
        align-items: center;
        gap: 4px;
        transition: gap 0.15s ease, color 0.15s ease;
    }
    .resource-link:hover {
        color: #a21caf;
        gap: 9px;
    }

    /* ── History cards in sidebar ─────────────────────────── */
    .history-card {
        background: #fafafa;
        border: 1px solid #e8eaf2;
        border-radius: 11px;
        padding: 11px 13px;
        margin-bottom: 6px;
        font-size: 12px;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
        color: #1a1d2e;
    }
    .history-card:hover {
        border-color: #c4b5fd;
        box-shadow: 0 2px 8px rgba(109,40,217,0.1);
    }

    /* ── Skill badges ─────────────────────────────────────── */
    .badge {
        display: inline-block;
        padding: 4px 11px;
        margin: 3px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        transition: transform 0.12s ease;
    }
    .badge:hover { transform: translateY(-1px); }

    /* ── Empty state ──────────────────────────────────────── */
    .empty-state {
        background: #ffffff;
        border: 1.5px dashed #c4b5fd;
        border-radius: 18px;
        padding: 44px 28px;
        text-align: center;
        color: #6b7280;
        font-size: 15px;
        line-height: 1.75;
    }
    .empty-state strong { color: #6d28d9; }

    /* ── Metrics ──────────────────────────────────────────── */
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1.5px solid #e4e7f0;
        border-radius: 14px;
        padding: 14px 16px;
        transition: border-color 0.2s ease, transform 0.2s ease;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }
    [data-testid="stMetric"]:hover {
        border-color: #c4b5fd;
        transform: translateY(-2px);
    }
    [data-testid="stMetricLabel"] {
        color: #6b7280 !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        font-size: 11px !important;
    }
    [data-testid="stMetricValue"] {
        font-family: 'Inter', sans-serif !important;
        font-weight: 800 !important;
        color: #1a1d2e !important;
        font-size: 30px !important;
    }

    /* ── Progress bar ─────────────────────────────────────── */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #4f46e5 0%, #7c3aed 60%, #a21caf 100%) !important;
    }
    .stProgress > div > div {
        background: #e9e5ff !important;
        border-radius: 999px !important;
    }

    /* ── Streamlit alerts ─────────────────────────────────── */
    [data-testid="stAlert"] {
        border-radius: 12px !important;
    }

    /* ── Expander ─────────────────────────────────────────── */
    [data-testid="stExpander"] summary {
        font-weight: 600;
        color: #374151;
        font-size: 13px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------- Cached resources ----------

@st.cache_resource(show_spinner=False)
def load_embedder():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def configure_gemini():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return None
    genai.configure(api_key=api_key)
    return genai.GenerativeModel("gemini-2.5-flash")


# ---------- File parsing ----------

def parse_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    parts = []
    for page in reader.pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            continue
    return "\n".join(parts).strip()


def parse_docx(file_bytes: bytes) -> str:
    doc = Document(io.BytesIO(file_bytes))
    return "\n".join(p.text for p in doc.paragraphs if p.text).strip()


def parse_uploaded_file(uploaded) -> str:
    if uploaded is None:
        return ""
    name = uploaded.name.lower()
    data = uploaded.read()
    if name.endswith(".pdf"):
        return parse_pdf(data)
    if name.endswith(".docx") or name.endswith(".doc"):
        return parse_docx(data)
    if name.endswith(".txt"):
        return data.decode("utf-8", errors="ignore").strip()
    return ""


# ---------- NLP / scoring ----------

def extract_skills(text: str) -> list:
    if not text:
        return []
    lowered = text.lower()
    found = []
    for skill in SKILL_VOCABULARY:
        pattern = r"(?<![A-Za-z0-9+#.])" + re.escape(skill) + r"(?![A-Za-z0-9+#.])"
        if re.search(pattern, lowered):
            found.append(skill)
    return sorted(set(found))


def compute_similarity(resume: str, jd: str) -> float:
    model = load_embedder()
    embeddings = model.encode([resume, jd])
    score = float(cosine_similarity([embeddings[0]], [embeddings[1]])[0][0])
    score = max(0.0, min(1.0, score))
    return round(score * 100, 1)


def build_chart(matched: list, missing: list) -> go.Figure:
    skills = matched + missing
    statuses = ["Matched"] * len(matched) + ["Missing"] * len(missing)
    colors = ["#22c55e"] * len(matched) + ["#ef4444"] * len(missing)

    fig = go.Figure(
        data=[
            go.Bar(
                y=skills,
                x=[1] * len(skills),
                orientation="h",
                marker=dict(color=colors, line=dict(width=0)),
                text=statuses,
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="white", size=12, family="Inter"),
                hovertemplate="<b>%{y}</b><br>%{text}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        height=max(280, 32 * len(skills) + 80),
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#374151", family="Inter"),
        showlegend=False,
        xaxis=dict(visible=False, range=[0, 1]),
        yaxis=dict(
            autorange="reversed",
            tickfont=dict(size=13, color="#374151", family="Inter"),
        ),
        bargap=0.38,
    )
    return fig


def get_roadmap(missing_skills: list, resume: str = "", jd: str = "") -> dict:
    model = configure_gemini()
    if model is None:
        return {"gaps": [], "resources": []}

    if missing_skills:
        gap_instruction = (
            f"The candidate is missing these skills for the role: {', '.join(missing_skills)}."
        )
    else:
        gap_instruction = (
            "Compare the resume and job description below and identify the top 3–5 most "
            "important skills, tools, or qualifications the job requires that are NOT "
            "evident in the resume.\n\n"
            f"RESUME:\n{resume[:4000]}\n\nJOB DESCRIPTION:\n{jd[:4000]}"
        )

    prompt = (
        f"{gap_instruction}\n\n"
        "Return a JSON object with two keys:\n"
        "1. \"gaps\": an array of the missing skill names (strings).\n"
        "2. \"resources\": an array of exactly 3 free learning resources covering "
        "those gaps. Each resource is an object with keys: title (string), "
        "provider (string), url (string — a real, working link), "
        "type (one of 'Course', 'Documentation', 'Video', 'Book', 'Tutorial'), "
        "description (one short sentence).\n\n"
        "Return ONLY the JSON object. No markdown. No commentary."
    )
    try:
        response = model.generate_content(
            prompt,
            generation_config={
                "response_mime_type": "application/json",
                "temperature": 0.4,
            },
        )
        text = (response.text or "").strip()
        if not text:
            return {"gaps": [], "resources": []}
        data = json.loads(text)
        if isinstance(data, dict):
            return {
                "gaps": data.get("gaps", []) or [],
                "resources": (data.get("resources", []) or [])[:3],
            }
        if isinstance(data, list):
            return {"gaps": missing_skills, "resources": data[:3]}
        return {"gaps": [], "resources": []}
    except Exception as e:
        st.error(f"Could not generate roadmap: {type(e).__name__}: {e}")
        return {"gaps": [], "resources": []}


# ---------- UI helpers ----------

def render_badge(label: str, kind: str) -> str:
    if kind == "matched":
        color, bg, border = "#15803d", "rgba(34,197,94,0.12)", "rgba(34,197,94,0.35)"
    else:
        color, bg, border = "#b91c1c", "rgba(239,68,68,0.10)", "rgba(239,68,68,0.35)"
    return (
        f"<span class='badge' style='background:{bg};color:{color};"
        f"border:1px solid {border};'>{label}</span>"
    )


def _load_analysis_callback(item):
    st.session_state["loaded_analysis"] = item


def _clear_history_callback():
    st.session_state["history"] = []
    st.session_state.pop("loaded_analysis", None)
    save_history_to_disk([])


def render_hero():
    st.markdown(
        """
        <div class="hero">
            <div class="hero-pill">AI-Powered Career Tool</div>
            <h1>Skill Gap Analyzer</h1>
            <p>Upload your resume and paste a job description to get an instant match score,
            a visual breakdown of matched and missing skills, and a free, personalized
            learning roadmap powered by Google Gemini.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_history_sidebar():
    with st.sidebar:
        st.markdown("### 📊 Analysis History")
        history = st.session_state.get("history", [])

        if not history:
            st.markdown(
                "<div style='color:#9ca3af;font-size:12px;padding:10px 0;line-height:1.6;'>"
                "Your past analyses will appear here once you run your first match.</div>",
                unsafe_allow_html=True,
            )
        else:
            st.caption(f"{len(history)} saved analysis{'es' if len(history) != 1 else ''}")
            for i, item in enumerate(reversed(history)):
                idx = len(history) - 1 - i
                color = (
                    "#15803d" if item["score"] >= 70
                    else "#b45309" if item["score"] >= 40
                    else "#b91c1c"
                )
                st.markdown(
                    f"""
                    <div class="history-card">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <span style="color:#9ca3af;font-size:11px;">{item["timestamp"]}</span>
                            <span style="color:{color};font-weight:800;font-size:14px;">{item["score"]}%</span>
                        </div>
                        <div style="color:#1a1d2e;margin-top:6px;font-weight:600;font-size:13px;">{item["label"]}</div>
                        <div style="color:#6b7280;margin-top:4px;font-size:11px;">
                            <span style="color:#15803d;">✓ {item["matched"]}</span>
                            &nbsp;·&nbsp;
                            <span style="color:#b91c1c;">✗ {item["missing"]}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.button(
                    "View analysis",
                    key=f"view_hist_{idx}",
                    use_container_width=True,
                    on_click=_load_analysis_callback,
                    args=(item,),
                )
                st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)

            st.button(
                "🗑️  Clear history",
                use_container_width=True,
                on_click=_clear_history_callback,
            )

        st.divider()
        st.markdown("### ℹ️ About")
        st.markdown(
            "<div style='font-size:12px;color:#6b7280;line-height:1.75;'>"
            "<strong style='color:#374151;'>Embeddings</strong><br>all-MiniLM-L6-v2<br><br>"
            "<strong style='color:#374151;'>Roadmap AI</strong><br>Google Gemini 2.5 Flash"
            "</div>",
            unsafe_allow_html=True,
        )


# ---------- History persistence ----------

HISTORY_FILE = Path(".streamlit") / "history.json"


def load_history_from_disk() -> list:
    try:
        if HISTORY_FILE.exists():
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data
    except Exception:
        pass
    return []


def save_history_to_disk(history: list) -> None:
    try:
        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
    except Exception as e:
        # Non-fatal; history still lives in session state
        print(f"[history] could not persist: {e}")


def ensure_history_loaded():
    """Load history from disk into session_state once per session."""
    if "history" not in st.session_state:
        st.session_state["history"] = load_history_from_disk()


def save_to_history(
    label: str, score: float, matched: int, missing: int, analysis: dict
):
    ensure_history_loaded()
    st.session_state["history"].append(
        {
            "timestamp": datetime.now().strftime("%b %d, %H:%M"),
            "label": label[:50] + ("…" if len(label) > 50 else ""),
            "score": score,
            "matched": matched,
            "missing": missing,
            "analysis": analysis,
        }
    )
    st.session_state["history"] = st.session_state["history"][-20:]
    save_history_to_disk(st.session_state["history"])


# ---------- Main ----------

def main():
    ensure_history_loaded()
    render_hero()
    render_history_sidebar()

    # Restore a previously saved analysis if requested
    loaded = st.session_state.pop("loaded_analysis", None)
    if loaded:
        st.markdown(
            f"""
            <div style='display:flex;align-items:center;gap:10px;padding:12px 18px;
                background:#f5f3ff;border:1.5px solid #c4b5fd;
                border-radius:12px;margin-bottom:18px;'>
                <span style='font-size:14px;color:#6d28d9;font-weight:600;'>
                    📂 Viewing saved analysis:
                    <span style='color:#1a1d2e;'>{loaded.get("label", "Untitled")}</span>
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_results(loaded["analysis"])
        return

    left, right = st.columns(2, gap="large")

    with left:
        st.markdown(
            "<div class='panel-label'><span class='dot'></span> Your Resume</div>",
            unsafe_allow_html=True,
        )
        resume_file = st.file_uploader(
            "Upload resume (PDF, DOCX, or TXT)",
            type=["pdf", "docx", "doc", "txt"],
            key="resume_file",
            label_visibility="collapsed",
        )
        with st.expander("…or paste resume text instead"):
            resume_text_paste = st.text_area(
                "Resume text",
                height=180,
                key="resume_paste",
                placeholder="Paste your resume text here…",
                label_visibility="collapsed",
            )

    with right:
        st.markdown(
            "<div class='panel-label'><span class='dot blue'></span> Job Description</div>",
            unsafe_allow_html=True,
        )
        jd = st.text_area(
            "Paste the job description",
            height=320,
            key="jd_input",
            placeholder="Paste the full job description here — including requirements, "
                        "responsibilities, and preferred qualifications.",
            label_visibility="collapsed",
        )
        jd_label = st.text_input(
            "Job title (optional, for history)",
            placeholder="e.g. Senior Backend Engineer at Acme",
            key="jd_label",
        )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    analyze = st.button("🚀  Analyze Match", type="primary", use_container_width=True)

    if not analyze:
        st.markdown(
            """
            <div class="empty-state">
                Upload your resume and paste a job description above, then hit
                <strong>Analyze Match</strong> to get your score, skill breakdown,
                and a personalized learning roadmap.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Resolve resume text from file upload or pasted text
    resume = ""
    source_note = ""
    if resume_file is not None:
        try:
            resume = parse_uploaded_file(resume_file)
            source_note = f"📎 {resume_file.name}"
        except Exception as e:
            st.error(f"Could not read the uploaded file: {e}")
            return
        if not resume.strip():
            st.error(
                "No text could be extracted from the uploaded file. "
                "Try a different file or paste your resume text instead."
            )
            return
    elif resume_text_paste.strip():
        resume = resume_text_paste.strip()
        source_note = "📝 Pasted text"

    if not resume.strip() or not jd.strip():
        st.error("Please provide both a resume (file or pasted text) and a job description.")
        return

    with st.spinner("🧠 Reading documents and computing match…"):
        resume_skills = set(extract_skills(resume))
        jd_skills = set(extract_skills(jd))
        matched = sorted(resume_skills & jd_skills)
        missing = sorted(jd_skills - resume_skills)
        extra = sorted(resume_skills - jd_skills)
        score = compute_similarity(resume, jd)

    with st.spinner("✨ Generating your learning roadmap…"):
        roadmap = get_roadmap(missing, resume=resume, jd=jd)

    analysis = {
        "score": score,
        "matched": matched,
        "missing": missing,
        "extra": extra,
        "roadmap": roadmap,
        "source_note": source_note,
        "label": jd_label or "Untitled analysis",
    }

    label = (
        jd_label.strip()
        or (jd[:60] + "…" if len(jd) > 60 else jd)
        or "Untitled analysis"
    )
    save_to_history(label, score, len(matched), len(missing), analysis)

    render_results(analysis)


def render_results(analysis: dict):
    score = analysis["score"]
    matched = analysis["matched"]
    missing = analysis["missing"]
    extra = analysis["extra"]
    roadmap = analysis["roadmap"]
    source_note = analysis.get("source_note", "")

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

    if source_note:
        st.caption(f"Source: {source_note}")

    # Score card + stats
    score_col, stats_col = st.columns([1, 2], gap="large")

    with score_col:
        if score >= 70:
            score_color = "#15803d"
            score_bg = "rgba(34,197,94,0.10)"
            verdict = "Strong Match"
        elif score >= 40:
            score_color = "#b45309"
            score_bg = "rgba(251,191,36,0.12)"
            verdict = "Partial Match"
        else:
            score_color = "#b91c1c"
            score_bg = "rgba(239,68,68,0.10)"
            verdict = "Significant Gap"

        st.markdown(
            f"""
            <div class="score-card">
                <div class="score-label">Overall Match Score</div>
                <div class="score-value" style="color:{score_color};">
                    {int(score)}<span class="score-percent">%</span>
                </div>
                <div class="score-verdict"
                     style="background:{score_bg};color:{score_color};
                            border:1.5px solid {score_color}30;">
                    {verdict}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        st.progress(score / 100)

    with stats_col:
        st.markdown(
            "<div class='section-title'><span class='bar'></span>Skills Overview</div>",
            unsafe_allow_html=True,
        )
        m_col, miss_col, ex_col = st.columns(3)
        m_col.metric("✓ Matched", len(matched))
        miss_col.metric("✗ Missing", len(missing))
        ex_col.metric("+ Extra", len(extra),
                      help="Skills in your resume not required by this job")

        if matched:
            st.markdown("**Matched skills**")
            st.markdown(
                "".join(render_badge(s, "matched") for s in matched),
                unsafe_allow_html=True,
            )
        if missing:
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            st.markdown("**Missing skills**")
            st.markdown(
                "".join(render_badge(s, "missing") for s in missing),
                unsafe_allow_html=True,
            )

    # Skill chart
    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='section-title'><span class='bar'></span>Skill Match Breakdown</div>",
        unsafe_allow_html=True,
    )
    if matched or missing:
        st.plotly_chart(
            build_chart(matched, missing),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    else:
        st.info("No recognizable skills were detected in the provided text.")

    # Learning roadmap
    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='section-title'><span class='bar'></span>📚 Your Learning Roadmap</div>",
        unsafe_allow_html=True,
    )

    ai_gaps = roadmap.get("gaps", [])
    resources = roadmap.get("resources", [])
    display_gaps = missing if missing else ai_gaps

    if display_gaps:
        st.write(
            f"We found **{len(display_gaps)}** skill gap(s). "
            "Here are free resources to help you close them:"
        )
        if not missing and ai_gaps:
            st.markdown(
                "**AI-identified gaps:** "
                + "".join(render_badge(g, "missing") for g in ai_gaps),
                unsafe_allow_html=True,
            )
    else:
        st.success(
            "✨ No significant skill gaps detected — you're well aligned for this role!"
        )

    if not resources:
        if display_gaps:
            st.warning(
                "The roadmap could not be generated this time. "
                "Please try clicking Analyze Match again."
            )
        return

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    cards = st.columns(min(3, len(resources)), gap="medium")
    for col, res in zip(cards, resources):
        title = res.get("title", "Untitled resource")
        provider = res.get("provider", "")
        url = res.get("url", "")
        rtype = res.get("type", "Resource")
        desc = res.get("description", "")
        link_html = (
            f'<a href="{url}" target="_blank" class="resource-link">Open resource →</a>'
            if url
            else ""
        )
        col.markdown(
            f"""
            <div class="resource-card">
                <div class="resource-type">{rtype}</div>
                <div class="resource-title">{title}</div>
                <div class="resource-provider">{provider}</div>
                <div class="resource-desc">{desc}</div>
                {link_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()