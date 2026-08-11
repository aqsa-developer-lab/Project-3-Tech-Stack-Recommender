"""
app.py
------
Streamlit Web UI for the DecodeLabs "Tech Stack Recommender" (Project 3).

A Content-Based Filtering recommender that suggests the Top 3 matching
career paths for a user based on the skills/tools they select, using
TF-IDF vectorization + Cosine Similarity.

Run locally with:
    streamlit run app.py
"""

import streamlit as st
from recommender import TechStackRecommender

# --------------------------------------------------------------------------- #
# Page configuration
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Tech Stack Recommender | DecodeLabs",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Styling — dark "circuit board" theme, custom type scale, match rings
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@400;500&family=Inter:wght@400;500;600&display=swap');

    :root{
        --bg:            #0B0F1A;
        --panel:         #121828;
        --panel-border:  #232C42;
        --accent:        #5EEAD4;   /* circuit teal */
        --accent-2:      #818CF8;   /* signal indigo */
        --text-hi:       #E7ECF7;
        --text-lo:       #9BA5BD;
        --warn:          #FBBF24;
    }

    html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }
    .stApp { background: var(--bg); }

    /* Hide default streamlit chrome clutter */
    #MainMenu, footer, header {visibility: hidden;}

    /* --- Global text-color fix: Streamlit's default markdown/body text -------
       defaults to a light-theme color that is nearly invisible on our dark
       background. Force every generic text element (main area + sidebar) to
       use the high-contrast palette; our specific classes below (with higher
       selector specificity) still override this where needed. --------------- */
    .stApp, .stApp p, .stApp li, .stApp span, .stApp label,
    .stApp div[data-testid="stMarkdownContainer"],
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] li,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] {
        color: var(--text-hi) !important;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 { color: var(--text-hi) !important; }

    h1, h2, h3, .display-font { font-family: 'Space Grotesk', sans-serif !important; color: var(--text-hi); }

    .eyebrow {
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: .18em;
        text-transform: uppercase;
        font-size: 0.72rem;
        color: var(--accent);
        margin-bottom: 0.3rem;
    }

    .hero-title {
        font-size: 2.6rem;
        font-weight: 700;
        line-height: 1.1;
        margin-bottom: 0.4rem;
        background: linear-gradient(90deg, var(--text-hi) 40%, var(--accent) 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-sub { color: var(--text-lo); font-size: 1.02rem; max-width: 640px; }

    /* Section divider styled like a PCB trace */
    .trace {
        height: 1px;
        margin: 1.8rem 0 1.6rem 0;
        background: repeating-linear-gradient(90deg, var(--panel-border) 0 8px, transparent 8px 14px);
    }

    /* Input panel */
    .panel {
        background: var(--panel);
        border: 1px solid var(--panel-border);
        border-radius: 14px;
        padding: 1.4rem 1.5rem;
    }

    /* Recommendation cards */
    .rec-card {
        background: var(--panel);
        border: 1px solid var(--panel-border);
        border-radius: 16px;
        padding: 1.3rem 1.4rem 1.5rem 1.4rem;
        height: 100%;
        position: relative;
        transition: border-color .2s ease, transform .2s ease;
    }
    .rec-card:hover { border-color: var(--accent); transform: translateY(-2px); }

    .rank-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        color: var(--bg);
        background: var(--accent);
        display: inline-block;
        padding: 2px 9px;
        border-radius: 20px;
        font-weight: 600;
        letter-spacing: .05em;
        margin-bottom: 0.7rem;
    }
    .rank-tag.gold { background: var(--accent); }
    .rank-tag.silver { background: var(--accent-2); }
    .rank-tag.bronze { background: var(--warn); }

    .role-name {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.28rem;
        font-weight: 700;
        color: var(--text-hi);
        margin-bottom: 0.15rem;
    }

    .match-row { display:flex; align-items:center; gap:0.7rem; margin: 0.7rem 0 0.9rem 0; }

    .ring {
        --pct: 0;
        width: 54px; height: 54px; border-radius: 50%;
        background: conic-gradient(var(--accent) calc(var(--pct)*1%), #1D2438 0);
        display:flex; align-items:center; justify-content:center;
        flex: none;
    }
    .ring-inner {
        width: 42px; height: 42px; border-radius: 50%;
        background: var(--panel);
        display:flex; align-items:center; justify-content:center;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        color: var(--text-hi);
    }

    .match-label { color: var(--text-lo); font-size: 0.78rem; font-family: 'JetBrains Mono', monospace; }

    .chip-row { display:flex; flex-wrap:wrap; gap:0.4rem; margin-top: 0.4rem; }
    .chip {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        background: #17321F;
        color: var(--accent);
        border: 1px solid #234433;
        padding: 3px 9px;
        border-radius: 6px;
    }
    .chip.gap {
        background: #241827;
        color: var(--text-lo);
        border: 1px solid #322436;
    }

    .section-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: .1em;
        color: var(--text-lo);
        margin: 0.85rem 0 0.35rem 0;
    }

    /* Streamlit widget overrides */
    div[data-baseweb="select"] > div { background-color: #0F1524 !important; border-color: var(--panel-border) !important; }
    .stMultiSelect [data-baseweb="tag"] { background-color: #1B2A3E !important; }
    .stButton>button {
        background: linear-gradient(90deg, var(--accent), var(--accent-2));
        color: #05070C;
        font-weight: 700;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.3rem;
        font-family: 'Space Grotesk', sans-serif;
        letter-spacing: .02em;
        width: 100%;
    }
    .stButton>button:hover { filter: brightness(1.08); color:#05070C; }

    section[data-testid="stSidebar"] { background: #0E1322; border-right: 1px solid var(--panel-border); }

    /* Sidebar pipeline steps */
    .side-step {
        display: flex;
        gap: 0.7rem;
        align-items: flex-start;
        margin-bottom: 0.85rem;
    }
    .side-step .dot {
        flex: none;
        width: 22px; height: 22px;
        border-radius: 50%;
        background: #16233A;
        border: 1px solid var(--panel-border);
        color: var(--accent);
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        font-weight: 600;
        display: flex; align-items: center; justify-content: center;
    }
    .side-step .txt { color: var(--text-hi); font-size: 0.87rem; line-height: 1.35; }
    .side-step code {
        background: #16233A;
        color: var(--accent);
        border: 1px solid var(--panel-border);
        padding: 1px 5px;
        border-radius: 4px;
        font-size: 0.78rem;
    }

    /* Sidebar info panel */
    .side-panel {
        background: var(--panel);
        border: 1px solid var(--panel-border);
        border-radius: 12px;
        padding: 1rem 1.1rem;
        margin-bottom: 1rem;
    }

    /* Hero stat strip */
    .stat-card {
        background: var(--panel);
        border: 1px solid var(--panel-border);
        border-radius: 14px;
        padding: 1rem 1.2rem;
        display: flex;
        flex-direction: column;
        gap: 0.15rem;
    }
    .stat-num {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.9rem;
        font-weight: 700;
        color: var(--accent);
        line-height: 1;
    }
    .stat-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: .08em;
        color: var(--text-lo);
        margin-top: 0.3rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Cache the recommender engine (loads CSV + fits TF-IDF once)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_engine() -> TechStackRecommender:
    engine = TechStackRecommender("raw_skills.csv")
    engine.fit()
    return engine


try:
    engine = get_engine()
except Exception as e:
    st.error(f"⚠️ Failed to load dataset: {e}")
    st.stop()

RANK_META = [
    ("gold", "① BEST MATCH"),
    ("silver", "② STRONG FIT"),
    ("bronze", "③ WORTH EXPLORING"),
]

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown('<div class="eyebrow">DecodeLabs · Internship Project 3</div>', unsafe_allow_html=True)
    st.markdown('<h3 style="margin-top:0;">🧭 About</h3>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="side-panel">
            <span style="color:var(--text-hi); font-size:0.9rem; line-height:1.5;">
            This tool uses <strong style="color:var(--accent);">Content-Based Filtering</strong>
            to map your skills onto real-world tech career paths.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-label" style="margin-top:0.2rem;">How it works</div>', unsafe_allow_html=True)
    pipeline_steps = [
        ("<code>TfidfVectorizer</code> encodes each role's required skill-set"),
        ("Your selected skills are vectorized the same way"),
        ("<code>cosine_similarity</code> scores you against every role"),
        ("Top matching roles are ranked and returned"),
    ]
    steps_html = "".join(
        f'<div class="side-step"><div class="dot">{i}</div><div class="txt">{step}</div></div>'
        for i, step in enumerate(pipeline_steps, start=1)
    )
    st.markdown(steps_html, unsafe_allow_html=True)

    st.markdown('<div class="trace"></div>', unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="side-panel" style="display:flex; justify-content:space-between; text-align:center;">
            <div>
                <div class="stat-num" style="font-size:1.4rem;">{len(engine.all_roles)}</div>
                <div class="stat-label">Job Roles</div>
            </div>
            <div>
                <div class="stat-num" style="font-size:1.4rem; color:var(--accent-2);">{len(engine.all_skills)}</div>
                <div class="stat-label">Unique Skills</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("📋 View all roles in dataset"):
        for r in engine.all_roles:
            st.markdown(f"- {r}")

# --------------------------------------------------------------------------- #
# Hero
# --------------------------------------------------------------------------- #
st.markdown('<div class="eyebrow">// tech_stack_recommender.py</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">Find the career path your skills already point to</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Select at least 3 skills or tools you know or want to work with. '
    'We\'ll match them against real job-role skill profiles and rank your Top 3 career fits.</div>',
    unsafe_allow_html=True,
)

st.markdown("<br>", unsafe_allow_html=True)
stat_cols = st.columns(4, gap="medium")
stat_data = [
    (str(len(engine.all_roles)), "Job Roles"),
    (str(len(engine.all_skills)), "Unique Skills"),
    ("TF-IDF", "Vectorization"),
    ("Cosine", "Similarity Metric"),
]
for col, (num, label) in zip(stat_cols, stat_data):
    with col:
        st.markdown(
            f"""
            <div class="stat-card">
                <div class="stat-num">{num}</div>
                <div class="stat-label">{label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown('<div class="trace"></div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# Input panel
# --------------------------------------------------------------------------- #
left, right = st.columns([1.15, 1], gap="large")

with left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Step 1 — Pick from known skills</div>', unsafe_allow_html=True)
    selected_skills = st.multiselect(
        "Skills / tools",
        options=[s.title() for s in engine.all_skills],
        placeholder="e.g. Python, SQL, Docker, React...",
        label_visibility="collapsed",
    )

    st.markdown('<div class="section-label">Step 2 — Add anything not listed (optional)</div>', unsafe_allow_html=True)
    custom_skills_raw = st.text_input(
        "Custom skills",
        placeholder="Comma-separated, e.g. Rust, GraphQL, Snowflake",
        label_visibility="collapsed",
    )

    st.markdown('<div class="section-label">Step 3 — How many top matches?</div>', unsafe_allow_html=True)
    top_n = st.slider("Top N", min_value=3, max_value=5, value=3, label_visibility="collapsed")

    st.markdown("<br>", unsafe_allow_html=True)
    submitted = st.button("⚡ Get Recommendations", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="panel" style="height:100%;">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Your current selection</div>', unsafe_allow_html=True)
    custom_list = [s.strip() for s in custom_skills_raw.split(",") if s.strip()]
    combined = selected_skills + custom_list

    if combined:
        st.markdown(
            '<div class="chip-row">' + "".join(f'<span class="chip">{s}</span>' for s in combined) + "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(f'<div class="match-label" style="margin-top:0.8rem;">{len(combined)} skill(s) selected</div>', unsafe_allow_html=True)
        if len(combined) < 3:
            st.warning(f"Add at least {3 - len(combined)} more skill(s) — minimum 3 required.")
    else:
        st.markdown('<div class="match-label">Nothing selected yet. Choose skills on the left to begin.</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# Recommendations
# --------------------------------------------------------------------------- #
if submitted:
    if len(combined) < 3:
        st.error("🚫 Please select at least **3 skills** (from the list or custom input) before requesting recommendations.")
    else:
        with st.spinner("Running TF-IDF + cosine similarity..."):
            try:
                results = engine.recommend(combined, top_n=top_n)
            except Exception as e:
                st.error(f"Something went wrong: {e}")
                results = []

        if results:
            st.markdown('<div class="trace"></div>', unsafe_allow_html=True)
            st.markdown('<div class="eyebrow">Results</div>', unsafe_allow_html=True)
            st.markdown('<div class="hero-title" style="font-size:1.7rem;">Your Top Career Matches</div>', unsafe_allow_html=True)

            cols = st.columns(len(results), gap="medium")
            for i, (col, rec) in enumerate(zip(cols, results)):
                rank_class, rank_label = RANK_META[i] if i < len(RANK_META) else ("bronze", f"#{i+1} MATCH")
                matched_chips = "".join(f'<span class="chip">{s}</span>' for s in rec.matched_skills) or '<span class="chip gap">no direct overlap</span>'
                gap_skills = [s for s in rec.role_skills if s not in rec.matched_skills][:6]
                gap_chips = "".join(f'<span class="chip gap">{s}</span>' for s in gap_skills)

                with col:
                    st.markdown(
                        f"""
                        <div class="rec-card">
                            <span class="rank-tag {rank_class}">{rank_label}</span>
                            <div class="role-name">{rec.role}</div>
                            <div class="match-row">
                                <div class="ring" style="--pct:{rec.match_percentage};">
                                    <div class="ring-inner">{rec.match_percentage:.0f}%</div>
                                </div>
                                <div class="match-label">Match score<br>cosine similarity</div>
                            </div>
                            <div class="section-label" style="margin-top:0.9rem;">✓ Skills you bring</div>
                            <div class="chip-row">{matched_chips}</div>
                            <div class="section-label">→ Also used in this role</div>
                            <div class="chip-row">{gap_chips}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            st.markdown("<br>", unsafe_allow_html=True)
            with st.expander("📊 View raw similarity scores"):
                for rec in results:
                    st.write(f"**{rec.role}** — score: `{rec.score:.4f}` ({rec.match_percentage}%)")
                    st.progress(min(rec.match_percentage / 100, 1.0))

# --------------------------------------------------------------------------- #
# Footer
# --------------------------------------------------------------------------- #
st.markdown('<div class="trace"></div>', unsafe_allow_html=True)
st.markdown(
    '<div class="match-label">Built for DecodeLabs Internship — Project 3 · Content-Based Filtering with TF-IDF & Cosine Similarity</div>',
    unsafe_allow_html=True,
)