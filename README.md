# 🧭 Tech Stack Recommender

**DecodeLabs Internship — Project 3**
A Content-Based Filtering system that recommends the Top-N tech career paths for a user based on the skills and tools they know, using **TF-IDF vectorization** and **Cosine Similarity**.

---

## 📌 Project Description

The Tech Stack Recommender treats each job role's required skill set as a "document" and each user's selected skills as a "query." Both are converted into TF-IDF vectors over the same vocabulary, and **cosine similarity** is used to score how closely a user's skill profile matches every role in the dataset. The Top 3 (configurable) highest-scoring roles are returned as career recommendations, along with a match percentage and a breakdown of which specific skills contributed to the match.

This is a classic **Content-Based Filtering** approach — recommendations are driven purely by the *content* (skills) of the items (job roles) and the user's stated preferences, with no collaborative/user-history data required.

### Key Features

- 📊 **20 job roles** across Data, DevOps, Backend/Frontend, Mobile, Security, QA, Design, Blockchain, Gaming, Product, and Networking domains
- 🧠 **TF-IDF + Cosine Similarity** pipeline built with `scikit-learn`
- ✅ Input validation — requires a minimum of **3 skills** for a reliable recommendation
- 🖥️ Clean, modern **Streamlit** web UI with multiselect + free-text skill input
- 🏆 Top-3 (or Top-5) results shown as interactive cards with match-percentage rings and matched/gap skill chips
- 🧩 Fully modular code — the recommendation engine (`recommender.py`) is decoupled from the UI (`app.py`) and can be reused or unit-tested independently

---

## 🗂️ Project Structure

```
tech_stack_recommender/
├── app.py              # Streamlit web application (UI layer)
├── recommender.py       # Core recommendation engine (TF-IDF + cosine similarity)
├── raw_skills.csv       # Dataset: job roles mapped to required skills/tools
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation (this file)
```

---

## ⚙️ How It Works (Pipeline)

1. **Data Loading** — `raw_skills.csv` is loaded into a Pandas DataFrame with columns `Role` and `Skills` (a comma-separated skill list per role).
2. **Preprocessing** — Multi-word skills (e.g. `machine learning`) are normalized into single tokens (`machine_learning`) so TF-IDF treats them as one meaningful unit rather than splitting them into separate words.
3. **Vectorization** — A `TfidfVectorizer` is fit on the full corpus of role-skill documents, producing a TF-IDF matrix (one row per role).
4. **Query Transformation** — The user's selected skills (minimum 3) are normalized the same way and transformed using the **already-fitted** vectorizer, ensuring the query lives in the same vector space as the roles.
5. **Similarity Scoring** — `cosine_similarity` computes a similarity score between the query vector and every role vector.
6. **Ranking** — Scores are sorted in descending order, and the **Top 3** (or Top-N) roles are returned with their match percentage and matched skill list.

---

## 🚀 Installation

### Prerequisites
- Python 3.9+
- pip

### Steps

1. **Clone or download the project files** into a local directory, e.g. `tech_stack_recommender/`.

2. **(Recommended) Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

---

## ▶️ Running the App

From inside the project directory, run:

```bash
streamlit run app.py
```

Streamlit will start a local development server and automatically open the app in your default browser at:

```
http://localhost:8501
```

If it doesn't open automatically, copy the URL printed in your terminal into your browser.

---

## 🖱️ Using the App

1. **Step 1** — Select at least 3 skills from the multiselect dropdown (populated from the dataset).
2. **Step 2** *(optional)* — Add any additional skills not in the list via the free-text field (comma-separated).
3. **Step 3** — Choose how many top matches you'd like (3–5).
4. Click **⚡ Get Recommendations**.
5. Review your Top matches — each card shows:
   - A **match percentage ring** (cosine similarity score)
   - ✅ **Skills you bring** that overlap with the role
   - ➡️ **Other skills used in this role**, useful for identifying skill gaps to learn next

---

## 🧪 Testing the Engine Independently

The recommendation logic can be tested without the UI:

```bash
python recommender.py
```

This runs a built-in smoke test that prints Top-3 recommendations for a sample skill set (`Python, Machine Learning, SQL, Docker`).

You can also import it directly in your own scripts:

```python
from recommender import TechStackRecommender

engine = TechStackRecommender("raw_skills.csv").fit()
results = engine.recommend(["Python", "SQL", "Docker"], top_n=3)

for r in results:
    print(r.role, r.match_percentage, r.matched_skills)
```

---

## 🛠️ Tech Stack

| Layer            | Technology            |
|-------------------|------------------------|
| Language          | Python 3               |
| ML / Similarity   | scikit-learn (`TfidfVectorizer`, `cosine_similarity`) |
| Data Handling     | pandas                 |
| Web UI            | Streamlit              |

---

## 📈 Possible Future Enhancements

- Weight skills by proficiency level (beginner/intermediate/expert) rather than binary presence
- Add a "learning path" suggestion for the top skill gaps per recommended role
- Expand the dataset with salary bands, demand trends, or certification pathways
- Add persistence (e.g. save user profiles) and a history of past recommendations
- Deploy to Streamlit Community Cloud for public access

---

## 👤 Author

Developed as **Project 3** for the DecodeLabs Internship Program.
