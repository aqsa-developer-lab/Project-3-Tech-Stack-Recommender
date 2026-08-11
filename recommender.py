"""
recommender.py
----------------
Core recommendation engine for the Tech Stack Recommender.

Implements a Content-Based Filtering system that matches a user's chosen
skills/tools against a catalogue of job roles using TF-IDF vectorization
and Cosine Similarity.

Author: DecodeLabs Internship - Project 3
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Recommendation:
    """A single job-role recommendation result."""
    role: str
    score: float                 # cosine similarity score (0.0 - 1.0)
    match_percentage: float      # score expressed as a 0-100 percentage
    matched_skills: List[str] = field(default_factory=list)
    role_skills: List[str] = field(default_factory=list)


class TechStackRecommender:
    """
    Content-Based Filtering recommender that suggests career paths (job
    roles) based on a set of user-provided skills/tools.

    Pipeline:
        1. Load raw_skills.csv  -> [Role, Skills]
        2. Normalize skill text -> multi-word skills become single tokens
           (e.g. "machine learning" -> "machine_learning") so TF-IDF treats
           them as one meaningful unit instead of splitting words apart.
        3. Fit a TfidfVectorizer on the normalized skill corpus (one
           "document" per job role).
        4. At query time, normalize the user's selected skills the same
           way, transform them with the *same* fitted vectorizer, and
           compute cosine similarity against every role vector.
        5. Sort descending and return the Top-N matches.
    """

    def __init__(self, csv_path: str = "raw_skills.csv"):
        self.csv_path = csv_path
        self.df: pd.DataFrame | None = None
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix = None
        self._all_skills: List[str] = []
        self._fitted = False

    # ------------------------------------------------------------------ #
    # Data loading & preprocessing
    # ------------------------------------------------------------------ #
    def load_data(self) -> pd.DataFrame:
        """Load and validate the raw_skills.csv dataset."""
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(
                f"Dataset not found at '{self.csv_path}'. "
                "Make sure raw_skills.csv is in the working directory."
            )

        df = pd.read_csv(self.csv_path)
        df.columns = [c.strip() for c in df.columns]

        required_cols = {"Role", "Skills"}
        if not required_cols.issubset(df.columns):
            raise ValueError(
                f"raw_skills.csv must contain columns {required_cols}, "
                f"found {set(df.columns)}"
            )

        df = df.dropna(subset=["Role", "Skills"]).reset_index(drop=True)
        df["Role"] = df["Role"].astype(str).str.strip()
        df["Skills"] = df["Skills"].astype(str).str.strip()

        self.df = df
        return df

    @staticmethod
    def _normalize_skill_token(skill: str) -> str:
        """Turn a single raw skill phrase into a clean TF-IDF token."""
        skill = skill.strip().lower()
        skill = skill.replace("/", " ").replace("-", " ")
        skill = " ".join(skill.split())          # collapse whitespace
        return skill.replace(" ", "_")            # 'machine learning' -> 'machine_learning'

    def _normalize_skill_string(self, skills_str: str) -> str:
        """Convert a comma-separated skills string into a TF-IDF-ready document."""
        parts = [p for p in skills_str.split(",") if p.strip()]
        tokens = [self._normalize_skill_token(p) for p in parts]
        return " ".join(tokens)

    # ------------------------------------------------------------------ #
    # Fitting
    # ------------------------------------------------------------------ #
    def fit(self) -> "TechStackRecommender":
        """Build the TF-IDF matrix over all job-role skill documents."""
        if self.df is None:
            self.load_data()

        corpus = self.df["Skills"].apply(self._normalize_skill_string)

        self.vectorizer = TfidfVectorizer(
            token_pattern=r"(?u)\b[\w_]+\b",  # keep underscores as part of tokens
            lowercase=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

        # Build the master list of unique, human-readable skills (for the UI)
        skill_set = set()
        for raw in self.df["Skills"]:
            for s in raw.split(","):
                s = s.strip().lower()
                if s:
                    skill_set.add(s)
        self._all_skills = sorted(skill_set)

        self._fitted = True
        return self

    @property
    def all_skills(self) -> List[str]:
        """All unique skills available across the dataset (for UI widgets)."""
        if not self._fitted:
            self.fit()
        return self._all_skills

    @property
    def all_roles(self) -> List[str]:
        if self.df is None:
            self.load_data()
        return self.df["Role"].tolist()

    # ------------------------------------------------------------------ #
    # Recommendation
    # ------------------------------------------------------------------ #
    def recommend(self, user_skills: List[str], top_n: int = 3) -> List[Recommendation]:
        """
        Compute the Top-N job-role recommendations for a list of user skills.

        Parameters
        ----------
        user_skills : List[str]
            Raw skill strings selected/typed by the user (e.g. ["Python", "SQL", "Docker"])
        top_n : int
            Number of top matches to return (default 3)

        Returns
        -------
        List[Recommendation]
        """
        if not self._fitted:
            self.fit()

        clean_skills = [s.strip() for s in user_skills if s and s.strip()]
        if len(clean_skills) < 3:
            raise ValueError("Please provide at least 3 skills for a reliable recommendation.")

        query_doc = self._normalize_skill_string(", ".join(clean_skills))
        query_vec = self.vectorizer.transform([query_doc])

        sims = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        ranked_idx = sims.argsort()[::-1][:top_n]

        user_skill_tokens = {self._normalize_skill_token(s) for s in clean_skills}

        results: List[Recommendation] = []
        for idx in ranked_idx:
            role = self.df.iloc[idx]["Role"]
            role_skills_raw = [s.strip() for s in self.df.iloc[idx]["Skills"].split(",") if s.strip()]
            role_skill_tokens = {self._normalize_skill_token(s): s for s in role_skills_raw}

            matched = [
                original
                for token, original in role_skill_tokens.items()
                if token in user_skill_tokens
            ]

            score = float(sims[idx])
            results.append(
                Recommendation(
                    role=role,
                    score=score,
                    match_percentage=round(score * 100, 1),
                    matched_skills=matched,
                    role_skills=role_skills_raw,
                )
            )

        return results


if __name__ == "__main__":
    # Quick manual smoke test
    engine = TechStackRecommender("raw_skills.csv").fit()
    demo_skills = ["Python", "Machine Learning", "SQL", "Docker"]
    print(f"Query skills: {demo_skills}\n")
    for rec in engine.recommend(demo_skills, top_n=3):
        print(f"{rec.role:30s} | {rec.match_percentage:5.1f}% | matched: {rec.matched_skills}")
