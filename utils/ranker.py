import re
from sentence_transformers import SentenceTransformer, util


class CandidateRanker:
    def __init__(self):
        # Fast + strong CPU model
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        self.candidate_embeddings = None
        self.job_embedding = None
        self.jd_keywords = set()

    # -----------------------------
    # CLEAN TEXT
    # -----------------------------
    def clean_text(self, text):
        if not text:
            return ""
        text = str(text).lower()
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    # -----------------------------
    # BUILD CANDIDATE TEXT
    # -----------------------------
    def build_candidate_text(self, c):
        parts = []

        if c.get("title"):
            parts.append(str(c["title"]))

        if c.get("summary"):
            parts.append(str(c["summary"]))

        # skills safe handling
        skills = c.get("skills", [])
        if isinstance(skills, list):
            clean_skills = []
            for s in skills:
                if isinstance(s, str):
                    clean_skills.append(s)
                elif isinstance(s, dict):
                    clean_skills.append(s.get("name") or s.get("skill") or "")
                else:
                    clean_skills.append(str(s))
            parts.append(" ".join(clean_skills))

        elif isinstance(skills, str):
            parts.append(skills)

        # experience
        if c.get("experience"):
            parts.append(str(c["experience"]))

        # companies
        companies = c.get("companies", [])
        if isinstance(companies, list):
            parts.append(" ".join(map(str, companies)))

        return self.clean_text(" ".join(parts))

    # -----------------------------
    # JOB TEXT
    # -----------------------------
    def build_job_text(self, job_desc):
        return self.clean_text(job_desc)

    # -----------------------------
    # JD KEYWORDS
    # -----------------------------
    def extract_jd_keywords(self, job_desc):
        text = self.clean_text(job_desc)

        important_terms = [
            "python", "ml", "machine learning", "ai", "llm",
            "embedding", "vector", "retrieval", "search",
            "ranking", "nlp", "data", "analytics",
            "pytorch", "tensorflow", "sql"
        ]

        self.jd_keywords = {t for t in important_terms if t in text}

    # -----------------------------
    # FIT
    # -----------------------------
    def fit(self, candidates, job_desc):
        self.extract_jd_keywords(job_desc)

        job_text = self.build_job_text(job_desc)
        self.job_embedding = self.model.encode(job_text, convert_to_tensor=True)

        texts = [self.build_candidate_text(c) for c in candidates]
        self.candidate_embeddings = self.model.encode(texts, convert_to_tensor=True)

        return self

    # -----------------------------
    # SKILL MATCH SCORE
    # -----------------------------
    def skill_match_score(self, c):
        skills = c.get("skills", [])
        if not isinstance(skills, list) or not self.jd_keywords:
            return 0.0

        skill_text = " ".join([
            s if isinstance(s, str)
            else s.get("name") or s.get("skill") or ""
            for s in skills
        ]).lower()

        match = sum(1 for k in self.jd_keywords if k in skill_text)
        return match / max(1, len(self.jd_keywords))

    # -----------------------------
    # BEHAVIOR SCORE (SAFE + NORMALIZED)
    # -----------------------------
    def behavioral_score(self, c):
        score = 0.0
        signals = c.get("redrob_signals", {})

        inactivity = signals.get("inactivity_days", 0)
        if inactivity > 120:
            score -= 0.30
        elif inactivity > 60:
            score -= 0.15

        resp = signals.get("recruiter_response_rate", 1)
        if resp < 0.1:
            score -= 0.25
        elif resp < 0.2:
            score -= 0.10

        # safe fallback (field may not exist)
        engagement = signals.get("profile_completeness_score", 1)
        if engagement < 30:
            score -= 0.10

        skills = c.get("skills", [])
        if isinstance(skills, list) and len(skills) > 60:
            score -= 0.20

        return score

    # -----------------------------
    # PREDICT
    # -----------------------------
    def predict(self, candidates, top_k=100):

        cos_scores = util.cos_sim(
            self.candidate_embeddings,
            self.job_embedding
        ).squeeze()

        scored = []

        for i, c in enumerate(candidates):

            semantic = float(cos_scores[i])
            skill = self.skill_match_score(c)
            behavior = self.behavioral_score(c)

            # FINAL SCORE (STABLE + SAFE)
            final_score = (
                0.70 * semantic +
                0.20 * skill +
                0.10 * behavior
            )

            scored.append((final_score, c))

        scored.sort(key=lambda x: x[0], reverse=True)

        return scored[:top_k]