# 🚀 Redrob AI – Intelligent Candidate Ranking System (H2Skill India Challenge)

## 📌 Project Overview
This project is an AI-powered candidate ranking system built for the H2Skill India Data & AI Challenge.  
The goal is to rank candidates based on how well they match a given job description using semantic understanding, embeddings, and behavioral signals.

Instead of simple keyword matching, this system understands:
- Candidate experience
- Skills relevance
- Semantic similarity with job description
- Behavioral signals (activity, response rate, engagement)

---

## 🧠 Approach

We used a hybrid ranking approach:

### 1. Semantic Matching (Sentence Embeddings)
- Model: `all-MiniLM-L6-v2` from SentenceTransformers
- Converts job description and candidate profiles into embeddings
- Computes cosine similarity for relevance scoring

### 2. Skill Matching
- Extracts important JD keywords (Python, ML, AI, NLP, etc.)
- Matches with candidate skills
- Boosts candidates with relevant technical background

### 3. Behavioral Signals
Penalizes low-quality or inactive candidates using:
- Inactivity days
- Recruiter response rate
- Profile completeness
- Spam/keyword stuffing detection

---

## ⚙️ Final Scoring Formula
Final Score =
0.70 × Semantic Similarity +
0.20 × Skill Match +
0.10 × Behavioral Score