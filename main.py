import os
import pandas as pd

from utils.data_loader import (
    load_candidates,
    load_job_description,
    load_sample_submission,
    preview_data
)

from utils.ranker import CandidateRanker


def build_submission(ranked_candidates, output_path):
    """
    Create submission CSV in required format
    """

    rows = []

    for rank, (score, c) in enumerate(ranked_candidates, start=1):

        # candidate id fallback handling
        candidate_id = c.get("id", c.get("candidate_id", f"cand_{rank}"))

        # simple reasoning (you can improve later)
        reasoning = (
            "Strong semantic match with job requirements. "
            "Relevant skills and experience aligned with JD expectations."
        )

        rows.append({
            "rank": rank,
            "candidate_id": candidate_id,
            "score": round(score, 4),
            "reason": reasoning
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)

    print(f"\n✅ Submission saved at: {output_path}")


def main():

    data_path = "data"

    candidates_path = os.path.join(data_path, "candidates.jsonl")
    job_path = os.path.join(data_path, "job_description.txt")
    sample_path = os.path.join(data_path, "sample_submission.csv")

    print("📥 Loading data...")
    candidates = load_candidates(candidates_path)
    job_desc = load_job_description(job_path)

    print(f"✔ Loaded {len(candidates)} candidates")

    print("\n🧠 Initializing ranker...")
    ranker = CandidateRanker()

    print("\n⚙️ Building embeddings (this may take 1–3 minutes)...")
    ranker.fit(candidates, job_desc)

    print("\n🚀 Ranking candidates...")
    top_candidates = ranker.predict(candidates, top_k=100)

    output_path = os.path.join("output", "submission.csv")

    print("\n📊 Creating submission file...")
    build_submission(top_candidates, output_path)

    print("\n🎯 DONE! Your file is ready.")


if __name__ == "__main__":
    main()