import json
import pandas as pd

def load_candidates(path):
    """
    Loads candidates.jsonl file
    Each line = one JSON object
    """
    candidates = []
    
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    
    return candidates


def load_job_description(path):
    """
    Loads job description text file
    """
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_sample_submission(path):
    """
    Loads sample submission CSV to understand format
    """
    return pd.read_csv(path)


def preview_data(candidates, n=2):
    """
    Prints sample candidates to understand schema
    """
    for i in range(min(n, len(candidates))):
        print(f"\n--- Candidate {i+1} ---")
        print(json.dumps(candidates[i], indent=2)[:1500])  