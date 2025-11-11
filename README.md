# Hybrid Recommendation Engine — Streamlit Dashboard (ALS + Content)

**What this is**  
A Colab-friendly, production-style recommender system and dashboard:
- **Implicit MF (ALS)** for collaborative signals
- **Content-based TF‑IDF** for cold start & diversity
- **Hybrid scoring**: `score = α · ALS + (1−α) · Content`
- Offline metrics (**P@K, R@K, MAP@K, NDCG@K**), coverage snapshot
- Two modes: **Artifacts** (fast, reproducible) or **Raw CSVs** (train in-app)
---

## Quickstart (Colab)

1) **Install & launch**
```python
!pip -q install streamlit==1.39.0 pyngrok==6.0.0 implicit==0.7.2 scipy==1.11.4 scikit-learn pandas numpy matplotlib
from pyngrok import ngrok; import os, threading, time
public_url = ngrok.connect(8501, "http"); print("Public URL:", public_url)
def run(): os.system("streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0")
threading.Thread(target=run, daemon=True).start(); time.sleep(3)
```

2) **Artifacts mode (recommended)** — upload:
- `artifacts/user_factors.npy`, `item_factors.npy`
- `artifacts/user2idx.csv`, `item2idx.csv`
- `artifacts/tfidf_items.npz`
- Optional: `artifacts/metrics.json`, `data/items.csv` (titles/genres)

3) **Raw mode** — upload `data/interactions.csv` + `data/items.csv` to train ALS + TF‑IDF inside the app.

---

## Inputs

### interactions.csv
`user_id,item_id,rating,timestamp` (rating optional; treated as implicit strength).  
We auto-apply confidence: `conf = 1 + α·rating` (default α=1.0) and filter light users/items (≥5 interactions).

### items.csv
`item_id,title,genres,tags,description` (only `item_id` required; the rest improve TF‑IDF).  
If you used MovieLens in the notebook, export:
```python
items.to_csv("data/items.csv", index=False)
```

---

## Controls (in the dashboard)
- **Hybrid weight α:** default **0.60** (balanced; ALS heavy for known users).  
  - Precision-heavy known users: α = 0.7–0.9  
  - Balanced demos: **α = 0.5–0.7**  
  - Cold start / discovery: α = 0.3–0.5
- **Top‑K:** default **10** (standard for P@K/MAP@K).  
  - Exploration: K = 15–20  
  - Precision: K = 5–10

---

## Offline evaluation (from the notebook)
We compute per‑user chronological holdout (last interaction as validation) and report:
- **P@K, R@K, MAP@K, NDCG@K** for ALS‑only and Hybrid
- Popularity **coverage** snapshot across a sample of users

> Expect Hybrid(α≈0.5–0.7) ≥ ALS on MAP/NDCG when item text is informative; otherwise α≈0.7–0.9 keeps precision.

---

## Exported artifacts
From the notebook (recommended) or app:
- `user_factors.npy`, `item_factors.npy` — ALS latent vectors
- `user2idx.csv`, `item2idx.csv` — mappings (two-column CSVs: key,value)
- `tfidf_items.npz` — sparse TF‑IDF item matrix
- `metrics.json` — offline metrics & K/α settings used
- `sample_recommendations.csv` — example top‑K per user (optional)

---

## Repro tips
- Ensure **mappings** match your artifacts. If you see “unknown user/item” in app, regenerate `user2idx.csv`/`item2idx.csv` via the notebook:
  ```python
  pd.Series(user2idx).to_csv("artifacts/user2idx.csv", header=False)
  pd.Series(item2idx).to_csv("artifacts/item2idx.csv", header=False)
  ```
- If `items.csv` is missing, app works but shows IDs only. Add titles/genres for presentation quality.
- If cosine similarities explode memory on huge catalogs, cap TF‑IDF vocab (`max_features=20_000`) or pre‑compute ANN.

---

## Requirements
See `dashboard/requirements.txt`:
```
streamlit==1.39.0
pyngrok==6.0.0
implicit==0.7.2
scipy==1.11.4
scikit-learn
pandas
numpy
matplotlib
```

---

## One‑liner for README / LinkedIn
> Built a hybrid recommender (ALS + TF‑IDF) with a Streamlit dashboard. Tuned `α` and `Top‑K` on a per‑user holdout, improved MAP/NDCG vs ALS‑only, added cold‑start via content, and shipped artifacts mode for reproducible demos.
