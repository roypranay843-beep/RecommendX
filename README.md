# Recommend X

Product recommendations for the [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) All Beauty catalog.

Of 375,440 training users, 354,718 (94.48%) had positively reviewed just one product. How much can a recommender learn from a history that short?

The system retrieves products from six ranked lists. A LightGBM model then decides which candidates to show first. With an empty history, the API returns popular items.

## Held-out results from the full Colab model

Among 2,056 people with a positive training review, the learned ranker placed the next positively reviewed product in the top ten for **35 users**. The weighted hybrid did so for **24**. Both used the same training period and excluded products the user had already liked.

| Warm test users | Hits at 10 | Recall at 10 | Recall at 100 | NDCG at 10 |
|---|---:|---:|---:|---:|
| Popularity | 16 | 0.78% | 3.60% | 0.00308 |
| TF-IDF | 22 | 1.07% | 2.38% | 0.00706 |
| Round robin | 21 | 1.02% | 1.70% | 0.00736 |
| Weighted hybrid | 24 | 1.17% | 4.04% | 0.00754 |
| LambdaRank | **35** | **1.70%** | **4.33%** | **0.01036** |

The 37.4% relative increase in warm-user NDCG@10 amounts to an absolute change of 0.00282. The paired 95% bootstrap interval was [0.00048, 0.00538]. Across all 43,675 test users, NDCG@10 rose from 0.007245 to 0.007378. The two models returned the same popularity list for the 41,619 users without a training history.

**The largest constraint was retrieval.** The target was outside the training catalog for 1,223 warm users and absent from all six lists for another 704. That left just 129 cases where a better ranking could help.

[Experiment notes](reports/experiments.md) · [Test results](reports/colab_test.csv) · [Confidence intervals](reports/colab_intervals.csv) · [Local HTTP timing](reports/colab_latency.csv)

## Run the demo

Use Python 3.11 or 3.12. Run commands from the repository root. Python on Linux may require the system package libgomp1.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements-dev.txt

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` for activation. Choose one setup below in a fresh working directory.

### A. Train from public data

Use an x86 CPU with AVX2, internet access and about 8 GB of available RAM. No GPU or API key is required.

    python download.py
    python prepare.py
    python encode.py
    python build_index.py
    python train.py

This compact build encodes titles and stores with a quantized [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) model and a 32-token limit. The table above uses the original Colab model with descriptions and features up to 256 tokens. The two builds produce different candidate sets. The [compact reference run](reports/compact.csv) recorded 38 warm top-ten hits for LambdaRank and 26 for the hybrid. Warm NDCG@10 rose from 0.00934 to 0.01157. The paired 95% bootstrap interval for the change included zero [−0.000074, 0.004497], so the compact run leaves uncertainty about the improvement. A fresh run writes `runs/metrics.csv`. HNSW graph construction can vary slightly across runs.

### B. Use existing full-description checkpoints

If you have the original private RecommendX folder, run the command below with its path. Only requirements.txt is needed for serving. The importer expects a new data directory and checks the catalog order, index IDs and feature names. It reads training interactions to compute product counts. The serving directory contains no user histories.

    python import_drive.py "/path/to/RecommendX"

For Google Colab, open [demo.ipynb](demo.ipynb). The notebook can load the original Drive files or run the public data workflow.

### Start the application

    python -m pytest -q
    python -m uvicorn app:app --host 127.0.0.1 --port 8000

Open [the demo](http://127.0.0.1:8000) or [interactive API documentation](http://127.0.0.1:8000/docs). Core tests run without a catalog. API tests run once the model is available.

The demo accepts product IDs directly. Each request supplies its own history, so there is no user lookup endpoint. Source names identify the lists that retrieved an item. They do not explain how much each feature influenced the model.

| Request | Example body |
|---|---|
| POST /recommend | `{"history":["B07GDBN9LB","B07S8F3LRC"],"top_k":5}` |
| POST /recommend | `{"history":[],"top_k":10}` |
| POST /similar | `{"product_id":"B000050FDE","top_k":5}` |
| GET /health | No body |

### Docker

Prepare the model first. The image contains the service code. Mount its assets read-only at runtime.

    docker build -t recommendx .
    docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/data:/app/data:ro" recommendx

## How the experiment works

1. **Split by time.** Clean reviews, use global 80th and 90th percentile timestamps and keep identical timestamps together. The resulting partitions have 555,142, 69,393 and 69,394 events. The first unambiguous rating of four or five stars per user in each later period is the target. Unknown targets count as misses. The product metadata is a snapshot and may include later edits.
2. **Retrieve candidates.** The training matrix holds 404,489 distinct positive pairs across 375,440 users and 90,365 products. TF-IDF, shrinkage collaborative filtering and popularity supply three lists. HNSW supplies the other three through a mean profile, a maximum over interest clusters and rotation across clusters. Each source contributes up to 100 candidates.
3. **Rank.** The 44 features cover source ranks, overlap, popularity, history size and semantic similarity. Five user-level folds produce validation predictions. Only groups containing a positive candidate provide training pairs. Evaluation includes every eligible user. The final ranker fits all such validation groups before scoring the later test period.

The repository packages the final pipeline as Python modules. Earlier matrix factorization and search benchmarks are summarized in the experiment notes. Raw reviews, learned assets and user-level predictions stay outside version control. Review the dataset and model terms before redistributing any assets.
