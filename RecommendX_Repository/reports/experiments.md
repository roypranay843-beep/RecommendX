# Experiment notes

The Colab tables record the full-description run. The compact table comes from a separate run of the scripts in this repository. All user counts below refer to one target per user.

## Why use six lists?

94.48% of the training users had only one positive product. Item-based collaborative filtering had no neighbors for 66,533 of 90,365 products. A 32-dimensional BPR model reached about 99.7% training pair accuracy but produced only a handful of top-ten hits on warm validation users. Ranking a liked item above a random negative was a much easier task than finding the next positive product in the catalog.

Two eyelash serums in one six-product history dominated the mean MiniLM vector. All ten results were serums. Clustering split that history into five interests. For the 734 warm validation users with multiple clusters, rotating across clusters changed the mix.

| Semantic list | Mean interest coverage | Mean pairwise cosine distance | Top-ten hits |
|---|---:|---:|---:|
| Mean vector | 55.43% | 0.292 | 0 |
| Highest similarity to any cluster | 61.82% | 0.344 | 3 |
| Round robin | 96.59% | 0.569 | 4 |

Each recommendation counts toward its closest cluster. A weak match still counts. This measures representation, and the small hit counts limit conclusions about relevance.

## Retrieval and ranking

For 2,850 warm validation users, exact search took 45.37 s and HNSW took 1.32 s for the same batch of user profiles. Mean overlap with exact top 100 was 95.49%. This is search fidelity. The recall in the test table measures whether the user's next positive product appeared.

The validation search considered 4,004 combinations of five source weights and four reciprocal rank constants. The selected baseline used weights 0.2 for TF-IDF, 0.3 for collaborative filtering, 0.3 for popularity and 0.2 for round robin with constant 30. Absent items contribute zero. The trained ranker also sees the single-profile and maximum-similarity lists.

| Warm validation | Top-ten hits | NDCG@10 |
|---|---:|---:|
| Selected hybrid | 47 | 0.011095 |
| LambdaRank, five user folds | 62 | 0.013025 |

The hybrid was tuned on all validation users. LambdaRank predictions above are out of fold. The later test period was used for the final comparison.

## Test limits

Of 2,056 warm users, 1,223 had a target outside the training catalog. Another 704 had a known target missing from every candidate list. Of 129 retrieved targets, LambdaRank placed 35 in the top ten, 54 between ranks 11 and 100 and 40 below rank 100. Extending the eligible catalog is the first experiment worth running next.

The bootstrap resampled paired warm users 5,000 times. The NDCG@10 and Recall@10 intervals excluded zero. The intervals for Recall@100 and MRR@10 included zero. These intervals describe variation across users with fixed fitted models. They do not include training variability.

The original Colab HTTP benchmark used 100 sequential local requests with explanations. The API matched the first 20 checked offline rankings exactly. Those timings and checks apply to the original user-index service. The repository demo takes product histories directly.
