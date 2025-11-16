import numpy as np
import pandas as pd
import math

# -----------------------------------------------------
# 1. Create sample dataset (10 documents × 10 terms)
# -----------------------------------------------------
np.random.seed(42)

terms = [f"term{i}" for i in range(1, 11)]
documents = [f"doc{i}" for i in range(1, 11)]

data = np.random.poisson(lam=[5, 4, 3, 2, 1, 0.5, 0.3, 0.2, 0.1, 0.05], size=(10, 10))
df_input = pd.DataFrame(data, index=documents, columns=terms)

print("=== INPUT: Term Frequency Table ===")
print(df_input, "\n")

# -----------------------------------------------------
# 2. Query (3–4 terms)
# -----------------------------------------------------
query = ["term1", "term3", "term7", "term9"]
print("Query terms:", query, "\n")

# -----------------------------------------------------
# 3. Compute log-tf  using df.map
# log_tf = 1 + log2(tf) if tf > 0 else 0
# -----------------------------------------------------
df_logtf = df_input.map(lambda tf: 1 + math.log2(tf) if tf > 0 else 0)

# -----------------------------------------------------
# 4. Compute IDF safely (avoid division by zero)
# -----------------------------------------------------
N = len(documents)
df_counts = (df_input > 0).sum(axis=0)

idf = {}
for t in terms:
    if df_counts[t] == 0:
        idf[t] = 0   # fix for terms that never appear
    else:
        idf[t] = math.log2(N / df_counts[t])

idf_series = pd.Series(idf)

# -----------------------------------------------------
# 5. Compute TF-IDF
# -----------------------------------------------------
df_tfidf = df_logtf.multiply(idf_series, axis=1)

# -----------------------------------------------------
# 6. Document score = sum of query term tf-idf
# -----------------------------------------------------
df_tfidf["score"] = df_tfidf[query].sum(axis=1)

# -----------------------------------------------------
# 7. Final output table
# -----------------------------------------------------
df_output = df_tfidf[["score"] + terms]

print("=== OUTPUT: TF-IDF Scores Table ===")
print(df_output, "\n")

# -----------------------------------------------------
# 8. Ranking
# -----------------------------------------------------
df_ranked = df_output.sort_values("score", ascending=False)

print("=== DOCUMENT RANKING (Highest score first) ===")
print(df_ranked)
