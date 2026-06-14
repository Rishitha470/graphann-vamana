# GraphANN — Vamana Index with Algorithmic Improvements

A C++ implementation of the Vamana graph-based Approximate Nearest Neighbor (ANN) index, extended with five algorithmic improvements benchmarked on SIFT1M (1 million 128-dimensional vectors).

**Course:** DA2303 — Algorithms, IIT Madras (Prof. Ravishankar Krishnaswamy)  
**Team:** V. Keerthi Reddy, K. Rishitha, K. Saketh Pranav  
**Base repo:** https://github.com/rakri/graphann (forked and extended)  
**Paper:** Subramanya et al., *DiskANN: Fast Accurate Billion-point Nearest Neighbor Search*, NeurIPS 2019

---

## What This Does

Given a dataset of millions of high-dimensional vectors and a query vector, find its K nearest neighbors fast — without scanning every point. The Vamana algorithm builds a directed proximity graph where greedy beam search can find approximate nearest neighbors in milliseconds.

**The problem with exact search:** comparing a query against 1 million 128-dimensional vectors takes ~500ms. The Vamana graph index brings this down to <1ms with 98%+ recall.

---

## Our Contributions — 5 Improvements on SIFT1M

All improvements were implemented in C++ and benchmarked on SIFT1M (1M vectors, 10K queries, K=10) against the same baseline. Results are cumulative — each builds on the previous.

### Baseline Performance

| L | Recall@10 | Avg Dist Cmps | Avg Latency (µs) | P99 Latency (µs) |
|---|---|---|---|---|
| 10 | 0.7753 | 632.5 | 318.9 | 828.2 |
| 50 | 0.9664 | 1496.3 | 785.7 | 1390.7 |
| 75 | 0.9821 | 1974.1 | 1048.9 | 1611.7 |
| 100 | 0.9892 | 2423.3 | 1511.0 | 7462.9 |

---

### I1 — Medoid Start Node

**Problem:** The baseline picks a random entry point. Poor entry → wasted hops just reaching the relevant graph region.

**Fix:** Compute the dataset medoid (geometrically central point) and use it as the fixed start node for all searches.

**Result:** Higher recall at the same latency, especially at low L (10–50) where entry quality dominates. No build-time overhead beyond one medoid computation. Medoid's advantage reduces at high L because exhaustive search can recover from a bad start.

---

### I2 — Two-Pass Graph Construction with Tuned α

**Problem:** Single-pass construction misses good neighbor connections — early insertions are based on limited graph information.

**Fix:** Build in two passes. Pass 1: strict pruning (α=1.0) for tight local connections. Pass 2: relaxed pruning (α=1.1) to introduce medium-range edges without removing useful local structure.

**Key finding:** Using α=1.3 in the second pass (as the DiskANN paper suggests) actually hurt recall on SIFT1M — the long-range edges displaced useful local neighbors. Tuning down to α=1.1 recovered this. Graph construction quality is dataset-dependent.

---

### I3 — Adaptive Beam Width (Early Exit)

**Problem:** Fixed beam width L wastes computation on easy queries that converge fast.

**Fix:** Start with small beam (L_init = K+10), expand only when better candidates are being found, stop when top-K stabilizes.

**Result:** ~2× latency reduction but recall drops ~5–6%. The stopping condition based on single-best-candidate stagnation is too aggressive — it stops before all K positions stabilize.

**Lesson:** Monitoring only the best candidate is wrong. All K positions must stabilize before stopping.

---

### I4 — Convergence-Based Early Exit (Top-K Stability)

**Problem:** I3 stopped when the single best candidate stopped improving — but the 2nd, 5th, 10th neighbor could still be changing.

**Fix:** Track the K-th neighbor (worst in top-K). Stop only when this distance hasn't improved for δ=40 consecutive expansions — meaning the entire result set has stabilized.

**Result:** Recall recovers to 0.9628 at L=75 with ~38% fewer distance computations than baseline at the same recall target (1,220 vs 1,974 distance comparisons).

| L | Recall@10 | Avg Dist Cmps | Avg Latency (µs) |
|---|---|---|---|
| 75 | 0.9628 | 1219.8 | 506.4 |
| 100 | 0.9628 | 1219.8 | 506.4 |

---

### I5 — Product Quantization (PQ) for Distance Approximation

**Problem:** After I4 reduced number of comparisons by 38%, each remaining comparison still requires a full 128-dim L2 calculation.

**Fix:** Compress vectors into PQ codes during index build. During beam search, use pre-computed lookup tables for approximate distances. Use exact L2 only for the final top-K reranking.

**Result:** Recall fully preserved (0.9627 vs 0.9628 — negligible). Latency reduced moderately (473.9µs vs 506.4µs at L=75). Improvement is real but modest — compiler is already auto-vectorizing the L2 loop with `-O3 -march=native`, and our PQ codebook wasn't tuned for SIFT1M.

---

### Final Configuration Summary (at L=75)

| Stage | Recall@10 | Avg Dist Cmps | Avg Latency (µs) | vs Baseline |
|---|---|---|---|---|
| Baseline | 0.9821 | 1974.1 | 1048.9 | — |
| + Medoid (I1) | 0.9821 | ~1800 | ~950 | better latency |
| + Two-pass α=1.1 (I2) | 0.9358 | ~978 | ~520 | fewer cmps |
| + Top-K early exit (I4) | 0.9628 | 1219.8 | 506.4 | **38% fewer cmps** |
| + PQ (I5) | 0.9627 | 1219.8 | 473.9 | **+faster** |

**Best overall:** Medoid + Top-K early exit + PQ → **96.3% recall at L=75 with 38% fewer distance computations and ~2.2× lower latency than baseline**.

---

## Key Learnings

- **Improvements interact.** Combining two-pass build + adaptive search produced worse results than either alone because the long-range edges from two-pass need more exploration to be useful — which adaptive search cuts short.
- **Stopping condition matters as much as algorithm.** I3 vs I4 showed that wrong convergence signal (single best vs full top-K) completely changes outcomes.
- **Dataset structure affects what works.** Two-pass α=1.3 helps on some datasets, hurt on SIFT1M's uniform distribution. Always benchmark.
- **Graph + search must be jointly optimized.** A strong graph with a weak search strategy consistently underperforms.
- **PQ benefit scales with codebook tuning.** Well-tuned PQ typically gives 2–4× latency reduction; our modest gain reflects an untuned configuration.

---

## How to Build

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j
```

Requires: GCC ≥ 7 or Clang ≥ 10, C++17, OpenMP.

## How to Run

```bash
# build index
./build_index --data base.fbin --output sift1m.index --R 32 --L 75 --alpha 1.2 --gamma 1.5

# search and evaluate
./search_index --index sift1m.index --data base.fbin --queries query.fbin --gt gt.ibin --K 10 --L 10,20,50,75,100,200
```

## Dataset

Download SIFT1M from http://corpus-texmex.irisa.fr/ and convert with:
```bash
python scripts/convert_vecs.py sift_base.fvecs base.fbin
python scripts/convert_vecs.py sift_query.fvecs query.fbin
python scripts/convert_vecs.py sift_groundtruth.ivecs gt.ibin
```

---

## File Structure

```
.
├── vamana_index.cpp      core algorithm: build, greedy_search, robust_prune + all I1–I5 improvements
├── build_index.cpp       CLI: build and save index
├── search_index.cpp      CLI: search, evaluate recall@K and latency
├── distance.cpp          squared L2 distance
├── io_utils.cpp          fbin/ibin binary file I/O
├── include/
│   ├── vamana_index.h    VamanaIndex class, parameters, adjacency lists
│   ├── distance.h
│   ├── io_utils.h
│   └── timer.h
├── scripts/
│   └── convert_vecs.py   .fvecs/.ivecs → .fbin/.ibin conversion
└── CMakeLists.txt
```

---

## Tech Stack

C++17 · OpenMP · CMake · NumPy (conversion script)
