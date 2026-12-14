# Technical Handoff: JAX Hash Contact Batching Optimization & Scaling Analysis

**Date:** December 2026  
**Target Hardware:** NVIDIA Tesla V100-SXM2-16GB (CUDA 12.9, Warp 1.19.0, JAX 0.12+)  
**Target Module:** `src/fe_jax/contact/jax_hash_contact.py`  
**Related Benchmarks:** `timings/contact/run_single_benchmark_angle_interlock.py`

---

## 1. Executive Summary & Current Status

In December 2026, scaling benchmarks on angle-interlock fabrics revealed that JAX Hash contact search was taking ~172 ms on 801,920 nodes ($n_{\text{dx}}=3$, 2_3_2 tow), which was suspiciously close to JZTREE (~181 ms).

### Landed Changes (Committed in Repo)
1. **Dynamic Batch Memory Calibration** (`src/fe_jax/contact/jax_hash_contact.py`):
   - Previously assumed `bytes_per_candidate = 24` (un-fused DRAM), estimating >28 GiB and forcing 3 batches on a 16 GiB GPU.
   - Calibrated to `bytes_per_candidate = 8` (accounting for XLA kernel fusion: `candidates_batch` int32: 4B, `is_valid_batch` bool: 1B, plus temporary scan indices ~3B).
   - Forwarded `n_batch=self.n_batch` in `SingleContactSearch.jax_hash_contact`.
2. **Benchmark Results on Tesla V100**:
   - **Unbatched JAX_HASH (1 pass):** **43.50 ms**, 55,751,073 contacts found, **4.82 GiB peak VRAM**.
   - **JZTREE (1 pass):** **180.88 ms**, 55,707,294 contacts found, 6.91 GiB peak VRAM.
   - **Result:** JAX Hash is **4.1× faster** than JZTREE at 801k nodes. They did *not* converge.
3. **Warp Newton 1.8 API Fixes**:
   - Fixed read-only `shape_contact_pair_count` property setter in `src/fe_jax/contact/warp_contact.py` and `warp_rod_contact.py`. Warp node-cloud and rod contact searches now run cleanly on the V100.

---

## 2. Root Cause of the 3× Batching Penalty

When JAX Hash was partitioned into 3 batches, execution time rose from **43.5 ms to 171.9 ms** (~3× slowdown). The root causes identified in `jax_hash_contact.py` are:

### Bottleneck A: Severe Atomic / Scatter Collision on Inactive Slots
In each batch of $n_{\text{batch}}$ nodes, there are $n_{\text{batch}} \times (14 \times C_{\text{max}})$ candidate slots (~300M entries for 267k nodes).
- Only ~5% (15–18M) are valid contact pairs.
- The remaining 95% (280+ million elements) are assigned destination `safe_dest = rigid_contact_max`.
- In `node0_acc = node0_acc.at[safe_dest].set(n0)`, **280+ million threads attempt to write to index `rigid_contact_max` simultaneously**, triggering extreme memory controller serialization and pipeline stalls on the GPU.

### Bottleneck B: Full-Buffer DRAM Round-Trips via `scan` Carry
- `(node0_acc, node1_acc)` is carried through `jax.lax.scan`.
- In every batch iteration, the entire 670+ MB buffer must be read from HBM, scattered into, and written back to HBM.

### Bottleneck C: Uncoalesced Memory Access from Unsorted Query Nodes
- Query nodes are indexed in original mesh order: `batch_start + jnp.arange(n_batch)`.
- Adjacent threads in a warp query nodes scattered across different geometric regions and grid cells, destroying L1/L2 cache locality.

---

## 3. Recommended Optimization Architecture (For Next Project)

When continuing this work in the new environment, implement the following 3-step refactor in `src/fe_jax/contact/jax_hash_contact.py`:

### Phase 1: Hash-Sorted Query Order (Immediate Low-Hanging Fruit)
Nodes are already sorted into spatial cells during grid construction:
```python
# jax_hash_contact.py
sort_idx = jnp.argsort(hashed).astype(jnp.int32)
```
**Change:** Query nodes in hash-sorted order instead of mesh order:
```python
# Current:
node_indices = batch_start + jnp.arange(n_batch, dtype=jnp.int32)

# Recommended:
node_indices = sort_idx[batch_start + jnp.arange(n_batch, dtype=jnp.int32)]
```
*Impact:* Adjacent GPU threads query the same or adjacent spatial cells, yielding near-100% L1/L2 cache hits.

### Phase 2: Local Batch Compaction + `dynamic_update_slice`
Eliminate the 280M colliding writes to `rigid_contact_max`:
1. Within each batch, compact only valid contacts into a fixed batch buffer of size `batch_capacity = int(rigid_contact_max / num_batches * 1.5)`.
2. Write the compacted batch into the global accumulator using contiguous memory copy:
```python
node0_acc = jax.lax.dynamic_update_slice(node0_acc, batch_node0[:batch_count], (count_acc,))
node1_acc = jax.lax.dynamic_update_slice(node1_acc, batch_node1[:batch_count], (count_acc,))
```
*Impact:* Replaces random colliding scatter writes with streaming contiguous HBM writes (~900 GB/s on V100).

### Phase 3: Two-Pass Decoupled Batching (Zero `scan` Carry)
Because contact pairs $(u, v)$ with $u < v$ are only discovered when node $u$ queries, contacts found by disjoint node batches are **strictly disjoint**:
1. **Pass 1 (Lightweight Count):** Run `_jax_hash_contact_count_scanned_kernel` to get exact contact counts per batch `[count_0, count_1, ...]`.
2. **Compute Offsets:** `offsets = jnp.cumsum(jnp.pad(counts[:-1], (1, 0)))`.
3. **Pass 2 (Direct Write):** Each batch writes directly into its assigned slice `[offsets[b] : offsets[b] + counts[b]]`. No buffer needs to be carried in a sequential loop.

---

## 4. Verification & Testing Playbook

### Running Unit Tests
```bash
pytest tests/unit/test_jax_hash_contact.py
```
*(All 10 tests must pass).*

### Running Single Angle-Interlock Benchmark
```bash
# Unbatched baseline test (801k nodes)
python timings/contact/run_single_benchmark_angle_interlock.py \
  --method JAX_HASH \
  --n_dx 3 \
  --tow 2_3_2 \
  --self_adj 50000

# 19-fiber tow stress test (457k nodes up to 3.6M nodes)
python timings/contact/run_single_benchmark_angle_interlock.py \
  --method JAX_HASH \
  --n_dx 0 \
  --tow 3_4_5_4_3 \
  --self_adj 50000
```

### Running the Full Scaling Sweep
```bash
bash timings/contact/run_all_scaling_angle_interlock.sh
```
Results are saved to `output/ContactScaling/<DATE>_angle_interlock_scaling_results.json`.
