# 0003: 64-bit Bit-Packed Radix Sort for Jacobian Sparsity and NNZ Counting

## Context
In large-scale FEA simulations (such as the `AngleInterlock` woven textile benchmark with 200,000+ nodes and elements), calculating the anticipated number of non-zero entries (`jacobian_nnz`) is required during BVP preprocessing to allocate and specialize JIT sparsity patterns for global matrix assembly.

The original implementation flattened element coordinate pairs into a 2D array of shape `(M, 2)` (where $M \approx 24\text{ million}$ pairs) and deduplicated them via:
```python
perm = jnp.lexsort((non_zero_indices[:, 1], non_zero_indices[:, 0]))
non_zero_indices = non_zero_indices[perm]
diff = jnp.diff(non_zero_indices, axis=0)
uniq_mask = jnp.append(True, (diff != 0).any(axis=1))
```

### The Problem
On an NVIDIA Tesla V100 16GB GPU, `jnp.lexsort` on a 2-tuple of 24M float/integer coordinates caused XLA to build an indirect sorting network with heavy comparator scratchpads. During load step 2 of `AngleInterlock`, XLA attempted to allocate an 8.81 GiB scratch buffer in `jit__calculate_jacobian_unique_nnz`, throwing `RESOURCE_EXHAUSTED` and crashing the solver because peak process memory pushed past the JAX BFC allocator limit (~12 GiB under default 75% preallocation).

## Considered Options

1. **Host-Side CPU Sorting (NumPy `np.unique` / `np.lexsort`):**
   - *Pros:* Zero GPU VRAM consumption.
   - *Cons:* Single-threaded generation, conversion, and sorting of 24M elements on host CPU took ~80–90 seconds per preprocess call, destroying interactive simulation performance.

2. **Batched/Chunked GPU `lexsort`:**
   - *Pros:* Bounds peak VRAM to smaller chunks.
   - *Cons:* Requires iterative merging of chunked sparsity patterns, complex dynamic loops, and high kernel launch overhead.

3. **64-bit 1D Bit-Packed Radix Sort on GPU (Chosen):**
   - Pack 2D `(row, col)` coordinate pairs into a single 64-bit unsigned/positive integer `key`:
     $$\text{key} = (\text{row} \ll 32) \mid (\text{col} \ \& \ \text{0xFFFFFFFF})$$
   - *Pros:* 
     - A 1D array of 64-bit scalar primitives allows XLA/CUDA to compile `jnp.sort(keys)` directly into **NVIDIA CUB `DeviceRadixSort::SortKeys`**.
     - Radix sort runs in $O(N)$ linear time without element-to-element comparisons or index permutation scratch buffers.
     - Deduplication simplifies to a 1D adjacent difference: `jnp.diff(sorted_keys) != 0`.
     - Execution time on GPU is $\sim 3\text{ ms}$.
   - *Cons:* Restricts single-node DOF indices to $2^{31} - 1 \approx 2.14 \times 10^9$ to prevent sign-bit overflow in signed `int64`.

## Decision

1. **Adopt Bit-Packed 64-bit Keys for GPU Deduplication:**
   We pack `(row, col)` pairs using bitwise left-shift (`<< 32`), 32-bit masking (`& 0xFFFFFFFF`), and bitwise OR (`|`). Because integer comparison evaluates the most significant bits first, sorting 1D keys numerically is mathematically equivalent to lexicographical sorting by `(row, col)` in row-major order.
2. **Defensive DOF Capacity Bounds ($2^{31} - 1$):**
   Because signed `int64` reserves Bit 63 as the sign bit, DOF indices $\ge 2^{31}$ would flip Bit 63 to 1, producing negative numbers and corrupting radix sort order. We enforce:
   - An upfront assertion in `preprocess_bvp_initial`: `assert n_total_dofs <= 2_147_483_647`.
   - A runtime device guard in `__get_jacobian_packed_keys` using `jax.debug.callback(_check_dof_limit, jnp.max(dof_map))` so out-of-range indices immediately fail with a descriptive `ValueError`.
3. **Telemetry & Fallback:**
   - Integrated `jax.devices()[0].memory_stats()["peak_bytes_in_use"]` into `SegmentProfiler` to continuously track and print `Peak GPU VRAM In Use` on all simulation runs.
   - Provided an environment variable `FE_JAX_NNZ_METHOD` (`packed` by default, `lexsort` for debugging/legacy comparison).

## Consequences & Empirical Results

- **Peak GPU VRAM across Full Solve:**
  In a 2-step `AngleInterlock` simulation (with 7 fibers/tow and a total of 202048 nodes and 201152 elements) on a 16GB V100 GPU:
  - Old `lexsort`: **11.767 GiB** peak GPU VRAM (crashed without manual memory overrides).
  - New `packed`: **7.690 GiB** peak GPU VRAM.
  - **Net Savings:** **4.077 GiB** of GPU VRAM freed across the simulation, providing over 8.3 GiB of headroom.
