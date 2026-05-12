"""
Bilateral Laplacian smoothing for per-vertex semantic features on mesh.
- Supports PCA dimension-specific files via --n_components
  (reads _dim{N} files and overwrites in place for pipeline compatibility)
- Zero-feature vertices are protected: they don't corrupt valid features
- Optional: propagate features from valid neighbors to zero-feature vertices
- Feature-guided bilateral weights preserve semantic boundaries

Usage (PCA pipeline — reads/overwrites dim-specific files in place):
    python smooth_mesh_features.py \
        --dataset_path /path/to/dataset \
        --n_components 64 \
        --mode uniform \
        --lam 0.5 \
        --iterations 5

Usage (legacy, non-PCA — writes with suffix):
    python smooth_mesh_features.py \
        --dataset_path /path/to/dataset \
        --mode bilateral \
        --lam 0.5 \
        --iterations 5 \
        --sigma -1 \
        --fill_zero
"""

import numpy as np
import open3d as o3d
import scipy.sparse as sp
import argparse
import os
import time


def build_adjacency(triangles, num_vertices):
    """Build sparse adjacency matrix from mesh faces."""
    v0, v1, v2 = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    rows = np.concatenate([v0, v0, v1, v1, v2, v2])
    cols = np.concatenate([v1, v2, v0, v2, v0, v1])
    data = np.ones(len(rows), dtype=np.float32)
    A = sp.coo_matrix((data, (rows, cols)), shape=(num_vertices, num_vertices))
    A = A.tocsr()
    A.data[:] = 1.0
    return A


# ============================================================
# Diagnostics
# ============================================================
def diagnose_features(features, A):
    """Print detailed statistics about feature distribution."""
    norms = np.linalg.norm(features, axis=1)
    zero_mask = norms < 1e-8
    valid_mask = ~zero_mask

    n_zero = zero_mask.sum()
    n_valid = valid_mask.sum()
    n_total = len(features)

    print(f"\n  === Feature Diagnostics ===")
    print(f"  Total vertices:       {n_total}")
    print(f"  Zero-feature:         {n_zero} ({100*n_zero/n_total:.1f}%)")
    print(f"  Valid-feature:        {n_valid} ({100*n_valid/n_total:.1f}%)")

    if n_valid > 0:
        valid_norms = norms[valid_mask]
        print(f"  Valid feature norms:  mean={valid_norms.mean():.4f}, "
              f"std={valid_norms.std():.4f}, "
              f"min={valid_norms.min():.4f}, max={valid_norms.max():.4f}")

    # Check how many zero-feature vertices have valid neighbors
    rows, cols = A.nonzero()
    zero_with_valid_neighbor = 0
    if n_zero > 0:
        mask = zero_mask[rows] & valid_mask[cols]
        zero_verts_with_valid = np.unique(rows[mask])
        zero_with_valid_neighbor = len(zero_verts_with_valid)
        print(f"  Zero vertices with valid neighbors: {zero_with_valid_neighbor} "
              f"({100*zero_with_valid_neighbor/max(n_zero,1):.1f}% of zero vertices)")
        isolated_zero = n_zero - zero_with_valid_neighbor
        print(f"  Fully isolated zero vertices:       {isolated_zero}")

    print(f"  ===========================\n")
    return zero_mask, valid_mask


# ============================================================
# Sigma estimation (zero-aware)
# ============================================================
def estimate_sigma(features, A, valid_mask, percentile=50):
    """
    Estimate sigma from pairwise feature distances,
    only considering edges between two valid (non-zero) vertices.
    """
    rows, cols = A.nonzero()

    edge_valid = valid_mask[rows] & valid_mask[cols]
    num_total = len(rows)
    num_valid = edge_valid.sum()
    print(f"  Edges: {num_total} total, {num_valid} valid-valid "
          f"({100*num_valid/num_total:.1f}%)")

    if num_valid == 0:
        print("  WARNING: No valid-valid edges, fallback sigma=0.1")
        return 0.1

    rows_v = rows[edge_valid]
    cols_v = cols[edge_valid]
    diff = features[rows_v] - features[cols_v]
    dists = np.sqrt(np.sum(diff ** 2, axis=1))

    nonzero_dists = dists[dists > 1e-8]
    if len(nonzero_dists) < 100:
        print(f"  WARNING: Only {len(nonzero_dists)} distinct edges, fallback sigma=0.1")
        return 0.1

    sigma = np.percentile(nonzero_dists, percentile)
    sigma = max(sigma, 1e-4)

    print(f"  Estimated sigma = {sigma:.6f} "
          f"(from {percentile}-th percentile of {len(nonzero_dists)} non-zero distances)")
    print(f"  Distance stats: mean={nonzero_dists.mean():.4f}, "
          f"median={np.median(nonzero_dists):.4f}, "
          f"std={nonzero_dists.std():.4f}, "
          f"p25={np.percentile(nonzero_dists, 25):.4f}, "
          f"p75={np.percentile(nonzero_dists, 75):.4f}")
    return sigma


# ============================================================
# Step 1: Fill zero-feature vertices from valid neighbors
# ============================================================
def fill_zero_features(features, A, valid_mask, iterations=10):
    """
    Propagate features to zero-feature vertices from their valid neighbors.
    Uses iterative diffusion: each round, zero vertices with valid neighbors
    get the average of those valid neighbors.

    This is separate from bilateral smoothing and only modifies zero vertices.
    """
    f = features.copy().astype(np.float64)
    current_valid = valid_mask.copy()
    A_csr = A.tocsr()

    total_filled = 0
    for it in range(iterations):
        zero_mask = ~current_valid
        if zero_mask.sum() == 0:
            print(f"    All vertices filled after {it} iterations")
            break

        rows, cols = A_csr.nonzero()

        fill_edges = zero_mask[rows] & current_valid[cols]

        if fill_edges.sum() == 0:
            print(f"    No more fillable vertices at iteration {it+1}")
            break

        W = sp.csr_matrix(
            (np.ones(fill_edges.sum(), dtype=np.float64),
             (rows[fill_edges], cols[fill_edges])),
            shape=A.shape
        )

        weighted_sum = W @ f
        w_count = np.array(W.sum(axis=1)).flatten()

        fillable = (w_count > 0) & zero_mask
        n_filled = fillable.sum()
        total_filled += n_filled

        f[fillable] = weighted_sum[fillable] / w_count[fillable, None]
        current_valid[fillable] = True

        print(f"    [Fill] Iteration {it+1}: filled {n_filled} vertices, "
              f"remaining zero: {(~current_valid).sum()}")

    print(f"    Total filled: {total_filled}, "
          f"remaining unfillable: {(~current_valid).sum()}")
    return f.astype(np.float32), current_valid


# ============================================================
# Step 2: Bilateral smoothing (zero-protected)
# ============================================================
def smooth_bilateral_fast(features, A, valid_mask, lam=0.5, iterations=3, sigma=0.1):
    """
    Bilateral smoothing that only operates on valid vertices
    and only considers valid neighbors.
    """
    f = features.copy().astype(np.float64)
    A_csr = A.tocsr()

    n_valid = valid_mask.sum()
    print(f"  Smoothing {n_valid} valid vertices (skipping {(~valid_mask).sum()} zero vertices)")

    for it in range(iterations):
        sigma_sq_2 = 2.0 * sigma ** 2
        rows, cols = A_csr.nonzero()

        edge_valid = valid_mask[rows] & valid_mask[cols]

        diff = f[rows] - f[cols]
        dist_sq = np.sum(diff ** 2, axis=1)

        weights = np.where(edge_valid, np.exp(-dist_sq / sigma_sq_2), 0.0)

        W = sp.csr_matrix((weights, (rows, cols)), shape=A.shape)
        weighted_sum = W @ f
        w_per_vertex = np.array(W.sum(axis=1)).flatten()

        update_mask = valid_mask & (w_per_vertex > 1e-12)
        neighbor_avg = np.zeros_like(f)
        neighbor_avg[update_mask] = (
            weighted_sum[update_mask] / w_per_vertex[update_mask, None]
        )

        f_new = f.copy()
        f_new[update_mask] = (1 - lam) * f[update_mask] + lam * neighbor_avg[update_mask]
        f = f_new

        change = np.linalg.norm(f[update_mask] - features.astype(np.float64)[update_mask], axis=1)
        print(f"  [Bilateral] Iter {it+1}/{iterations}, "
              f"updated {update_mask.sum()} verts, "
              f"mean_change={change.mean():.4f}")

    return f.astype(np.float32)


# ============================================================
# Uniform smoothing (zero-protected)
# ============================================================
def smooth_uniform(features, A, valid_mask, lam=0.5, iterations=5):
    """Uniform Laplacian smoothing, only among valid vertices."""
    f = features.copy().astype(np.float64)
    A_csr = A.tocsr()

    rows, cols = A_csr.nonzero()
    edge_valid = valid_mask[rows] & valid_mask[cols]

    A_valid = sp.csr_matrix(
        (np.ones(edge_valid.sum(), dtype=np.float64),
         (rows[edge_valid], cols[edge_valid])),
        shape=A.shape
    )
    degree = np.array(A_valid.sum(axis=1)).flatten()
    degree[degree == 0] = 1.0
    D_inv = sp.diags(1.0 / degree)
    A_norm = D_inv @ A_valid

    for i in range(iterations):
        neighbor_avg = A_norm @ f
        f_new = f.copy()
        f_new[valid_mask] = (1 - lam) * f[valid_mask] + lam * neighbor_avg[valid_mask]
        f = f_new
        print(f"  [Uniform] Iteration {i+1}/{iterations}")

    return f.astype(np.float32)


# ============================================================
# Main
# ============================================================
def update_ply(mesh, smoothed_features, output_path):
    smoothed_mesh = o3d.geometry.TriangleMesh()
    smoothed_mesh.vertices = mesh.vertices
    smoothed_mesh.triangles = mesh.triangles
    if mesh.has_vertex_normals():
        smoothed_mesh.vertex_normals = mesh.vertex_normals

    vis_feat = smoothed_features[:, :3].copy()
    vis_feat -= vis_feat.min(axis=0)
    mx = vis_feat.max(axis=0)
    mx[mx == 0] = 1.0
    vis_feat /= mx
    smoothed_mesh.vertex_colors = o3d.utility.Vector3dVector(vis_feat)
    o3d.io.write_triangle_mesh(output_path, smoothed_mesh)


def main():
    parser = argparse.ArgumentParser(
        description="Zero-aware bilateral mesh feature smoothing"
    )
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--n_components", type=int, default=None,
                        help="PCA dimension. If set, reads/writes dim-specific "
                             "files and overwrites in place for pipeline use.")
    parser.add_argument("--mode", type=str, default="bilateral",
                        choices=["uniform", "bilateral"])
    parser.add_argument("--lam", type=float, default=0.5,
                        help="Smoothing strength (0=no smooth, 1=full replace)")
    parser.add_argument("--iterations", type=int, default=5,
                        help="Number of smoothing iterations")
    parser.add_argument("--sigma", type=float, default=-1,
                        help="Bilateral sigma. -1=auto estimate")
    parser.add_argument("--sigma_percentile", type=float, default=50,
                        help="Percentile for sigma auto-estimation")
    parser.add_argument("--fill_zero", action="store_true",
                        help="Fill zero-feature vertices from valid neighbors before smoothing")
    parser.add_argument("--fill_iterations", type=int, default=5,
                        help="Max iterations for zero-feature filling")
    parser.add_argument("--suffix", type=str, default="_smooth",
                        help="Output suffix (only used when --n_components is NOT set)")
    args = parser.parse_args()

    dataset_path = args.dataset_path
    mesh_dir = os.path.join(dataset_path, "mesh")

    # ---- Determine input / output paths ----
    if args.n_components is not None:
        dim_tag = f"_dim{args.n_components}"
        feature_path = os.path.join(mesh_dir, f"fused_feature_attributes{dim_tag}.npy")
        mesh_path = os.path.join(mesh_dir, f"fused_mesh_feature{dim_tag}.ply")
        # Pipeline mode: overwrite in place so downstream render can read directly
        out_feature_path = feature_path
        out_mesh_path = mesh_path
        print(f"  [PCA pipeline mode] n_components={args.n_components}")
        print(f"  Will overwrite in place: {feature_path}")
    else:
        feature_path = os.path.join(mesh_dir, "fused_feature_attributes.npy")
        mesh_path = os.path.join(mesh_dir, "fused_mesh_feature.ply")
        out_feature_path = os.path.join(mesh_dir,
                                         f"fused_feature_attributes{args.suffix}.npy")
        out_mesh_path = os.path.join(mesh_dir,
                                      f"fused_mesh_feature{args.suffix}.ply")

    # Load
    print("[1/5] Loading...")
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    triangles = np.asarray(mesh.triangles)
    num_vertices = len(mesh.vertices)
    features = np.load(feature_path)
    assert features.shape[0] == num_vertices
    print(f"  {num_vertices} vertices, {len(triangles)} faces, "
          f"feature dim={features.shape[1]}")

    # Build adjacency
    print("[2/5] Building adjacency...")
    A = build_adjacency(triangles, num_vertices)

    # Diagnostics
    print("[3/5] Diagnosing features...")
    zero_mask, valid_mask = diagnose_features(features, A)

    # Optional: fill zero features
    f = features.copy()
    current_valid = valid_mask.copy()
    if args.fill_zero:
        print("[3.5/5] Filling zero-feature vertices...")
        f, current_valid = fill_zero_features(f, A, current_valid, args.fill_iterations)
    else:
        print("[3.5/5] Skipping zero-feature fill (use --fill_zero to enable)")

    # Smooth
    print(f"[4/5] Smoothing (mode={args.mode}, lam={args.lam}, K={args.iterations})...")
    t0 = time.time()

    if args.mode == "bilateral":
        sigma = args.sigma
        if sigma <= 0:
            sigma = estimate_sigma(f, A, current_valid, args.sigma_percentile)
        smoothed = smooth_bilateral_fast(f, A, current_valid, args.lam, args.iterations, sigma)

    elif args.mode == "uniform":
        smoothed = smooth_uniform(f, A, current_valid, args.lam, args.iterations)

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.2f}s")

    # Stats
    diff = np.linalg.norm(smoothed - features, axis=1)
    diff_valid = diff[valid_mask]
    print(f"\n  Overall change (L2):   mean={diff.mean():.4f}, max={diff.max():.4f}")
    print(f"  Valid-vertex change:   mean={diff_valid.mean():.4f}, max={diff_valid.max():.4f}")
    if args.fill_zero:
        diff_filled = diff[zero_mask]
        n_actually_filled = (diff_filled > 1e-8).sum()
        print(f"  Filled zero vertices:  {n_actually_filled}/{zero_mask.sum()}")

    # Save
    print("\n[5/5] Saving...")
    np.save(out_feature_path, smoothed)
    print(f"  -> {out_feature_path}")
    update_ply(mesh, smoothed, out_mesh_path)
    print(f"  -> {out_mesh_path}")

    if args.n_components is not None:
        print(f"\n  ✅ Overwritten dim{args.n_components} files in place (pipeline mode)")
    print("\nDone!")


if __name__ == "__main__":
    main()