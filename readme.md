 Triangulation Demo (Rust)

A minimal but geometrically correct **stereo triangulation** pipeline
in Rust, exploring the multiple-view geometry that underpins
photogrammetry, Structure-from-Motion (SfM), and structured-light
3D scanning.

Built as a focused exercise in applying 20+ years of C++ systems and
computer-vision experience to Rust.

## What it does

Given two calibrated cameras and matched 2D observations of the same
3D points, it recovers the 3D structure:

```
Calibrated cameras (K, R, t)
        +
2D correspondences (left, right pixels)
        │
        ▼
  Linear triangulation (DLT via SVD)
        │
        ▼
   3D point cloud  ──►  reprojection error  ──►  PLY export
```

## Key concepts implemented

| Concept | Where |
|---|---|
| Pinhole camera model, projection matrix `P = K[R\|t]` | `camera.rs` |
| Forward projection (3D → 2D) | `camera.rs` |
| Linear triangulation (DLT, solved via SVD) | `triangulation.rs` |
| Reprojection error (the metric bundle adjustment minimizes) | `triangulation.rs` |
| Parallel triangulation of large point sets (rayon) | `triangulation.rs` |
| Point cloud export to PLY, colored by error | `ply.rs` |

## Performance

Triangulation is *embarrassingly parallel* — each point is
independent. The set-level API uses `rayon`'s `par_iter`, scaling
linearly across cores:

```
Triangulated 1,000,000 points in ~36.4129 ms (N threads)
Mean reprojection error: ~1e-12 px
```

## Run

```bash
cargo run --release
```

Produces `cloud.ply`, viewable in MeshLab, CloudCompare, or Blender.
Points are colored green→red by reprojection error.

## Tests

```bash
cargo test
```

Verifies that triangulating synthetic projections recovers the
ground-truth 3D points to within 1e-6.

## Relation to SfM / photogrammetry

Structure-from-Motion uses the same building blocks:
- **camera models** (intrinsics/extrinsics, distortion)
- **triangulation** to recover 3D structure
- **reprojection error** minimized globally by **bundle adjustment**

The main difference: SfM recovers correspondences via feature
detection & matching across moving cameras, whereas in structured
light (a related project of mine) correspondences come from a
projected phase-shift + Gray-code pattern.

## Tech

Rust • nalgebra (linear algebra, SVD) • rayon (parallelism)

## License

MIT