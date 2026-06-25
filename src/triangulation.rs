use nalgebra::{Matrix4, Point2, Point3, RowVector4};
use crate::camera::Camera;
use rayon::prelude::*;

/// A pair of matched observations: same 3D point seen in both cameras.
#[derive(Debug, Clone, Copy)]
pub struct Correspondence {
    pub left: Point2<f64>,
    pub right: Point2<f64>,
}

/// Result of triangulating one correspondence.
#[derive(Debug, Clone, Copy)]
pub struct TriangulatedPoint {
    pub point: Point3<f64>,
    pub reprojection_error: f64,
}

/// Triangulate a whole set of correspondences in parallel (rayon).
///
/// CPU-bound, embarrassingly parallel: each point is independent,
/// so par_iter scales linearly across cores. This is exactly the
/// pattern used for dense stereo / large image sets.
pub fn triangulate_set(
    cam1: &Camera,
    cam2: &Camera,
    matches: &[Correspondence],
) -> Vec<TriangulatedPoint> {
    matches
        .par_iter()
        .map(|c| {
            let point = triangulate_dlt(cam1, &c.left, cam2, &c.right);
            let err = reprojection_error(cam1, &c.left, cam2, &c.right, &point);
            TriangulatedPoint { point, reprojection_error: err }
        })
        .collect()
}

/// Linear triangulation (Direct Linear Transform).
/// Given the same 3D point seen in two cameras at pixel x1, x2,
/// recover its 3D position by solving A * X = 0 via SVD.
///
/// This is the core of stereo / SfM 3D reconstruction.
pub fn triangulate_dlt(
    cam1: &Camera,
    x1: &Point2<f64>,
    cam2: &Camera,
    x2: &Point2<f64>,
) -> Point3<f64> {
    let p1 = cam1.projection_matrix();
    let p2 = cam2.projection_matrix();

    // For each view: x * (p_row3) - (p_row1) = 0
    //                y * (p_row3) - (p_row2) = 0
    let r1 = RowVector4::new(p1[(0,0)], p1[(0,1)], p1[(0,2)], p1[(0,3)]);
    let r2 = RowVector4::new(p1[(1,0)], p1[(1,1)], p1[(1,2)], p1[(1,3)]);
    let r3 = RowVector4::new(p1[(2,0)], p1[(2,1)], p1[(2,2)], p1[(2,3)]);

    let s1 = RowVector4::new(p2[(0,0)], p2[(0,1)], p2[(0,2)], p2[(0,3)]);
    let s2 = RowVector4::new(p2[(1,0)], p2[(1,1)], p2[(1,2)], p2[(1,3)]);
    let s3 = RowVector4::new(p2[(2,0)], p2[(2,1)], p2[(2,2)], p2[(2,3)]);

    let mut a = Matrix4::zeros();
    a.set_row(0, &(x1.x * r3 - r1));
    a.set_row(1, &(x1.y * r3 - r2));
    a.set_row(2, &(x2.x * s3 - s1));
    a.set_row(3, &(x2.y * s3 - s2));

    // Solve A X = 0: X is the right singular vector with smallest
    // singular value (last column of V).
    let svd = a.svd(true, true);
    let v_t = svd.v_t.expect("SVD failed to produce V^T");
    let x_homog = v_t.row(3).transpose(); // Vector4

    // Dehomogenize.
    Point3::new(
        x_homog[0] / x_homog[3],
        x_homog[1] / x_homog[3],
        x_homog[2] / x_homog[3],
    )
}



/// Reprojection error: how far the triangulated point lands from
/// the observed pixels when projected back. This is the same
/// metric bundle adjustment minimizes.
pub fn reprojection_error(
    cam1: &Camera, x1: &Point2<f64>,
    cam2: &Camera, x2: &Point2<f64>,
    world: &Point3<f64>,
) -> f64 {
    let e1 = (cam1.project(world) - x1).norm();
    let e2 = (cam2.project(world) - x2).norm();
    (e1 + e2) / 2.0
}