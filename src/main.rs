mod camera;
mod triangulation;
mod ply;

use nalgebra::{Matrix3, Point3, Vector3};
use camera::Camera;
use triangulation::{triangulate_dlt, reprojection_error};
use triangulation::{triangulate_set, Correspondence};
use std::time::Instant;

fn demo_parallel(cam1: &Camera, cam2: &Camera) {
    // Generate a synthetic cloud of 1,000,000 ground-truth points.
    let n = 1_000_000;
    let truths: Vec<Point3<f64>> = (0..n)
        .map(|i| {
            let t = i as f64;
            Point3::new(
                (t * 0.001).sin() * 2.0,
                (t * 0.002).cos() * 2.0,
                5.0 + (t * 0.0005).sin(),
            )
        })
        .collect();

    // Project each into both cameras to build correspondences.
    let matches: Vec<Correspondence> = truths
        .iter()
        .map(|p| Correspondence {
            left: cam1.project(p),
            right: cam2.project(p),
        })
        .collect();

    let start = Instant::now();
    let recovered = triangulate_set(cam1, cam2, &matches);
    let elapsed = start.elapsed();

    let mean_err: f64 =
        recovered.iter().map(|r| r.reprojection_error).sum::<f64>()
            / recovered.len() as f64;

    println!("Triangulated {} points in {:?}", recovered.len(), elapsed);
    println!("Mean reprojection error: {:.2e} px", mean_err);
    println!("Threads used: {}", rayon::current_num_threads());

    let recovered = triangulate_set(&cam1, &cam2, &matches);
    ply::write_ply("cloud.ply", &recovered);
    println!("Wrote cloud.ply ({} points)", recovered.len());
}

fn main() -> anyhow::Result<()> {
    // Shared intrinsics (fx=fy=800, principal point at 320,240).
    let k = Matrix3::new(
        800.0,   0.0, 320.0,
          0.0, 800.0, 240.0,
          0.0,   0.0,   1.0,
    );

    // Camera 1 at the origin, looking down +Z.
    let cam1 = Camera::new(k, Matrix3::identity(), Vector3::zeros());

    // Camera 2 shifted along X (a stereo baseline of 1.0).
    // In world->camera form, t = -R * C, with R = I and C = (1,0,0).
    let cam2 = Camera::new(k, Matrix3::identity(), Vector3::new(-1.0, 0.0, 0.0));

    // Ground-truth 3D point.
    let truth = Point3::new(0.5, -0.3, 5.0);

    // Synthesize the observed pixels (forward projection).
    let x1 = cam1.project(&truth);
    let x2 = cam2.project(&truth);
    println!("Observed pixels: left {:?}, right {:?}", x1, x2);

    // Recover 3D from the two views.
    let recovered = triangulate_dlt(&cam1, &x1, &cam2, &x2);
    println!("Ground truth : {:?}", truth);
    println!("Triangulated : {:?}", recovered);

    let err = reprojection_error(&cam1, &x1, &cam2, &x2, &recovered);
    println!("Reprojection error: {:.6} px", err);

    demo_parallel(&cam1, &cam2);

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Matrix3, Vector3};

    #[test]
    fn triangulation_recovers_known_point() {
        let k = Matrix3::new(800.0,0.0,320.0, 0.0,800.0,240.0, 0.0,0.0,1.0);
        let cam1 = Camera::new(k, Matrix3::identity(), Vector3::zeros());
        let cam2 = Camera::new(k, Matrix3::identity(), Vector3::new(-1.0,0.0,0.0));
        let truth = Point3::new(0.5, -0.3, 5.0);
        let x1 = cam1.project(&truth);
        let x2 = cam2.project(&truth);
        let got = triangulate_dlt(&cam1, &x1, &cam2, &x2);
        assert!((got - truth).norm() < 1e-6);
    }
}