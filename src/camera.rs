use nalgebra::{Matrix3, Matrix3x4, Point2, Point3, Vector3};

/// Pinhole camera: intrinsics K, rotation R, translation t.
/// Projection matrix P = K * [R | t]  (3x4).
#[derive(Debug, Clone)]
pub struct Camera {
    pub k: Matrix3<f64>,        // intrinsics
    pub r: Matrix3<f64>,        // rotation (world -> camera)
    pub t: Vector3<f64>,        // translation (world -> camera)
}

impl Camera {
    pub fn new(k: Matrix3<f64>, r: Matrix3<f64>, t: Vector3<f64>) -> Self {
        Self { k, r, t }
    }

    /// Build the 3x4 projection matrix P = K [R | t].
    pub fn projection_matrix(&self) -> Matrix3x4<f64> {
        let mut rt = Matrix3x4::zeros();
        rt.fixed_view_mut::<3, 3>(0, 0).copy_from(&self.r);
        rt.fixed_view_mut::<3, 1>(0, 3).copy_from(&self.t);
        self.k * rt
    }

    /// Project a 3D world point into 2D pixel coordinates.
    pub fn project(&self, world: &Point3<f64>) -> Point2<f64> {
        let p = self.projection_matrix();
        let homog = p * world.to_homogeneous(); // Vector3 (x, y, w)
        Point2::new(homog.x / homog.z, homog.y / homog.z)
    }
}