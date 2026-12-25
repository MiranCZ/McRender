use glam::Vec3;
use std::collections::HashSet;
use winit::keyboard::KeyCode;

pub struct Camera {
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub speed: f32,
    keys: HashSet<KeyCode>,
    pub looking: bool,
}

impl Camera {
    pub fn new(pos: Vec3) -> Self {
        Self {
            pos,
            yaw: 0.0,
            pitch: -0.2,
            speed: 24.0,
            keys: HashSet::new(),
            looking: false,
        }
    }

    pub fn forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(cp * cy, sp, cp * sy).normalize()
    }

    pub fn right(&self) -> Vec3 {
        self.forward().cross(Vec3::Y).normalize_or(Vec3::X)
    }

    pub fn up(&self) -> Vec3 {
        self.right().cross(self.forward()).normalize_or(Vec3::Y)
    }

    pub fn key(&mut self, code: KeyCode, pressed: bool) {
        if pressed {
            self.keys.insert(code);
        } else {
            self.keys.remove(&code);
        }
    }

    /// Drop every held key. Whoever stops feeding this camera events has to call
    /// it: a key held when input was taken away never sends its release, and the
    /// camera would lurch off the moment input came back.
    pub fn release_all(&mut self) {
        self.keys.clear();
    }

    /// Returns true if this actually turned the camera, which is what marks the
    /// camera as being driven.
    pub fn mouse_delta(&mut self, dx: f32, dy: f32) -> bool {
        if !self.looking || (dx == 0.0 && dy == 0.0) {
            return false;
        }
        self.yaw += dx * 0.0022;
        // Stop just short of the poles so `forward x Y` never degenerates.
        self.pitch = (self.pitch - dy * 0.0022).clamp(-1.5533, 1.5533);
        true
    }

    /// Returns true if the camera actually moved, which is what resets accumulation.
    pub fn update(&mut self, dt: f32) -> bool {
        let mut dir = Vec3::ZERO;
        let f = self.forward();
        let r = self.right();
        for (code, v) in [
            (KeyCode::KeyW, f),
            (KeyCode::KeyS, -f),
            (KeyCode::KeyD, r),
            (KeyCode::KeyA, -r),
            (KeyCode::Space, Vec3::Y),
            (KeyCode::ControlLeft, -Vec3::Y),
        ] {
            if self.keys.contains(&code) {
                dir += v;
            }
        }
        if dir == Vec3::ZERO {
            return false;
        }
        let boost = if self.keys.contains(&KeyCode::ShiftLeft) { 6.0 } else { 1.0 };
        self.pos += dir.normalize() * self.speed * boost * dt;
        true
    }
}
