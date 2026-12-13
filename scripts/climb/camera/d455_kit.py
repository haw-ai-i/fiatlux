"""Unitree's D455 head kit (from ``unitree_ros/robots/g1_description/g1_comp.urdf``) on our 29-DoF G1, in sim.

Three parts, each optional, all applied to an env cfg by :func:`add_d455_kit` (call it AFTER ``swap_robot_variant``):
  * visual  -- the bracket (``head_servo_link``), the XL330 pan servo and the D455, as meshes under ``torso_link``;
               render-only by default, or with ``collision=True`` each mesh is also a convex-hull collider, so the
               kit is part of torso_link's collision shape (it can no longer pass through the socket, fixture or
               ceiling; added 2026-12-08 after a success with the kit inside the socket). Mass is unchanged either
               way: torso_link's authored MassAPI (below) overrides any collider-derived mass;
  * camera  -- a ``TiledCamera`` on the D455's lens face, aimed along the lens normal measured from the mesh;
  * mass    -- the kit's mass, CoM and inertia folded into ``torso_link``'s authored MassAPI (parallel axis), so
               physics carries it without adding a body to the articulation.

Geometry: in g1_comp the kit hangs off ``torso_link`` and that model's ``d435_link`` sits at our torso offset to the
0.1 mm, so the frames transfer unchanged. Pan and tilt are FIXED (no new joints). The lens face of d455_link.STL
already points 40.0 deg down at ``d455_joint = 0`` (42.3 with the XL330 mount's pitch); the joint stops at -20 deg,
so 22.3 deg below the torso's forward axis is the highest the real kit can look, and that is the default.

Mass (kg): bracket 0.548 and XL330 (with horn) 0.047 from g1_comp's inertials; the D455 at 0.116 (Intel's D400
datasheet figure; g1_comp says 0.096), its inertia scaled with it. Total 0.711 kg, ~0.49 m above the torso origin.
The bracket's 548 g is Unitree's number and the least certain of the three.
"""

import math
import os

import numpy as np

# Meshes are assets, not code: like every other asset they live under FIATLUX_ASSETS_DIR (default <repo>/assets), in
# g1_d455_head/. Its contents come from Unitree's unitree_ros (robots/g1_description): g1_comp.urdf and the
# head_servo_link / xl330_link / d455_link STLs, plus the G1's own head_link.STL (for lidar_occlusion.py).
# FX_D455_MESH_DIR overrides the folder.
_ASSETS_DIR = os.environ.get(
    "FIATLUX_ASSETS_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "assets")
)
MESH_DIR = os.path.abspath(
    os.path.expanduser(os.environ.get("FX_D455_MESH_DIR", os.path.join(_ASSETS_DIR, "g1_d455_head")))
)


def mesh_path(name: str) -> str:
    """A file in MESH_DIR, or a FileNotFoundError that says where the D455 kit's meshes come from."""
    path = os.path.join(MESH_DIR, name)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{path} missing: put Unitree's g1_comp.urdf and the head_servo_link / xl330_link / d455_link / head_link "
            f"STLs (unitree_ros, robots/g1_description) in {MESH_DIR}, or point FX_D455_MESH_DIR at them"
        )
    return path


SERVO_ORIGIN = np.array([0.0039635, 0.0, -0.047])  # head_servo_joint (fixed)
XL330_XYZ, XL330_PITCH = np.array([0.030518, 0.0, 0.52486]), 0.039968  # xl330_joint origin; axis z (pan)
D455_XYZ = np.array([0.0295, 0.0, 0.013])  # d455_joint origin; axis y (tilt)
D455_LIMITS = (-0.3491, 1.5708)  # d455_joint
LENS_PITCH = math.radians(40.02)  # lens-face normal, measured from d455_link.STL
LENS_IN_D455 = np.array([0.0402, 0.0, -0.0221])  # lens-face centre, measured from d455_link.STL
TILT_MAX_UP = 22.3  # deg below forward: the joint's -20 deg stop

# (mass kg, CoM in the link frame, diagonal inertia about that CoM in the link frame [ixx, iyy, izz, ixy, ixz, iyz])
D455_MASS_REAL = 0.116
KIT_INERTIA = {
    "head_servo_link": (0.54796, (0.0012943, -0.00018754, 0.49801), None),
    "xl330_link": (0.047, (0.01384, -0.000511, 0.0098), None),
    "d455_link": (
        D455_MASS_REAL,
        (0.030219, -0.000416, -0.011779),
        np.array([0.0001232, 0.000106321, 0.000194649, -3.1e-08, 3.1246e-05, -5e-09]) * (D455_MASS_REAL / 0.096),
    ),
}


def _read_urdf_inertia(name):
    """head_servo_link and xl330_link inertia tensors straight from the copied g1_comp.urdf."""
    import xml.etree.ElementTree as ET

    root = ET.parse(mesh_path("g1_comp.urdf")).getroot()
    for link in root.findall("link"):
        if link.get("name") == name:
            i = link.find("inertial/inertia")
            return np.array([float(i.get(k)) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")])
    raise KeyError(name)


def rot_y(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def quat_wxyz(R):
    """Rotation matrix (column-vector convention) -> (w, x, y, z)."""
    w = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    if w > 1e-6:
        return (w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w))
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(max(0.0, 1.0 + R[i, i] - R[j, j] - R[k, k])) * 2.0
    q = [0.0, 0.0, 0.0, 0.0]
    q[0] = (R[k, j] - R[j, k]) / s
    q[1 + i] = s / 4.0
    q[1 + j] = (R[j, i] + R[i, j]) / s
    q[1 + k] = (R[k, i] + R[i, k]) / s
    return tuple(q)


def kit_poses(tilt_deg=TILT_MAX_UP, pan_deg=0.0, vendor_range=None):
    """Every kit part's (position, rotation) in torso_link's frame, plus the camera's. Refuses unreachable tilts."""
    tilt_joint = math.radians(tilt_deg) - XL330_PITCH - LENS_PITCH
    if abs(tilt_joint - D455_LIMITS[0]) < math.radians(0.2):
        tilt_joint = D455_LIMITS[0]
    # FX_D455_VENDOR_RANGE=1 (opt-in): accept the VENDOR's pitch range instead of g1_comp.urdf's joint limits. The
    # retail "Unitree G1 Dual-DOF Head Module" lists pitch -90..+22.7 deg (read as: 90 down .. 22.7 up), whose product
    # photo shows the D455 level; the URDF's visual-only mesh + limits cap it at 22.3 deg DOWN. Here tilt_deg is
    # degrees below horizontal, so the vendor range is [-22.7, 90]. The mesh is posed by the same joint formula.
    if vendor_range is None:
        vendor_range = os.environ.get("FX_D455_VENDOR_RANGE") == "1"
    if vendor_range:
        if not -22.7 <= tilt_deg <= 90.0:
            raise ValueError(f"tilt {tilt_deg} deg is outside the vendor's pitch range (22.7 up .. 90 down)")
    elif not D455_LIMITS[0] <= tilt_joint <= D455_LIMITS[1]:
        raise ValueError(
            f"tilt {tilt_deg} deg needs d455_joint {math.degrees(tilt_joint):.1f} deg, outside the real "
            f"joint's [{math.degrees(D455_LIMITS[0]):.0f}, {math.degrees(D455_LIMITS[1]):.0f}] deg"
        )
    xl_p = SERVO_ORIGIN + XL330_XYZ
    xl_R = rot_y(XL330_PITCH) @ rot_z(math.radians(pan_deg))
    d455_p = xl_p + xl_R @ D455_XYZ
    d455_R = xl_R @ rot_y(tilt_joint)
    cam_R = d455_R @ rot_y(LENS_PITCH)
    return {
        "head_servo_link": (SERVO_ORIGIN, np.eye(3)),
        "xl330_link": (xl_p, xl_R),
        "d455_link": (d455_p, d455_R),
        "camera": (d455_p + d455_R @ LENS_IN_D455 + cam_R @ np.array([0.003, 0.0, 0.0]), cam_R),
        "tilt_joint_deg": math.degrees(tilt_joint),
    }


def kit_mass_properties(tilt_deg=TILT_MAX_UP, pan_deg=0.0, vendor_range=None):
    """Total kit mass, its CoM in torso_link's frame, and its 3x3 inertia about that CoM (torso axes)."""
    poses = kit_poses(tilt_deg, pan_deg, vendor_range)
    parts = []
    for name, (m, com, inert) in KIT_INERTIA.items():
        if inert is None:
            inert = _read_urdf_inertia(name)
        ixx, iyy, izz, ixy, ixz, iyz = inert
        I_link = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
        p, R = poses[name]
        parts.append((m, p + R @ np.asarray(com), R @ I_link @ R.T))
    M = sum(m for m, _, _ in parts)
    c = sum(m * x for m, x, _ in parts) / M
    I = sum(Ii + m * ((x - c) @ (x - c) * np.eye(3) - np.outer(x - c, x - c)) for m, x, Ii in parts)
    return M, c, I


def _combine_into_torso(stage, prim_path, M_k, c_k, I_k, log):
    from pxr import Gf, UsdPhysics

    torso = stage.GetPrimAtPath(f"{prim_path}/torso_link")
    if not torso.IsValid():
        raise RuntimeError(f"no torso_link under {prim_path}")
    api = UsdPhysics.MassAPI(torso)
    m_t = api.GetMassAttr().Get() if api and api.GetMassAttr() else None
    if not m_t:
        raise RuntimeError("torso_link has no authored mass; cannot fold the kit in by parallel axis")
    c_t = np.array(api.GetCenterOfMassAttr().Get())
    d_t = np.array(api.GetDiagonalInertiaAttr().Get())
    q = api.GetPrincipalAxesAttr().Get()
    R_t = np.eye(3)
    if q is not None:
        w, (x, y, z) = q.GetReal(), q.GetImaginary()
        R_t = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
    I_t = R_t @ np.diag(d_t) @ R_t.T
    M = m_t + M_k
    c = (m_t * c_t + M_k * c_k) / M
    I = sum(
        Ii + m * ((x - c) @ (x - c) * np.eye(3) - np.outer(x - c, x - c))
        for m, x, Ii in ((m_t, c_t, I_t), (M_k, c_k, I_k))
    )
    evals, evecs = np.linalg.eigh(I)
    if np.linalg.det(evecs) < 0:
        evecs[:, 0] *= -1
    api.GetMassAttr().Set(float(M))
    api.GetCenterOfMassAttr().Set(Gf.Vec3f(*c.tolist()))
    api.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*evals.tolist()))
    api.CreatePrincipalAxesAttr().Set(Gf.Quatf(*[float(v) for v in quat_wxyz(evecs)]))
    log(
        f"[KIT  ] torso_link mass {m_t:.3f} -> {M:.3f} kg, CoM ({c_t[0]:+.4f}, {c_t[1]:+.4f}, {c_t[2]:+.4f}) -> "
        f"({c[0]:+.4f}, {c[1]:+.4f}, {c[2]:+.4f}) m, inertia diag {np.round(d_t, 5).tolist()} -> {np.round(evals, 5).tolist()}"
    )


def write_head_usd(path, poses, collision=False):
    """The three kit meshes as one USD, authored in torso_link's frame; render-only unless ``collision``, which makes
    each mesh a convex-hull collider (referenced under torso_link, the colliders join that rigid body)."""
    import trimesh

    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    final, path = path, f"{path[:-5]}.tmp{os.getpid()}.usda"  # written aside, then renamed: parallel runs (Koa's
    stage = Usd.Stage.CreateNew(path)  # 8 workers on one Lustre path) must never open a half-written file
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/d455_head")
    stage.SetDefaultPrim(root.GetPrim())
    colours = {"head_servo_link": (0.12, 0.12, 0.13), "xl330_link": (0.05, 0.05, 0.05), "d455_link": (0.55, 0.56, 0.58)}
    for name in colours:
        pos, R = poses[name]
        m = trimesh.load(mesh_path(name + ".STL"))
        x = UsdGeom.Xform.Define(stage, f"/d455_head/{name}")
        x.AddTranslateOp().Set(Gf.Vec3d(*pos.tolist()))
        x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*quat_wxyz(R)))
        g = UsdGeom.Mesh.Define(stage, f"/d455_head/{name}/mesh")
        g.CreatePointsAttr([Gf.Vec3f(*v) for v in m.vertices.tolist()])
        g.CreateFaceVertexCountsAttr([3] * len(m.faces))
        g.CreateFaceVertexIndicesAttr(m.faces.flatten().tolist())
        g.CreateSubdivisionSchemeAttr("none")
        g.CreateDisplayColorAttr([Gf.Vec3f(*colours[name])])
        if collision:
            UsdPhysics.CollisionAPI.Apply(g.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr().Set(UsdPhysics.Tokens.convexHull)
    stage.GetRootLayer().Save()
    os.replace(path, final)


def d455_camera_cfg(poses, width=640, height=360, hfov_deg=90.0, name="cam_d455"):
    """The D455 colour camera: HFOV 90 (Intel: 90 x 65 at 1280x800); 640x360 = its 720p band, VFOV 58.7."""
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import TiledCameraCfg

    pos, R = poses["camera"]
    focal = 15.13
    return TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link/" + name,
        height=height,
        width=width,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=focal,
            horizontal_aperture=2 * focal * math.tan(math.radians(hfov_deg) / 2),
            clipping_range=(0.02, 30.0),
        ),
        offset=TiledCameraCfg.OffsetCfg(pos=tuple(float(v) for v in pos), rot=quat_wxyz(R), convention="world"),
    )


def add_d455_kit(
    cfg,
    tilt_deg=TILT_MAX_UP,
    pan_deg=0.0,
    *,
    visual=True,
    camera=True,
    mass=True,
    usd_dir=None,
    log=print,
    vendor_range=None,
    collision=False,
):
    """Put the kit on this env's robot. Call AFTER swap_robot_variant (the mass rides on the robot's spawn function).
    ``collision`` (needs ``visual``) gives the kit meshes convex-hull colliders on torso_link; off = the old render-only kit."""
    poses = kit_poses(tilt_deg, pan_deg, vendor_range)
    log(
        f"[KIT  ] D455 axis {tilt_deg:.1f} deg down (d455_joint {poses['tilt_joint_deg']:.1f} deg), pan {pan_deg:.1f}; "
        f"visual {visual}, camera {camera}, mass {mass}, collision {bool(collision and visual)}"
    )
    if visual:
        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg

        usd_dir = usd_dir or os.path.join(MESH_DIR, "usd")
        os.makedirs(usd_dir, exist_ok=True)
        usd = os.path.join(usd_dir, f"d455_head_tilt{tilt_deg:.1f}_pan{pan_deg:.1f}{'_col' if collision else ''}.usda")
        write_head_usd(usd, poses, collision=collision)
        cfg.scene.d455_head = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Robot/torso_link/d455_head", spawn=sim_utils.UsdFileCfg(usd_path=usd)
        )
    if camera:
        cfg.scene.cam_d455 = d455_camera_cfg(poses)
    if mass:
        from fiatlux_task.robots.g1 import _wrap_robot_spawn

        M_k, c_k, I_k = kit_mass_properties(tilt_deg, pan_deg, vendor_range)
        log(f"[KIT  ] kit {M_k:.3f} kg, CoM in torso ({c_k[0]:+.4f}, {c_k[1]:+.4f}, {c_k[2]:+.4f}) m")
        _wrap_robot_spawn(
            cfg, "d455_kit_mass", lambda stage, prim_path: _combine_into_torso(stage, prim_path, M_k, c_k, I_k, log)
        )
    return poses
