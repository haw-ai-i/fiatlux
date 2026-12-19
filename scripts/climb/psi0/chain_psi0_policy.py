"""Psi-0 chain policy at run time: the trained Psi-0 picks every SONIC token and all 14 Dex3 finger targets.

``record_climb.py --psi0 <host:port>`` (EVALUATION, opt-in) uses this in place of the steering layer: no floor-plan
route, no motion matching, no scripted hand-over, no scripted grip. What the policy observes is what the pack
(``chain_to_psi0.py`` -> ``scripts/psi0/build_psi0_pack.py`` on the psi0 branch) gave it in training:

  image   the main camera: the G1's own head camera (``ego_camera``, 512x512), centre 16:9 crop (512x288) then
          area-scaled to 480x270, as the pack builder does (``crop=...,scale=480:270:flags=area``)
  image2  ONLY when the server's checkpoint expects ``observation.images.d455`` (a two-camera pack,
          build_psi0_pack_2cam.py, psi0 branch): the D455 kit above the head (``cam_d455``, 640x360, so the crop is a
          no-op), area-scaled to 480x270. Needs record_climb --d455_kit. A one-camera checkpoint gets the head camera only.
  state   45-D: 29 body joints in URDF order, both Dex3 hands thumb -> middle -> index (the pack's 43), 2 zero neck slots
  text    the pack's one task sentence

MODELS TRAINED BEFORE 2026-12-13 (on chain packs built before then) used the OLD camera order: the D455 kit as
observation.images.head and, in a two-camera pack, the G1 head camera as observation.images.g1_head. To run one:

    record_climb.py --psi0 HOST:PORT --d455_kit --psi0_old_camera_order ...

A one-camera old model cannot be recognised from its keys: without the flag it silently gets the G1 head camera where
it was trained on the D455. To train on more data in the old order, build it with the psi0/ converters as of commit
342b070 (before the order changed).

It returns a 30 Hz chunk, ``token(64) ++ hand(14) ++ neck(2)``; each 50 Hz tick plays the row in effect (zero-order
hold), the token snapped onto SONIC's FSQ grid. A new chunk is requested once the served rows are used up. The
fine-tuned SONIC decoder (T3, with its head-lidar ladder input) turns the token into the 29 body joints, exactly as in
the recorded chains.

The client is the benchmark's own Psi-0 adapter's (``fiatlux_task/psi0.py`` on the psi0 branch), copied so this
branch does not depend on that one.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

INSTRUCTION = "carry the light bulb to the ladder and climb up the ladder while holding it"  # the pack's tasks.jsonl
IMAGE_KEY = "observation.images.head"
IMAGE_KEY2, CAMERA2 = (
    "observation.images.d455",
    "cam_d455",
)  # optional second camera, used only if the server expects it
OLD_IMAGE_KEY2 = "observation.images.g1_head"  # the pre-2026-12-13 order: D455 as head, G1 camera second
DATASET_NAME = "g1sonic0810"
STATE_DIM, ACTION_DIM, TOKEN_DIM, HAND_DIM, NECK_DIM = 45, 80, 64, 14, 2
IMAGE_HW = (270, 480)
PSI0_HZ, ENV_HZ = 30, 50
FSQ_MIN, FSQ_MAX, FSQ_STEP = -0.625, 0.625, 0.0625

BODY = [
    *(
        f"{s}_{j}_joint"
        for s in ("left", "right")
        for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
    ),
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    *(
        f"{s}_{j}_joint"
        for s in ("left", "right")
        for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
    ),
]  # fmt: skip  -- chain_to_psi0.BODY
HAND = [f"{s}_hand_{j}_joint" for s in ("left", "right") for j in ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")]  # fmt: skip
assert len(BODY) + len(HAND) + NECK_DIM == STATE_DIM and TOKEN_DIM + HAND_DIM + NECK_DIM == ACTION_DIM


def chunk_row(ticks: int) -> int:
    """30 Hz row in effect ``ticks`` 50 Hz ticks after the chunk arrived (zero-order hold)."""
    return (ticks * PSI0_HZ) // ENV_HZ


def ticks_per_rows(rows: int) -> int:
    return -(-rows * ENV_HZ // PSI0_HZ)


def fsq_quantize(token: np.ndarray) -> np.ndarray:
    q = np.round(np.clip(token, FSQ_MIN, FSQ_MAX) / FSQ_STEP) * FSQ_STEP
    return np.clip(q, FSQ_MIN, FSQ_MAX).astype(np.float32)


def _blob(x: np.ndarray) -> dict:
    x = np.ascontiguousarray(x)
    return {
        "__numpy__": base64.b64encode(x.tobytes()).decode(),
        "dtype": np.lib.format.dtype_to_descr(x.dtype),
        "shape": list(x.shape),
    }


def _unblob(b: dict) -> np.ndarray:
    x = np.frombuffer(base64.b64decode(b["__numpy__"]), np.lib.format.descr_to_dtype(b["dtype"]))
    return x.reshape(b["shape"]) if b["shape"] else x[0]


class ChainPsi0:
    def __init__(self, env, endpoint: str, instruction: str = INSTRUCTION, old_camera_order: bool = False):
        self._base = f"http://{endpoint}"
        self._env = env
        self._robot = env.scene["robot"]
        # main camera, optional second key and camera (see MODELS TRAINED BEFORE 2026-12-13 above)
        camera, self._key2, cam2 = (
            ("cam_d455", OLD_IMAGE_KEY2, "ego_camera") if old_camera_order else ("ego_camera", IMAGE_KEY2, CAMERA2)
        )
        assert camera in env.scene.keys(), f"no {camera} in the scene (--psi0_old_camera_order needs --d455_kit)"
        self._cam = env.scene[camera]
        self._instruction = instruction
        jn = list(self._robot.joint_names)
        missing = [j for j in BODY + HAND if j not in jn]
        assert not missing, f"the robot lacks {missing[:3]} (Psi-0 was trained on the Dex3 G1)"
        self._state_ids = torch.tensor([jn.index(j) for j in BODY + HAND], device=env.device)
        self.hand_ids = torch.tensor([jn.index(j) for j in HAND], device=env.device)
        with urllib.request.urlopen(f"{self._base}/info", timeout=120) as r:
            info = json.load(r)
        act = info["action"]
        assert int(act["action_dim"]) == ACTION_DIM, f"server serves a {act['action_dim']}-D action head"
        expected = list(info["expected_keys"]["image"])
        assert IMAGE_KEY in expected, f"server expects images {info['expected_keys']}"
        assert OLD_IMAGE_KEY2 not in expected or old_camera_order, (
            f"server expects {OLD_IMAGE_KEY2}: a model trained before 2026-12-13 (D455 as head); "
            "run it with --psi0_old_camera_order --d455_kit"
        )
        assert set(expected) <= {IMAGE_KEY, self._key2}, f"server expects images this client cannot give: {expected}"
        if self._key2 in expected:
            assert cam2 in env.scene.keys(), f"the checkpoint expects {self._key2}; run with --d455_kit"
        self._cam2 = env.scene[cam2] if self._key2 in expected else None
        self._rows = int(act["action_exec_horizon"])
        self._query_ticks = ticks_per_rows(self._rows)
        self._session = f"chain-{os.getpid()}"
        self._chunk: np.ndarray | None = None
        self._k = 0
        self.queries = 0
        self.latency_ms: list[float] = []
        print(
            f"[PSI0  ] server {endpoint}: {self._rows} rows per chunk ({self._query_ticks} ticks per query), camera {camera}{' + ' + cam2 if self._cam2 is not None else ''}{' (old camera order)' if old_camera_order else ''}, "
            f"instruction {instruction!r}",
            flush=True,
        )

    def _frame(self, cam=None, crop_169: bool = False) -> np.ndarray:
        rgb = (
            (cam if cam is not None else self._cam).data.output["rgb"][0, ..., :3].float().permute(2, 0, 1)[None]
        )  # 1 x 3 x H x W
        if crop_169:  # build_psi0_pack's centre 16:9 crop: crop=w:round(w*270/480):0:(h-ch)//2
            h, w = rgb.shape[-2:]
            ch = int(round(w * IMAGE_HW[0] / IMAGE_HW[1]))
            top = (h - ch) // 2
            rgb = rgb[..., top : top + ch, :]
        rgb = F.interpolate(rgb, size=IMAGE_HW, mode="area")
        return rgb[0].permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()

    def _state(self) -> np.ndarray:
        q = self._robot.data.joint_pos[0, self._state_ids].float().cpu().numpy()
        return np.concatenate([q, np.zeros(NECK_DIM, np.float32)]).astype(np.float32)

    def _query(self) -> None:
        history = {"session_id": self._session}
        if self.queries == 0:
            history["reset"] = True
        # RENDER FIRST: the first query comes before any env.step, right after the walk staging teleported the robot from
        # the S10 spawn (at the ladder) to S09's start, so the camera still held a ladder close-up from the spawn and the
        # policy played climb-start tokens for its first 25 ticks (2026-12-06 batch: 11/11 lost the bulb by step 35-456)
        self._env.sim.render()
        self._cam.update(0.0, force_recompute=True)
        img = self._frame(crop_169=True)
        img2 = None
        if self._cam2 is not None:
            self._cam2.update(0.0, force_recompute=True)
            img2 = self._frame(self._cam2, crop_169=True)  # a 16:9 camera (the D455's 640x360) keeps every row
        if os.environ.get("FX_PSI0_DUMP") and self.queries < 4:  # debug: the frames the first queries see
            import imageio.v2 as imageio

            os.makedirs(os.environ["FX_PSI0_DUMP"], exist_ok=True)
            imageio.imwrite(os.path.join(os.environ["FX_PSI0_DUMP"], f"query{self.queries}.png"), img)
            if img2 is not None:
                imageio.imwrite(os.path.join(os.environ["FX_PSI0_DUMP"], f"query{self.queries}_cam2.png"), img2)
        payload = {
            "image": {IMAGE_KEY: _blob(img), **({self._key2: _blob(img2)} if img2 is not None else {})}, "instruction": self._instruction, "history": history,
            "state": {"states": _blob(self._state())}, "condition": {}, "gt_action": [], "dataset_name": DATASET_NAME,
            "timestamp": str(time.time()),
        }  # fmt: skip
        t0 = time.perf_counter()
        req = urllib.request.Request(
            f"{self._base}/act", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            body = json.load(r)
        self.latency_ms.append((time.perf_counter() - t0) * 1000.0)
        if (
            not isinstance(body, dict) or "action" not in body
        ):  # the server's catch-all answers 200 with an error string
            raise RuntimeError(f"Psi-0 server error (see the server log): {body!r}")
        chunk = _unblob(body["action"]).astype(np.float32)
        assert chunk.shape == (self._rows, ACTION_DIM) and np.isfinite(chunk).all(), f"bad chunk {chunk.shape}"
        self._chunk, self._k = chunk, 0
        self.queries += 1

    def step(self) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (token (64,) on SONIC's grid, hand targets (14,) in HAND order), for this 50 Hz tick."""
        if self._chunk is None or self._k >= self._query_ticks:
            self._query()
        row = self._chunk[chunk_row(self._k)]
        self._k += 1
        dev = self._robot.data.joint_pos.device
        tok = torch.from_numpy(fsq_quantize(row[:TOKEN_DIM])).to(dev)
        hand = torch.from_numpy(row[TOKEN_DIM : TOKEN_DIM + HAND_DIM].copy()).to(dev)
        return tok, hand
