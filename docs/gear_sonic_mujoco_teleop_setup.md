# GEAR-SONIC whole-body VR teleop in MuJoCo — setup log & runbook

Goal: true whole-body teleop (PICO 4 Ultra Enterprise + 2 ankle trackers drive the
robot's WHOLE body, legs included) using NVIDIA's released **GEAR-SONIC** motion-tracking
policy. This is NVIDIA's own MuJoCo loop, where the policy was first validated; the port into
**Isaac Sim** for the FIATLUX scenes is `scripts/teleop/fullbody/`.

Paper: *SONIC: Supersizing Motion Tracking for Natural Humanoid Whole-Body Control*
(arXiv 2511.07820). Model: `nvidia/GEAR-SONIC` on HuggingFace. Docs:
https://nvlabs.github.io/GR00T-WholeBodyControl/ (user_guide/teleoperation.html,
getting_started/vr_teleop_setup.md).

## Machine layout (as validated: Ubuntu 25.04, RTX 3090)

| Piece | Where | State |
|---|---|---|
| GR00T-WBC checkout | a clone of the team fork `haw-ai-i/GR00T-WholeBodyControl`, beside this repo | NVlabs upstream v1.1; the fork's branch **`fiatlux/gear-sonic-launchers`** is v1.1 plus the two relaunch helpers named below |
| MuJoCo sim env | `.venv_sim` in the checkout | `bash install_scripts/install_mujoco_sim.sh` (uv-managed) |
| PICO teleop env | via `bash install_scripts/install_pico.sh` | builds the XRoboToolkit **Pybind** wrapper — see gotcha #1 |
| XRoboToolkit PC Service | system package `roboticsservice` 1.0.0 | 24.04 deb installs fine on 25.04: `sudo apt install /tmp/XRoboToolkit_PC_Service_*.deb` |
| XRoboToolkit PICO app | on the headset | already present from the real-robot teleop era |
| GEAR-SONIC checkpoint | via `download_from_hf.py` | run with `.venv_sim/bin/python` (system pip is PEP-668 locked) |

## Deploy build (C++ policy runtime)

`gear_sonic_deploy` builds via `just build` (needs `sudo apt install clang just
ninja-build`; cmake preinstalled). Hard requirement: **TensorRT 10.13 exactly**
(their docs: any other version silently produces WRONG inference → dangerous
motion). No login needed — the tars download directly:

```bash
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz
tar -xzf TensorRT-10.13.3.9.*.tar.gz -C ~ && mv ~/TensorRT-10.13.3.9 ~/TensorRT
export TensorRT_ROOT=$HOME/TensorRT   # deploy.sh's default probe location
```

The GEAR-SONIC checkpoint itself is ONNX (`gear_sonic_deploy/policy/release/
model_{encoder,decoder}.onnx` + `planner/target_vel/V2/planner_sonic.onnx`) —
promising for the later Isaac port (same onnxruntime family as our SONIC port).

### Deploy build system deps (Ubuntu 25.04, one-time)

```bash
sudo apt install -y clang just ninja-build libmsgpack-cxx-dev libzmq3-dev \
    libeigen3-dev libgtest-dev libyaml-cpp-dev libboost-program-options-dev
```

Traps: `libmsgpack-dev` is the **C** library — the build needs `libmsgpack-cxx-dev`
(`msgpack.hpp`). No system CUDA toolkit needed: a shim at `/usr/local/cuda`
(symlinks `include/` + `lib64/libcudart.so` into the fiatlux `.venv`'s
`nvidia/cuda_runtime` cu12 wheel) satisfies their fallback search. onnxruntime:
GitHub release tarball `onnxruntime-linux-x64-gpu-1.22.0.tgz` extracted to
`~/onnxruntime`, exported as `onnxruntime_ROOT`.

## Setup gotchas (hit and solved 2026-08-22)

1. **LFS-stub `.so` breaks the pico build.** A checkout with `GIT_LFS_SKIP_SMUDGE=1`
   leaves `external_dependencies/.../libPXREARobotSDK.so` as a text pointer; the pybind
   link then dies with `collect2: ld returned 1 exit status` / ".so:1: syntax error".
   Fix: `git lfs pull`, confirm `file .../libPXREARobotSDK.so` says ELF, re-run
   `install_scripts/install_pico.sh`.
2. **Ubuntu 25.04 system python refuses `pip install --user`** (externally managed).
   Install `huggingface_hub` into `.venv_sim` and run `download_from_hf.py` with it.
3. **Long URLs wrap and shatter in the terminal.** Download the deb with a single
   short wildcard command or let the agent fetch it.

## Operator hardware checklist (PICO side)

- XRoboToolkit app installed (browser-download the APK if ever missing:
  XR-Robotics/XRoboToolkit-Unity-Client releases, v1.1.1).
- Both ankle trackers paired in the Motion Tracker app, **body-tracking mode**,
  calibration completed. Tight pants/leggings help tracker visibility.
- Headset and this PC ideally on the SAME network. Their guide wants <10 ms latency
  (30 ms = degraded). A remote Tailscale/DERP link will likely be too laggy.

## Run (their MuJoCo validation loop — three terminals)

```bash
cd <the GR00T-WholeBodyControl checkout>            # upstream v1.1
# T1 — MuJoCo sim
.venv_sim/bin/python gear_sonic/scripts/run_sim_loop.py
# T2 — GEAR-SONIC policy runtime
bash deploy.sh --input-type zmq_manager sim
# T3 — PICO streamer (pose tracking + retargeting)
python gear_sonic/scripts/pico_manager_thread_server.py --manager
```

In the headset (XRoboToolkit app connected to this PC's service):
1. Stand upright, feet together, arms at sides.
2. **A+B+X+Y** — initialize policy + calibrate.
3. **A+X** — enter Pose (teleop) mode. Recalibrate whenever tracking degrades.
4. E-stop: **A+B+X+Y** again (or `O` on the PC keyboard).

## VALIDATED 2026-08-23 ✅

Full whole-body teleop confirmed in MuJoCo: robot stands, balances, steps, turns,
raises a leg on single-foot support, tracks arms — mirroring the operator
(remote Tailscale link, ~90 fps pose stream). Operational gotchas that cost us
attempts:

* The app's **Data/Control "Send"** toggle resets on reconnect — no pose data
  flows until it is pressed (streamer shows `device found` but zero `PicoReader`
  lines; with Send on, `PicoReader ... fps: ~90` appears).
* **A+B+X+Y is calibrate AND e-stop** — a second press shuts down the manager,
  policy, and session ("[Manager] Shutdown complete" + policy "exiting
  normally"). One press per session; recalibration = relaunch the stack.
* **In the MuJoCo window, press `9`.** Without it the robot behaves/renders as
  though flying instead of standing on the ground -- this, NOT network latency,
  was the cause of the "hanging robot" and much of the apparent shakiness
  (operator finding, 2026-08-23). With it, teleop works as expected.
* Clean relaunch helper: `fiatlux_teleop/gear_relaunch.sh` on the fork branch above (kill +
  restart all three, waits for `Init Done`, prints `RESULT sim=1 policy_init=1 streamer=1`).

## PREFERRED PATH: `--input-source isaac-teleop` (CloudXR, no XRoboToolkit)

Working end-to-end 2026-08-23 ("working perfectly in MuJoCo"). Fewer moving parts
than the XRoboToolkit path: no PC service, no separate runtime -- the streamer hosts
CloudXR in-process. Launcher: `fiatlux_teleop/gear_isaacteleop_launch.sh` (on the fork branch
above) = MuJoCo + policy + `pico_manager_thread_server.py --manager
--input-source isaac-teleop`.

Client flow (this is the part that is easy to get wrong):
1. Pico browser -> `https://<host-ip>:48322` -> shows **"Certificate Accepted"**.
   That page IS the expected result: their runtime serves only cert acceptance.
2. Open NVIDIA's **hosted** client: <https://nvidia.github.io/IsaacTeleop/client/>,
   enter the host IP, **Connect**. (Do NOT serve/point at the older CloudXR
   `~/.cloudxr/static-client` page -- wrong app for this path.)
3. Neutral stance -> `A+B+X+Y` (policy start + calibration, enters PLANNER mode)
   -> `A+X` for POSE mode.

Two traps that cost an evening:
* **Keep `~/cloudxr.env` at `NV_DEVICE_PROFILE=Quest3`** (their installer's default,
  even on a Pico 4 Ultra). Setting `auto-webrtc` makes the in-process runtime start
  and immediately exit ("Server exiting: '0'"), so nothing ever listens on 48322.
* The streamer needs the full CloudXR env exported (`CXR_HOST_VOLUME_PATH`,
  `CXR_INSTALL_DIR`, `NV_CXR_RUNTIME_DIR`, `NV_CXR_OUTPUT_DIR`, `XR_RUNTIME_JSON`,
  `NV_CXR_ENDPOINT_IP`, `NV_CXR_MEDIA_PORT`); without it the runtime also exits at
  once and the reader logs "No DeviceIO data for 5.0s, flagging disconnect".
* Normal startup logs, in order: `FullBodyTrackerPico initialized (24 joints)` ->
  `Isaac Teleop session initialized.` -> repeated `waiting for Isaac Teleop body
  data (connect the headset to CloudXR)...` until the client connects. Ports
  48322 + 49100 must be LISTENING.

**Bonus finding:** Isaac Sim can attach to the same in-process runtime as a second
OpenXR app (`Client 2 ... application_name: 'Isaac-Sim'`), and our own body probe
read live ankle data from it -- so an Isaac scene can supply the XR session/render
while GEAR-SONIC consumes body tracking. That is the architecture for the Isaac port.

## The Isaac Sim port

Done: `scripts/teleop/fullbody/` runs the same released ONNX pair inside the FIATLUX task scenes,
fed by the Pico skeleton over CloudXR. Start from that folder's `README.md`; `NOTES.md` beside it
is the record of what the port measured.
