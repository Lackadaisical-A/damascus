# Damascus · PAUL Studio

Teach an SO-ARM101 to move a block into a tray using PAUL's IMU wearable. The local console pairs the Orbbec Gemini 2 view with an articulated 3D arm. Instant Policy uses the example to predict the next eight poses. Playback, scrubbing and comparison all happen on the digital twin.

**First run** · [Print the alignment sheet](output/pdf/PAUL-table-marker.pdf) · [Hardware setup](#set-up-the-table) · [Gesture guide](#teach-a-demonstration)

## Run on Windows

Use Windows with PowerShell, Git, [uv](https://docs.astral.sh/uv/), Node.js 22.12+ and npm. For prediction, use WSL 2 with Ubuntu 24.04, Git, curl and a CUDA-capable NVIDIA GPU exposed to Linux. Allow at least 12 GiB of free space for the initial setup. Verify that `wsl -d Ubuntu-24.04 nvidia-smi` sees the GPU.

```powershell
git clone https://github.com/Lackadaisical-A/damascus.git
cd damascus
.\setup.ps1
.\demo.ps1 -Simulate
```

Open [the simulation](http://127.0.0.1:8767/) if the browser does not open automatically. The simulation leaves the camera and serial ports closed. It generates a block transfer and runs the actual local checkpoint. Use **Start setup**, then **Calibrate & follow**. A simulated take ends after about ten seconds. Watch the short prediction, drag the timeline and switch between the predicted and current poses.

Setup uses a locked Windows Python 3.12 environment, installs the frontend, and provisions Instant Policy under `~/.local/share/damascus` in WSL. It verifies the checkpoint's SHA-256, runs a GPU prediction and runs the tests. The upstream binary needs Linux and Python 3.10.15. For another distribution, pass `-Distribution` to setup and set `PAUL_WSL` in the local `.env`. The `-SkipPolicy` flag allows an interface build and unit tests without WSL. Teaching waits for an available worker.

## Set up the table

1. Secure the arm to the worktable. Keep the physical power cutoff accessible. Clear the arm's reach, including the path to its alignment pose. Software Stop requests a powered hold. It does not remove motor power.
2. Print the [US Letter sheet](output/pdf/PAUL-table-marker.pdf) at **100% / Actual size**. Verify the 50 mm scale and the 80 mm outer black square. Use one copy. The upper outline illustrates the base and the crosshair marks the rotating shoulder axis.
3. Looking along the arm's straight-ahead direction, place the marker center **150 mm to the robot's right of the shoulder pivot**. The +X arrow points forward. Lay the marker flat at the level of the feet of the stock base. Leave the white border intact. A raised mounting plate or different marker location needs the measured `MARKER_X`, `MARKER_Y` and `MARKER_Z` values in metres relative to the URDF's `base_link`. The default center is (0.0388353, -0.150, -0.0024).
4. Fix the Orbbec Gemini 2 above or beside the table. Include all four marker corners, the gripper, a saturated orange block and a cyan tray. Keep similarly colored items out of view. Avoid occluding the block completely during the grasp.
5. Wear the S3 sensors on the upper arm (IMU 1) and forearm (IMU 2). The WROOM sensor and joystick go on the hand. The included [WROOM](firmware/wroom_io) and [S3](firmware/bno085_reader_s3) firmware sources match PAUL's serial protocols. Already configured boards need no flashing.
6. Use an existing LeRobot calibration from **this follower**. The default location is `~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_so101_follower.json`. Override `ARM_CALIBRATION` locally if needed. The controller checks motor IDs, modes, offsets and bounds. Recheck the wrist trim and direction settings in [wearable_config.json](robot_control/wearable_config.json) for a different assembly.

Run hardware mode in the repo with the three attached ports. The example shows the defaults.

```powershell
.\demo.ps1 -RobotPort COM6 -WroomPort COM7 -S3Port COM8
```

In the [hardware console](http://127.0.0.1:8765/), select **Mask**. Check the pivot crosshair and the +X arrow against the base. Check both objects on the overlay and in the twin. Use **Settings → Sample block color** or **Sample tray color** if needed. If the crosshair is offset, recheck print scale, marker position and mounting height before confirming. The marker aligns the camera to the base. Joint readings determine the live arm pose, and the wearable has its own calibration.

## Teach a demonstration

| Input | Effect |
| --- | --- |
| Double-press the wearable joystick | Start one spoken request with the laptop's default microphone. A second double-press cancels listening. |
| Microphone or Ask PAUL | Speak or type a Gemini request. Try “Help me train PAUL with a demonstration.” |
| Start setup | Perform the same device checks manually. The arm connects read-only. |
| Single click when prompted or Calibrate & follow | Authorize the guided calibration, countdown, alignment and following sequence. |
| Joystick Y during teaching | Control the gripper. Center is half open. |
| Single click while teaching or Finish teaching | Hold the arm and request a preview. |
| Hold the joystick for 0.7 s, press Esc or click Stop | Cancel pending input and request a hold. New motion requires another confirmation. |

For a new mounting, extend your arm straight forward, palm down. Hold still for the capture. Lower your straight arm toward the floor when prompted, then return to the first pose and center the joystick. Later sessions recenter using the first pose. Use **Redo wearable mounting** after shifting a strap.

Following starts after a three-second countdown and alignment. Keep your arm still until **Teaching** appears. Pick up the block and put it in the tray. Click once to finish. Voice input during movement requests a hold before listening. Use a physical hold or the Stop control for immediate interruption.

The first preview uses the starting observation. **Retry** queries the current scene in hardware mode. Reposition the objects as needed before retrying. Simulation resets its query to the starting scene. Orange prediction points mark poses outside the five-axis solver's tolerance. The twin keeps the last reachable pose there. The prediction has no motor-command path.

## Voice and privacy

The backend uses `GEMINI_API_KEY` or the existing PAUL key in `~/Documents/HackPrinceton26/.env`. To use a different path, set `PAUL_ENV_FILE`. Copy [the example](.env.example) to a local `.env` to override settings. Gemini receives only the requested audio or text and the intent prompt. Windows speech synthesis reads local instructions aloud. Use `-Quiet` or the speaker control to mute guidance.

The server binds to loopback. Camera frames, masks, joint telemetry and object geometry stay on this machine. Each take holds at most 1,200 synchronized observations in memory for up to two minutes of teaching. Starting another take clears the old example. Calibration and diagnostic files stay in ignored directories. There is no joint recorder, playback to hardware, or model fine-tuning. Instant Policy conditions on one demonstration at inference time.

## Checks and troubleshooting

- The **Devices & settings** panel reports camera, serial, Gemini and checkpoint status. Close other camera viewers and serial monitors before connecting. After reconnecting an arm, use Stop and retry setup.
- If the policy stays offline, check `.runtime/policy-worker.log` and rerun `.\setup.ps1`. A cold start can take several seconds.
- The console requires fresh sensor data, a registered camera, a live browser heartbeat and a centered joystick for alignment. Stale telemetry, a board restart or sustained tracking loss interrupts the take. Recheck the scene and repeat setup.
- Use `Ctrl+C` in the launch terminal to shut down. Use `-NoBrowser` to suppress automatic browser launch or `-Port` to choose another loopback port.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
npm.cmd test --prefix frontend
.\.venv\Scripts\python.exe -m tests.smoke_policy
.\.venv\Scripts\python.exe -m tests.smoke_camera
```

The last two commands exercise the WSL GPU worker and physical Orbbec separately. Close the hardware server before testing the camera. Unit tests use generated sensor readings and a fake servo bus. Real mounting, calibration, motion, grip and contact still require a supervised hardware check.

## Sources and notices

- [PAUL at 88bfc3d](https://github.com/Lackadaisical-A/HackPrinceton26/tree/88bfc3ded96b0e29c240620e39890bc381ef64aa) supplies the wearable protocols, firmware, kinematics, follower controller and URDF loader adapted here.
- [TheRobotStudio SO-ARM100 / SO101](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101) supplies the [URDF, meshes and license](so101_sim/model). The vendored [LeRobot](https://github.com/huggingface/lerobot) motor driver retains its [Apache 2.0 license](robot_control/vendor/LICENSE).
- [Instant Policy at 7228173](https://github.com/vv19/instant_policy/tree/72281736672a555e9c9834eb15c225e2f1baaf93) is downloaded separately under the upstream [PolyForm Noncommercial 1.0.0 license](https://github.com/vv19/instant_policy/blob/72281736672a555e9c9834eb15c225e2f1baaf93/LICENSE). Review the license before use.

Required Notice: Copyright 2025 Vitalis Vosylius (https://www.robot-learning.uk/instant-policy)
