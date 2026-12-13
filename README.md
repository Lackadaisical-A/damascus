# Damascus · PAUL Studio

Teach an SO-ARM101 to move a block into a tray using PAUL's IMU wearable or by guiding the arm and gripper by hand. The local console pairs the Orbbec Gemini 2 view with an articulated 3D arm. Instant Policy predicts up to eight poses at a time. The digital twin updates the scene and asks the model for the next movement until release or a stopping condition.

**First run** · [Phone marker](#use-a-phone-marker) · [Print the alignment sheet](output/pdf/PAUL-table-marker.pdf) · [Hardware setup](#set-up-the-table) · [Gesture guide](#teach-a-demonstration)

## Run on Windows

Use Windows with PowerShell, Git, [uv](https://docs.astral.sh/uv/), Node.js 22.12+ and npm. For prediction, use WSL 2 with Ubuntu 24.04, Git, curl and a CUDA-capable NVIDIA GPU exposed to Linux. Allow at least 12 GiB of free space for the initial setup. Verify that `wsl -d Ubuntu-24.04 nvidia-smi` sees the GPU.

```powershell
git clone https://github.com/Lackadaisical-A/damascus.git
cd damascus
.\setup.ps1
.\demo.ps1 -Simulate
```

Open [PAUL Studio](http://127.0.0.1:8767/) if the browser does not open automatically. Select **Sim** or **Real** in the header, or press **M** with focus outside text fields and dialogs. Switching clears the current example. Stop an active take first. Both default URLs (ports 8765 and 8767) share the same session and mode across all tabs. The launch flag sets the starting mode only when a new server starts.

**Sim** leaves the camera and serial ports closed. It generates a block transfer and runs the actual local checkpoint. Use **Start setup**, then **Calibrate & follow**. Drag the virtual camera to orbit, scroll to zoom toward the block and double-click to reset the view. The scripted pickup uses the SO-101 finger geometry and a 36 mm cube. The point cloud and visible cube use the same pose. A take ends after about ten seconds. Watch the predicted transfer, drag the timeline and compare the model with the scripted example.

Setup uses a locked Windows Python 3.12 environment, installs the frontend, and provisions Instant Policy under `~/.local/share/damascus` in WSL. It verifies the checkpoint's SHA-256, runs a GPU prediction and runs the tests. The upstream binary needs Linux and Python 3.10.15. For another distribution, pass `-Distribution` to setup and set `PAUL_WSL` in the local `.env`. The `-SkipPolicy` flag allows an interface build and unit tests without WSL. Teaching waits for an available worker.

## Set up the table

1. Secure the arm and work surface so neither shifts. If using a raised LeSlider, keep the carriage parked and the work surface parallel to the underside of the arm base. The support in the twin is illustrative. Keep the physical power cutoff accessible. Clear the arm's reach, including the path to its alignment pose. Use **Hold** or **Esc** to pause without releasing powered motors. **Stop · Torque off** asks the connected SO-101 to release all six motors. The arm or an object in its grip can fall. Rest the arm securely first and wait for the console to verify the release.
2. Choose a [phone marker](#use-a-phone-marker) or print the [US Letter sheet](output/pdf/PAUL-table-marker.pdf) at **100% / Actual size**. For paper, verify the 50 mm scale and the 80 mm outer black square. Use one copy. The upper outline illustrates the base and the crosshair marks the rotating shoulder axis.
3. Keep one marker flat on the **same surface as the block and tray**. Point +X in the straight-ahead direction of the arm. Leave the white border intact. The sheet shows a center 150 mm right of the pivot with zero forward offset. If this position is obstructed or off the work surface, use another visible spot and measure its offsets.
4. Fix the Orbbec Gemini 2 above or beside the table. Include all four marker corners, the gripper, the object and the tray. The default automatic detector looks for an orange block and a cyan tray. You can select different objects, including two dark ones, in the camera view. Leave a clear gap between them at the start.
5. Skip this step for **By hand**. For **PAUL**, wear the S3 sensors on the upper arm (IMU 1) and forearm (IMU 2). The WROOM sensor and joystick go on the hand. The included [WROOM](firmware/wroom_io) and [S3](firmware/bno085_reader_s3) firmware sources match PAUL's serial protocols. Already configured boards need no flashing.
6. Use an existing LeRobot calibration from **this follower**. The default location is `~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_so101_follower.json`. Override `ARM_CALIBRATION` locally if needed. The controller checks motor IDs, modes, offsets and bounds. Recheck the wrist trim and direction settings in [wearable_config.json](robot_control/wearable_config.json) for a different assembly.

Choose **Real** on the page to open the camera and wearable connections. The arm connects read-only when you start setup. To start directly in Real with specific ports, launch a new server with the following command. The example uses the defaults.

```powershell
.\demo.ps1 -RobotPort COM6 -WroomPort COM7 -S3Port COM8
```

### Calibrate the workspace

1. In [PAUL Studio](http://127.0.0.1:8765/), select **Real**. Check the live **RGB** and **Depth** views. Use **Paper** or **Phone** below the camera to switch calibration. Select the active button again or open **Calibrate workspace** to edit the measurements.
2. Enter **Base drop** in millimeters, measured down from the underside of the stock SO-101 base to the work surface. Include the carriage in that distance. For 7¼ inches, enter **184.15**. This puts the surface at −0.18655 m in `base_link`, including the model’s 2.4 mm offset. Leave the LeRobot motor calibration unchanged.
3. Save to detect the table. The camera needs three consistent fits to the marker and depth plane. **Align base** estimates the marker position and angle from the live RGB image. For manual entry, measure the horizontal displacement from the pivot at rail home to the marker center. Enter **Forward** and **Right** in millimeters, using negative values for back or left. Use a marker angle of zero when its arrow points straight ahead. Workspace calibration clears the current take and never starts following.
4. Check the pivot and +X in **Mask**. A good table fit alone cannot verify their position, direction or parallel mounting. Repeat this check if the camera, base, marker, rail or surface moves.
5. Select or outline both items. The reach estimate checks a vertical pose with the arm model. It cannot verify physical clearance.

### Align the base in RGB

Leave the camera, marker and carriage fixed. In **Real → Align base**, click the center of the lowest joint where the arm turns left and right. This is the **pivot**. The model places that joint 64.8 mm above the base mounting surface. **+X** is straight ahead from the fixed base, independent of the current arm pose.

- **LeSlider edge** works when the rail runs perpendicular to +X and parallel to the table. Click two widely spaced points at the same height on one straight edge of the rail. Avoid the end brackets. Use **Flip +X** if the arrow points backward.
- **Table point** works when the rail is angled or obscured. Click the bare work surface straight ahead of the pivot, at least 10 cm away horizontally. The app accounts for the drop between the pivot and the table. No physical dot is required.
- **Measured** takes inches or millimeters. Measure horizontally from the parked pivot to the center of the black square. **Forward** runs perpendicular to the rail toward the work surface, and **Right** runs along the rail toward the robot's right. For example, 6¾ inches forward and 11½ inches right at home give 171.45 mm and 292.1 mm. Keep the saved heading or click two points on the same straight rail edge to update it.

Review the arrow and measurements before **Save base**. The position and angle are estimates. If the joint is hidden, use the manual measurements. Check your measurements if the crosshair or arrow is off. Keep the rail parked throughout the demonstration.

### Check the fixed finger

With the SO-101 connected, stationary and idle or stopped, open **Real → Align base → Check pad** before drawing any points. Keep **Show arm** enabled. The check freezes the RGB crop and the current projection. Camera and joint updates arrive separately, so a moving arm can give a misleading gap.

- The yellow cross projects the SO-101 model’s contact point. The mint ring suggests its location on the red finger. Leave it alone if it looks right. For a manual comparison, click the center of the inner contact face on the finger that stays still as the gripper opens, about 6 mm back from the rounded end. Skip this if the face is hidden.
- **Back to alignment** discards the check and returns to live RGB. **Done** closes it. Neither changes calibration, saves a photo, adjusts motor settings or adds pivot points. The gap is in original image pixels. One view cannot isolate a camera, base or joint error.

The browser runs a small landmark detector on red masks near the projected gripper. It can miss or confuse the jaws with poor lighting, occlusion, a large projection error or other red objects. The detector is independent of Instant Policy and the part tracker. Its training data comes from the local SO-101 mesh. To retrain in the CUDA policy environment, run `python tools/train_pad.py`. This writes a candidate to `.runtime/pad.f32`. Check its synthetic results and validate new weights on stationary poses before replacing `frontend/src/robot/pad.f32` and rebuilding the frontend. The numerical regression test references the shipped weights.

### Run a supervised multi-pose calibration

Use **Real → Multi-pose** with the arm stationary, the empty gripper raised and the table marker visible. Keep the rail and camera fixed, with alignment unlocked. The console needs the existing [SO-101 motor calibration](https://huggingface.co/docs/lerobot/en/so101). The scan does not change the motor offsets. You can use it before selecting the part or tray.

1. **Connect arm** reads the servos. **Check path** checks the current position, saved ranges, joint limits, measured table drop and camera view. The plum dots show the planned route. A stationary preview compares the current gripper with the model. This check leaves the motors alone and does not count toward the fit. Modeled clearance cannot detect obstacles, people or cable snags.
2. Secure the base and carriage. Clear the entire sweep, including the space beside the table. Check the wrist cable and empty the jaws. Stay outside the arm’s reach with the power switch accessible. Confirm readiness on the local console and choose **Close jaws & start**. If the arm moved or the check expired, use **Recheck path**.
3. Keep the tab visible through the five-second countdown and the scan. The controller holds the measured start position while slowly closing the empty jaws. It holds at the measured endpoint and checks for excess load and reopening. An early obstruction pauses the scan. The arm visits 13 positions for initial calibration or 18 when the connected arm already has a fitted joint model. The extended pair rolls from 55° to −35°. The return brings roll back to 55°. **Hold** or **Esc** requests a hold with torque retained. **Stop · Torque off** releases all six motors and the arm can drop. Automatic faults and loss of the control tab request a hold. A software stop depends on a working connection.
4. The gold cross shows the fingertip predicted from the actual joint readings. The mint ring shows where the camera found it. PAUL fits both red jaws together using the SO-101 meshes and aligned depth, including the distance between the exposed plastic and the contact point. Each stop requires three synchronized frames that agree in pixels and 3D. **Measurements by pose** lists the distance and signed camera-minus-model X, Y and Z offsets in millimeters, or the reason a stop was skipped.
5. Initial calibration needs at least seven well-spaced matches. PAUL first fits the marker’s forward and right offsets and heading against both pixel and 3D errors. If that fails, it can estimate software offsets for shoulder lift, elbow, wrist bend and wrist roll. This needs at least ten consistent poses, including both views of the extended wrist. Table height and pan zero stay fixed. PAUL checks each pose with that pose excluded from fitting. Review the held-out gaps and any proposed offsets before choosing **Apply alignment**. A weak result leaves calibration unchanged.

With a matching arm model, **Check table** previews a depth fit while the arm stays still. PAUL samples 20 mm patches across the exposed work surface, checks for support near the marker and the bottle area, and rejects a missing or inconsistent plane. The displayed RMS measures how closely the depth patches match that surface. It does not measure finger accuracy.

The 18-stop scan adds five stops above the bottle area of the parked rail setup. It first tries to refine the four software offsets and base alignment. If the fit hits a correction limit, PAUL discards that fit and tries a smaller model. It keeps the four existing offsets, fits the base alignment and estimates two corrections to pan and lift that vary with the arm’s bearing. They taper from their pickup values at +15° to zero at −40° and stay bounded outside that interval. Each stays below 4°. The same mapping is inverted when checking future physical paths. The servo calibration stays unchanged.

The second model must improve the median held-out 3D error by at least 30% and meet the pixel and pose checks. The panel shows which stops were excluded. A confirmed tip can still be an outlier when compared with the other observations. Ten usable stops must include both wrist rolls and at least three pickup stops. A separate eleventh match at **Pickup low** must agree within 5 mm. This raised stop tests the result independently. **Apply alignment** saves the new plane method and model together. PAUL then measures the wide plane when the camera registers the table. The open jaws get a separate check at actual grasp height during each physical run.

**Recheck saved scan** checks the latest complete measurements without moving the arm. If the pickup scan's camera view differs, the console checks the previous report against the same camera, workspace, encoder and route requirements. It labels a previous report before review and never switches reports because of a failed fit. Both versions of the 18-stop route can be reviewed. A 13-stop report cannot validate a new 18-stop calibration. Future scans use the raised pickup stops and must still clear the modeled table by at least 65 mm.

You can recheck after correcting the measured table drop with the same marker, camera and rail placement. Measure vertically from the underside of the stock base to the work surface. A separate desk or slider height is already included in that distance. A changed setup needs a new scan.

With a fitted joint model, use **Check path** to verify the closed fingertips at a raised rest. A negative Z gap means the camera sees the fingertip below the model. The stationary gap describes one pose. The held-out gaps estimate how well the model predicts other poses. Verify the overlay before locking the camera.

The camera, digital twin and new demonstrations use physical encoder degrees and any fitted joint offsets. PAUL keeps the offsets with the local workspace and checks them against the connected arm’s calibration. Applying a fit sends no motion request and leaves LeRobot calibration and previously saved demonstrations unchanged. Record a fresh demonstration after changing alignment.

The original 13 stops span about 150 × 180 × 96 mm above the white table with the current rail placement. Clear the tabletop except for the marker. The two extended stops deliberately keep the same wrist location during the roll. Check that the plum path is still over the table if you move the equipment.

The first confirmed stop shifts the **camera search** for all remaining stops. PAUL refines the shift using the median of agreeing observations and reuses it on later scans with the same workspace and camera view. The plum dots move with the estimate. **After adjustment** measures the remaining error against the prediction made before the current observation. The correction leaves physical goals and original measurements unchanged. A saved match never counts toward the seven new matches needed for alignment.

If the scan pauses, inspect the named joint and check for obstructions or a taut wrist cable. **Recheck path** plans a fresh route from the measured position. Only the scan accepts a steady shoulder error up to 5.5° after the commanded move completes. It still checks encoder progress, load and tracking error. Teaching uses PAUL’s existing speed settings.

The last completed scan’s numeric results are in `.runtime/pad-scan.local.json`. A new pickup scan keeps one previous report in `.runtime/pad-scan-previous.local.json`. A controller fault after a completed pose saves a separate `.runtime/pad-scan-partial.local.json`. Images stay in memory. The scan works independently of Gemini, the IMU, object tracking and Instant Policy.

### Lock a fixed camera

Mark the carriage home position and two corners of the paper on the table so you can restore both the position and angle of the square. A known square and depth tell the camera where the paper is. They cannot tell whether it slid relative to the arm.

1. With the camera, table and parked rail secured, check the pivot and +X. With live joint readings, also check the yellow arm in **Align base** and the fixed finger cross in **Mask**. A lock preserves errors too.
2. Select **Lock alignment** below the live view. Once locked you can remove the paper. Moving or covering the marker leaves the saved camera transform alone. The lock lasts for this camera session.
3. PAUL checks visible features near the support for changes. A covered or shifted reference can invalidate the lock. These checks cannot detect every shift of the base, carriage, camera or work surface. After a change, stop and restore the marker to its measured position and orientation before **Unlock**. Update any changed measurements and verify the overlay again. Repeat this check after a restart.

### Select the block and tray

In **Calibrate workspace**, use **Select** for a single click or **Outline** for a shape. The lasso buttons under the feed also open the outline tool. Click corners or drag along the visible edge of each object and press **Use outline**. Keep the shapes separate at first. For a single click, choose the middle of the block and a solid part of the tray rim.

For a white cylindrical bottle with a colored cap, stand it upright on the lower table with the jaws clear. Choose **Select bottle** below the camera and click the center of the cap once. Select the tray separately. In **Mask**, check that orange covers the cap and curved white wall, then wait for **Cap + wall** and check the diameter before teaching. The diameter and height describe the initial depth fit. A partial match shows which surface is still visible. The tracker checks both the measured wrist motion and the last confirmed bottle location. A predicted position alone cannot count as a detection. With the jaws clear, a small tabletop shift can be recovered from two consistent cap and wall readings. Use **Reselect bottle** for a larger move.

For a tall **open bottle**, choose **Select rim** and click halfway down its white side in RGB. Keep the mouth visible and the gripper clear during selection. In **Mask**, the body is orange and measured lip pixels are mint. Two mint circles suggest where to put one finger inside and one outside the rim nearest the arm. The cross, fixed-pad distance and vertical reach check use a fitted rim. The finger spacing hint uses joint readings and cannot confirm a grip. If the rim disappears, the guide clears and the tracker can still follow the white wall. Only observed surfaces enter a visible frame's 3D preview. Use a new hand demonstration. The automatic physical transfer planner supports side grasps on a smaller bottle.

For a solid-colored short cylinder or puck, use **Outline block** and trace the visible rim and sides. The label **Block** covers general objects in the hand teaching and 3D preview workflow. The supervised physical transfer still requires a compatible upright bottle.

For a tall soda can, choose **Select can** and click the middle of its side in RGB. Stand it upright on the calibrated lower table with the gripper clear. Check the orange side in **Mask** and compare the displayed diameter and height with the can. Switching between objects keeps the tray selection. Cans support hand teaching and 3D preview.

The tracker learns the label colors from the first clear depth fit. During a carry, it uses the measured side wall to check whether the can or open bottle tilted relative to the wrist. A shiny lid can have missing depth. During setup show the wall from base to rim. During teaching a matching strip of the curved side can still provide real depth samples while the fingers obscure the rest. The partial view cannot redefine the can's size or pose. Use **Reselect can** after moving it out of view.

When replacing the tray, open **Outline tray** and check the live clock and RGB image. **Refresh feed** reconnects the camera view without changing your saved selections. **Clear** removes the points in the drawing. **Use outline** replaces the previous tray selection and keeps the block selection. Check the new mask and depth before teaching.

After either manual selection PAUL needs both objects selected. The mask shows the part in orange and the tray in blue regardless of their actual colors. For a navy part and a red pencil case, outline the navy part while the gripper is clear, then outline the case. In **Mask**, check that orange follows the part as it lifts and that blue stays on the case. The automatic orange and cyan detector can highlight unrelated objects.

Each manual block selection fits a small color model to the selected pixels and nearby background. The tracker keeps this model fixed until you select another part. It searches near the last observation and the projected grip position, checking current depth and apparent size as the part turns and rises. The camera must still measure enough of the surface. Deep shadows, depth holes, nearby objects with a similar appearance and long occlusions can break tracking. Select again in the current lighting if necessary. This runs locally before Instant Policy processes the demonstration and leaves the policy weights unchanged.

For a small part, trace a solid face with measurable depth. PAUL scales the minimum pixel count to the selection and separates touching surfaces across sharp depth changes. A sudden large jump needs a second measured match. If the part goes missing between takes, return it to the original spot in the same orientation. PAUL checks the original surface twice before reacquiring it. This does not repair a gap in an interrupted take.

Keep the tray still, move the block slowly and leave part of it visible to the camera while gripping. Keeping the tray fixed lets PAUL distinguish a dark block above a dark tray by depth. If depth is missing, try a broad strip of light matte tape on the visible face and select it again. Re-select both objects after moving the camera, restarting the server or changing modes. Selections are held in memory.

**Partial match** means some of the part’s color and depth measurements agree, but the match is too weak for setup. If this persists, clear the gripper from the view, check **Depth** for gaps and redraw the outline close to the edge. When the shape splits or merges with nearby pixels, PAUL can verify it against the last clear surface. A strong match across that surface still counts for setup.

**Block covered** means a nearer surface or the fingers hide the block. As the jaws close, PAUL checks any remaining visible patch against the last measured color and depth. During teaching, PAUL can buffer up to two seconds of estimated block positions while the tray and measured arm pose remain available. **By hand** also allows a brief partial obstruction near the grasp, or a covered tray while the part stays visible and depth confirms something in front of the tray. If the tray moves, use **Outline tray** again.

PAUL checks the next measured view before including pending frames. The console shows how many estimates it used. If the object stays hidden, reappears too far away or the take stops before verification, PAUL discards the pending frames. Unexplained tracking loss still interrupts a take after half a second. Setup and live predictions require current measurements.

**Paper** and **Phone** each remember the last saved square size, elevation, marker offsets and angle. Base drop and rail travel are shared. Switching while idle rechecks the table immediately. When a take is loaded the switch opens the calibration form for review. Check **Align base** whenever you place a marker in a different spot.

If the camera sees the square but reports a size mismatch, leave only the intended marker in view. Measure the outer black edge without the white margin and enter that width in **Black square**. Both edges should match. Paper defaults to 80 mm with zero elevation and accepts uniformly scaled prints. The phone preset estimates an iPhone 12 Pro in portrait. The displayed depth estimate is a troubleshooting hint. It never changes the measurements automatically.

The app saves measurements locally in `.runtime/workspace.local.json`. This overrides the initial `.env` defaults `BASE_HEIGHT_MM`, `MARKER_X` and `MARKER_Y` (the latter two in meters in `base_link`). A legacy `MARKER_Z` is read if the drop is unset. Simulation uses the same height for the virtual block transfer when reachable. **Flat fixture** indicates a fallback to the flat example.

### Use a phone marker

1. Open **Real → Calibrate workspace → Phone** and scan the [QR code](output/phone/PAUL-scan.png). The phone loads [Itty Bitty](https://github.com/arfct/itty-bitty/wiki/) to display the static marker encoded in the link. Only the generic target is in the QR. The PAUL server remains on loopback. For offline use, transfer the [standalone page](output/phone/PAUL-phone.html) or [marker image](output/phone/PAUL-marker.png) directly to the phone.
2. Use portrait orientation at normal zoom. Keep the screen awake, level and stationary outside the arm’s path. For a zero marker angle, the arrow points forward from the base. You can also lock portrait orientation and turn the whole phone on the table. After any move or turn, check the displayed square size and repeat **Align base**. Leave bare tabletop visible around the phone. Remove the paper target while using the phone.
3. Enter **Black square** in millimeters across the outer black edges, excluding the white border. Enter **Screen height** from the work surface to the glass, including any case or support. **Base drop** still ends at the work surface. A phone camera bump can tilt the glass. Recheck the height if the phone rocks or sits at an angle.
4. **Use iPhone 12 Pro estimate** fills 48.45 mm and 7.4 mm. The QR page uses 75% of the available width in portrait. The [display specs](https://support.apple.com/en-us/111875) give 1170 pixels at 460 ppi and 7.4 mm nominal body thickness. Verify the actual square and elevation for your device, especially after changing zoom or viewer.
5. Recheck **Forward** and **Right** to the center of the displayed square. Save and confirm the **Mask** pivot and +X direction. The camera uses depth on the desk around the phone, so keep this area clear. If detection drops, reduce glare or move the camera closer to overhead and recalibrate. For a permanent setup, choose **Paper** to restore the saved print measurements.

### LeSlider and a fixed table marker

Keep marker 0 fixed on the work surface. At a repeatable parking spot, line up two index marks on the fixed rail and the nonrotating carriage. The optional tabs on the printed sheet are visual guides for you. Keep them clear of moving parts. Measure **Forward** and **Right** at this home position. Leave **From home** at 0 mm.

For a rail running left to right, stop the session before repositioning. In **Real → Calibrate workspace → LeSlider position**, enter the signed displacement from home. A shift 40 mm to the robot's right is +40. If the marker started 150 mm right of the pivot, the new separation is 110 mm. A move to 40 mm left of home is −40. Save, then verify the pivot in **Mask**. The saved offset persists until changed. At home, select **Use 0 mm** and save again.

PAUL Studio neither drives nor senses rail movement. Keep the carriage stationary throughout each demonstration. For a diagonal or front-to-back rail, keep the offset at zero and remeasure both horizontal distances at the selected position. The camera cannot detect a moved base from the fixed marker alone.

## Teach a demonstration

In **Real**, select **PAUL** or **By hand** next to **Session** before starting setup. Both modes need a calibrated workspace, clear views of both objects, a calibrated SO-101 and Instant Policy. You can use **Start setup** or ask Gemini to prepare the selected method.

### By hand

1. Select **By hand → Start setup**. Setup reads the arm without starting alignment. No wearable is required.
2. [Rest and support the arm](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/so_follower/so_follower.py#L104-L109) and gripper before confirming. **The arm can fall when torque is released.** Check **The arm is resting and supported** and select **Release motors & teach**. This is the only action that starts recording by hand.
3. Wait for **Recording by hand**. PAUL checks that all six motors report torque off. Support the arm as you guide it. You can move the jaws manually until you use an arrow key.
4. **Keep fingers clear of the jaws.** Tap **↑** to open or **↓** to close. The first stroke powers only the gripper. The five arm motors stay relaxed. Each tap requests one stroke. The opposite arrow reverses direction. Only the tab that started this recording accepts the keys. Leaving the tab cancels movement.
5. Watch the measured opening and load. At 500 raw counts, half the wearable setting, the controller cancels further travel and blocks another stroke in that direction until reversal. If the load persists for 120 ms, the gripper releases torque and can drop the object. This software cutoff uses sampled servo effort. Actual peaks can exceed 500 and the reading does not measure grip force.
6. Release the object, rest the arm securely and select **Finish teaching** for the digital preview. **Finish**, **Hold** and **Esc** stop motion and leave a powered gripper energized. **Stop · Torque off** releases all six motors. Keep supporting the arm. The demo records measured joint positions and jaw travel alongside the camera observations. The [Instant Policy interface](https://github.com/vv19/instant_policy/blob/72281736672a555e9c9834eb15c225e2f1baaf93/README.md) uses binary gripper states and specifies no load target.

### PAUL wearable

| Input | Effect |
| --- | --- |
| Double-press the wearable joystick | Start one spoken request with the laptop's default microphone. A second double-press cancels listening. |
| Microphone or Ask PAUL | Speak or type a Gemini request. Try “Help me train PAUL with a demonstration.” |
| Start setup | Perform the same device checks manually. The arm connects read-only. |
| Single click when prompted or Calibrate & follow | Authorize the guided calibration, countdown, alignment and following sequence. |
| Joystick Y during teaching | The jaws hold their starting position through alignment. Once Teaching appears, center the stick and move it toward open or closed to take control. Center then means half open. |
| Single click while teaching or Finish teaching | Hold the arm and request a preview. |
| Hold the joystick for 0.7 s, press Esc or click Hold | Cancel pending input and request a hold. New motion requires another confirmation. |
| Stop · Torque off | End motion, request release of all six motors and check fresh torque readings. The arm can drop. |

**Real → PAUL → Learn ranges** works with the wearable alone and never starts the robot. Reach straight forward at a comfortable height, palm down, to recenter. For a new mounting, start at shoulder height and lower your straight arm toward the floor when prompted. Keep your torso facing forward and center the joystick. In each of [PAUL’s four range poses](https://github.com/Lackadaisical-A/HackPrinceton26/blob/main/wearable_test/README.md), click once or choose **Capture pose** and hold still until the next prompt.

1. Bend your elbow to a comfortable maximum.
2. Hold your upper arm at a comfortable height. Your elbow can stay bent. Click once to measure the upper arm alone, or choose **Use 0°** to keep your recentered shoulder position and continue straight to the left reach. For lifts up to 6°, PAUL tracks upward movement one-to-one. For larger lifts, the robot’s shoulder moves at most 6° per degree of lift.
3. Reach comfortably to your left.
4. Reach comfortably to your right.

PAUL saves the four ranges together in `.runtime/wearable.local.json`. A failed pose can be retried on its own. Subsequent setups only recenter the forward reference. Use **Redo ranges** on the session card or in Settings to repeat the four poses. Canceling that redo retains the saved ranges. Use **Redo wearable mounting** if a strap moved. Starting with **Start setup** also guides any missing poses. In that flow, returning to the forward pose starts the countdown for powered following.

Following starts after a three-second countdown and alignment. Keep your arm still until **Teaching** appears. Pick up the block and put it in the tray. Click once to finish. Voice input during movement requests a hold before listening. Use **Hold** or **Esc** to pause.

**Direct** uses the [original PAUL speed and lead settings](https://github.com/Lackadaisical-A/HackPrinceton26/blob/main/robot_control/wearable_config.json) with the 5 ms command filter removed. The controller targets 100 Hz and requests up to 90°/s during initial alignment and 240°/s while following. The separate multi-pose scan stays capped at 12°/s. Keep clear before starting alignment. The jaws hold through alignment. Center the stick, then move Y past the current opening. The gripper responds on the first control cycle, up to two calibrated ranges per second with at most 20% of travel ahead of the measured position. Reversals start from the measured opening.

In **Real → PAUL**, joystick Y controls the gripper directly. Keep the stick at the opening you want while carrying the object. Returning the stick to center commands half open and may release the object. The console displays the measured opening. The controller does not infer contact, latch a grasp or adjust squeezing force.

[Instant Policy](https://github.com/vv19/instant_policy/blob/72281736672a555e9c9834eb15c225e2f1baaf93/README.md) takes one open/closed value per observation. Both physical teaching methods use the measured jaw position. A reading of 36% or higher initially counts as open. If an entire demonstration stays on one side of that boundary, a clear sustained stroke can supply the two states. This changes labels only and never commands the gripper.

For wide parts in **By hand**, open the empty jaws at the beginning and pause briefly. Show a single close, carry, and release, then pause again before finishing. If only the initial opening crosses 36%, the 3D policy preview checks the remaining jaw travel for a clear close and release above that threshold. It can start at the first settled opening. The saved take and taught playback retain the initial stroke.

**Wearable load stops** are set to 1,000 raw counts for each arm joint and the gripper. Either sign triggers a pause at the threshold with manual enable required. This setting is close to the maximum 1,023-count reading and gives little margin for detecting a jam. Servo readings do not measure calibrated force. Watch the jaw opening, avoid sustained pressure against a blocked joint, and keep the power switch accessible. The automated calibration scan retains its own lower limits of 600 for the arm and 350 for the empty gripper.

**Devices & settings → PAUL IMU** shows the connected controller's grip mode and thresholds. The same settings appear under `servos.controls` at `/api/status`. They only affect the host controller. The servo firmware settings are unchanged.

## Review a demonstration

**Taught** plays the complete example using the original joint measurements, jaw opening, timestamps and segmented surfaces. During inference this view opens first. **Policy** starts automatically once the model finishes. **Current** shows the latest pose. Use the timeline to pause or scrub and the loop icon to toggle repeat. In Real mode the camera feed stays live throughout. Playback runs entirely on the digital twin.

For a hand take with a single recorded jaw state and a distinct opening stroke, PAUL infers close and release from the measured jaw travel. The review preserves the joint readings and timestamps. Check the pickup in **Taught**. A gap line measures the distance from the fixed pad to the nearest tracked surface. If the gap looks wrong, compare the cross with the physical finger and check the part outline before teaching again. **Policy** flags missed grasps and ends a stalled attempt early.

**Retry** runs Instant Policy again from the original starting observation. In Real mode, **Use live** starts a new prediction from the current measured pose and the latest visible part and tray. Both keep the same teaching example. **New demo**, mode changes, calibration changes and restarts clear the current session. Saved skills remain available.

As in the [upstream simulation](https://github.com/vv19/instant_policy/blob/72281736672a555e9c9834eb15c225e2f1baaf93/sim_utils.py), each model call receives an updated scene. The console projects targets onto the SO-101, then feeds the resulting pose and object points back to the model. It asks for another prediction at a jaw transition or the end of the current group of actions. Orange targets show a rejected pose. The arm holds its last valid pose and the model gets another chance to replan.

The preview approximates a grasp when enough part points lie between the jaws at closure. It moves those points rigidly with the simulated gripper and estimates a vertical drop at release. “Released over the tray” means the projected part center fell within the tray's estimated footprint. This simplified check cannot verify real contact, clearance or a successful placement. The simulation ends on release, a predicted tool position below the table, four calls with little progress or 30 calls. Policy playback uses illustrative timing. A saved prediction cannot command motors.

## Save and reuse a skill

When you finish a valid demonstration in **By hand**, **PAUL** or **Sim**, the controller saves it on this computer before running Instant Policy. Look for **Saved to Skills**. If writing fails, use **Retry save** before leaving the session. Stopping early or losing tracking before you finish leaves the take out of the library.

- Open **Skills** to review a take, change its name with the pencil, or switch between **Taught** and the last saved **Policy** prediction. Both timelines work with the camera and arm disconnected. An older **Preview only** entry contains just the prediction.
- **Predict** runs the local checkpoint again using the saved demonstration and its starting scene. The new forecast replaces the previous forecast for that skill, except when a recovered skill already has a successful preview and the new attempt fails. The example stays unchanged.
- **Use live** uses a saved real demonstration with the current measured arm pose and visible objects. It requires an idle, connected Real session and calibrated view. The result is temporary and stays on the twin. Opening a skill never starts a hardware connection, changes calibration or commands motors.

Instant Policy uses each example as context at prediction time. Skills share the installed model in WSL. Each skill records the checkpoint SHA-256 and inference settings so the console can check compatibility. A model mismatch still allows playback.

### Recover a pick after tracking loss

For a physical demo with one clear pickup and release, PAUL selects ten observations by phase and distance traveled. Three show the closed gripper carrying the object between pickup and release. Long pauses no longer consume those slots. Other motion patterns, short phases and missing measurements at those slots use the original sampler.

If you successfully placed the object but **Taught** shows a tracking error, open the original in **Saved skills** and choose **Recover pick**. Use this only for a stationary tray and a rigid object that stayed in the jaws. Recovery checks that the initial object fits the measured grasp, that the reported track disagrees, and that the measured lift and transfer end over the tray. It refuses to move a distant part into the grasp.

The separate copy starts with open jaws. It preserves measured arm poses, jaw openings, relative timing and tray observations. Its estimated object path uses the first clear surface, follows the gripper rigidly from closure until release and approximates a vertical drop. The recovery details in `skill.json` include the original ID, trim, modeled sample count, original gap and waypoint indices. The original recording and its forecast are unchanged.

Choose **Predict** on the recovered copy for up to three fresh Instant Policy attempts from the same starting scene. The console stops on a simulated pickup and release over the tray with no missed closes or unreachable poses. It shows the attempt count. If all fail, it shows the last result and preserves any successful preview on disk. **Use live** starts from fresh arm and camera measurements and never overwrites the saved forecast.

To back up skills, copy the entire `recordings/skills/` folder. Each entry has a unique directory with `skill.json` for metadata and calibration, `demo.npz` for measured joint angles, gripper openings and states, relative times, estimated-frame flags and segmented 3D points, and `policy.json` when a prediction is available. To restore from your backup, put those directories back under `recordings/skills/` and reopen **Skills**. Keep a separate backup when moving or removing the repository.

### Ring on peg

In **Real**, choose **Ring on peg** under the camera. Import the printed kit once before launching Studio to use the actual mesh surfaces.

```powershell
.\.venv\Scripts\python.exe -m damascus.stack_cad "$HOME\Downloads\PAUL_Stack.3mf"
```

Studio samples **Roll 1** and **Stand** into `recordings/stack-surfaces.npz` and marks the preview **3MF**. Without that file, it uses the nominal annular and cylindrical surfaces. The initial camera fit uses a visible opening, rim and measured work surface. Partial tracking starts from the measured table position or wrist. It fits visible depth points to the mesh using trimmed ICP with a known axis. On black filament with unreliable depth it can also match the visible CAD outline, excluding the projected fingers. A wrist estimate alone cannot prove pickup.

**Teach with PAUL**. Choose a slot and show the ring and peg together. A single short joystick press does the same thing as the purple teaching button. Press once to set up, again when ready to recenter and follow, then once to save after releasing and lifting away. Keep the joystick centered for recentering. Occlusion during manipulation does not discard synchronized poses and jaw readings. Studio saves timestamped files in `recordings/ring-demos`. Retaking a slot preserves the earlier file. Use the checkboxes to select one to four takes. Instant Policy receives ten measured observations per demonstration and both CAD surfaces as context. Before pickup it emphasizes the final approach, pinch and lift. With the jaws closed it samples the carry, release and withdrawal. The model weights stay unchanged.

**Use selected demos with Instant Policy** starts a physical preview if the scene is ready. **Predict in 3D** shows a separate rollout from the first selected demonstration's final approach. That rollout uses the network and SO-101 inverse kinematics. It may miss the rim, stall or exceed the arm's reach. It cannot enable the motors. The **Checked path** is a hybrid. Instant Policy steers the descent and carry and requests both jaw transitions. Geometry sets the vertical entry, pinch depth and alignment over the post. The four tabs show individual model predictions. The controller queries again at the measured hover, grasp, transport and release poses. If a prediction is inconclusive it tries another sample and can hold. It never falls back to a demonstration replay.

1. Put one dark roll and the upright stand on a matte light surface. The roll is 40 mm across the foot, 18 mm tall and has a 28 mm bore. The 90 mm stand has a 16 mm shaft with a tapered tip 76 mm above the table. Keep the printed marker clear. Unlock alignment for the live check.
2. In **Guides**, match the ring to the dashed gold circle and the stand base to the mint circle. The guides place the two centers about 124 mm apart. The table pickup uses a 240 mm maximum radius from the pivot. The elevated placement uses up to 253 mm because the lowest transfer point at the shaft is 74 mm above the table. Every proposal still has to pass inverse kinematics and the sweep test. Keep at least 118 mm between them and leave the paper marker visible. A different light angle may still cast a shadow over the pickup. Solid outlines show silhouette matches. The outline percentages describe silhouette overlap. Gold dots show measured rim edges when the shadow breaks the outline. The rim percentage reports how many of the 64 checks agreed with the shape. If the ring covers the top of the post, the base edge percentage reports how much of the disk edge the camera can still measure. PAUL also checks the shaft in depth. For a bare table leave **Ring support** at 0. For an elevated pickup, center the ring on a stable light-colored support 20–40 mm high, 65–100 mm across, and enter its measured height. Leave the stand on the table.
3. **Show live** switches from a preview to the camera measurements. When you lift a ring by hand, a plum outline and estimated height show where Studio sees it above the table. Keep part of the opening visible. The twin can show the last measured ring for up to a second with a **Last seen** label. Neither a hand-held estimate nor a remembered position can authorize pickup or confirm a grasp. Use **Show path** to review the route again.
4. Switch between **Arm** and **Grip**, orbit and scrub to inspect the checked preview. The fixed finger enters the center of the hole vertically. The arm holds still as the outside finger closes. Leave the ring loose with room to slide toward the arm, about 8.7 mm. The preview estimates this slide. The inner finger stays above the peg while the first 2 mm of taper enter the bore. The fall onto the stand after opening is illustrative.
5. With the empty arm at a steady raised rest and the jaws at least 100 mm above the work surface, choose **Check real path**. The check needs a connected, calibrated arm, a fresh marker and six steady camera views. It evaluates encoder limits, the swept fingers, the table, support and peg. The preview shows how far the fixed and moving fingertips enter the 18 mm rim at closure, typically 10–11 mm. The model checks for at least 4.7 mm of clearance over the surface during entry, pinch and lift. Only the vertical pickup area allows a measured clearance estimate down to 4 mm. Studio measures the surface around the ring in six frames. A higher local surface can raise the pinch by up to 3 mm. A negative reading never lowers the target. This correction is fixed through the retry. A change over 1 mm upward or 2 mm downward requires another check. These estimates depend on calibration and arm flex. After a missed lift, a low start can qualify for **Rise clear** if the closed jaws are visibly empty and vertical above the pickup. Check that the first move in the preview raises them before moving across the table.
6. Review the checked path. Only the live check can enable **Run once on SO-101**. Confirm the workspace is clear and keep the power switch accessible. Click once for a two-second countdown and the full sequence. Keep the tab visible and focused. **Pause run**, **Esc** or leaving the tab requests a powered hold. Near the rim the final two degrees of the descent slow to at most 2°/s. The bare-table routine measures the jaw gap above the local tabletop and checks a separate platform only for a raised ring. At each arm stop the controller measures steady joint error and makes limited corrections. If a joint appears stuck, it holds the command for 250 ms to measure any delayed response. Once the tip and predicted bore center are steady within 4 mm and each joint is within 1° on approach, the controller stops correcting and verifies the waypoint. Centering, insertion and threading use a tighter 1.25 mm and 0.45° threshold for corrections. The controller carries the offsets into the next move and discards them at the end of the run. It leaves the arm joints alone during jaw strokes. At the open hover, Studio takes three synchronized views. If the ring is over 1 mm and at most 3 mm from the reviewed center, it can adjust the pickup once. It checks the entire remaining sweep, confirms the scene again, moves sideways at the hover height and measures again before descending. The peg and release goals stay fixed. A larger shift needs a fresh path check.

7. The closing finger can move up to another 0.85% of its calibrated range after reaching the modeled rim. The servo holds its setpoint during travel. At rest, Studio reads signed motor effort and backs off the extra pressure near the 500-count cutoff. The displayed jaw load measures motor effort. Actual fingertip force is unknown. A small encoder shift during verification clears old camera samples and allows up to 1.6 seconds to settle. Pause or Esc requests a hold.

   After the pinch, Studio looks for the lifted rim in three fresh views. Each needs measured surfaces on the rim or a matching, elevated silhouette clear of the fingers with exposed tabletop at the old location. It then stops searching for the ring and shows **Gripper estimate** from the measured joints. The camera keeps measuring the stand. A change in jaw opening or two clear views through the expected ring wall can stop a carry. Occlusion alone cannot prove a drop. The estimate can miss a slip hidden by the fingers. Full ring detection resumes when the jaws open. After withdrawal, three depth views of the raised rim around the measured peg can confirm placement. If Studio reports **Placement unverified**, check the stand before another run.

8. One run allows up to **two attempts**. A retry requires three fresh views of the ring on its support at Lift, low jaw load and no evidence of a carried ring. The arm rises to the checked hover with the jaws closed. There, Studio must confirm empty jaws in depth, find the ring within 20 mm of the original pickup and verify the peg has stayed within 3 mm. It checks the revised sweep and takes three more measurements before another approach. The placement stays fixed. An uncertain grasp or a second miss ends the attempt in a hold.

9. If the ring or peg briefly disappears, Studio automatically rechecks the view at the waypoint. Studio allows a one-second interruption and time to collect three fresh confirmations at rest. Losing the console connection stops the attempt. A sustained loss, changed setup, stale camera or motor fault can still stop the run. Inspect the actual placement afterward. A new run needs a fresh check. **Stop · Torque off** releases the arm and gripper.

### Supervised physical transfer

1. Start in **Real** with the arm supported at a raised, stationary pose and the empty gripper open. Use the fitted arm model and the same stationary rail, marker, work surface, upright part and tray as the skill. Show the marker, unlock the camera reference, outline both objects and verify them in **Mask**.
2. Choose **Skills → your physical skill → Check real path**. This leaves torque unchanged. The server uses fresh geometry and up to three local policy predictions. A distant resting pose adds a checked approach to the taught starting posture. Review the entire path on the twin.
3. Physical feedback currently targets an upright cylindrical bottle and a stationary tray. Use **Select bottle** for a white bottle with a colored cap. Keep both objects still during **Check real path**. The controller combines nine fresh depth views to fit the bottle wall, centers the two pad surfaces at the taught jaw opening and checks the approach, table clearance, carried object and release against the measured rim. Check the displayed diameter against the bottle. A saved policy movie is a forecast. Only **Check real path** creates a fresh physical plan.
4. Stay outside the arm's full reach, keep power cutoff accessible and check the sweep and cable slack. Confirm in the panel, then **Hold to run on SO-101** for the countdown and movement. Keep the tab focused. Release or press **Esc** to request a powered hold. **Stop · Torque off** releases all six motors and the arm and object can fall. The button is a software control, not an emergency stop.
5. While held, the controller gets new local Instant Policy action chunks from measured depth, joint pose and jaw state above the bottle and before intermediate carry moves. It limits changes to the reviewed route, rechecks the remaining path and checks the scene again after inference. Before closing, it verifies both open fingers separately against depth. For a stable horizontal miss over 5 mm and up to 16 mm, it can retrace the checked descent with open jaws once, replan above the bottle and verify the new approach. Uncertain alignment or a second failed check pauses the run. The serial worker retains encoder checks and the 500-count gripper load ceiling.
6. The camera looks for the bottle at its starting position and between the raised jaws. A confirmed miss on both lift checks with low jaw load permits **one** reopening at the reviewed hover and one fresh approach. After a verified lift, the bottle position follows the measured wrist and the camera stops searching for the bottle by color. At each remaining feedback checkpoint the controller checks jaw opening, the tray and fresh depth on the expected cylinder. Only measured surfaces go to Instant Policy. Insufficient wall or tray depth, a second miss or a changed grip pauses the run. The full tracker resumes at release. Confirm placement visually. The last run's measured poses, load and decisions stay in `.runtime/last-transfer.local.json` without video. A completed or interrupted run requires a fresh path check.

**Check fingers** in the physical skill panel takes a stationary snapshot with open jaws and both objects outlined. Trace the current bottle from base to cap. The snapshot compares estimated fingertip clearance with the arm model and shows where the pads would meet the bottle at the demonstrated opening. It never commands movement, changes calibration or approves a path. A previous take from this same arm can supply the aperture for this diagnostic after a pickup refit. A physical run still requires a take from the current calibration. The original alignment blocks closing above 12 mm mismatch. With pickup alignment, the live check at **Align** requires less than 5 mm mismatch both before and after accounting for local desk depth. Both modes require at least 10 mm measured clearance before closing. A fresh preview allows extra clearance for taller bottles. The controller keeps the calibrated table height and makes no live vertical correction.

These are stationary feedback checkpoints on a constrained path. Keep people, cables and unrelated obstacles out of the sweep. There is no general collision or person detection. The [upstream deployment example](https://github.com/vv19/instant_policy/blob/72281736672a555e9c9834eb15c225e2f1baaf93/deploy.py#L49-L64) leaves the robot controller and the amount of each prediction to execute up to the integrator.

## Voice and privacy

The backend uses `GEMINI_API_KEY` or the existing PAUL key in `~/Documents/HackPrinceton26/.env`. To use a different path, set `PAUL_ENV_FILE`. Copy [the example](.env.example) to a local `.env` to override settings. Gemini receives only the requested audio or text and the intent prompt. Windows speech synthesis reads local instructions aloud. Use `-Quiet` or the speaker control to mute guidance.

The server binds to loopback. Camera frames, masks, joint telemetry and object geometry stay on this machine. Teaching holds up to two minutes of measurements in memory. Completed skills persist locally without camera video, audio or transcripts. Recordings, calibration and diagnostic files are excluded from Git. Instant Policy conditions on one demonstration for ordinary transfers or one to four selections for Ring on peg. Only a fresh, locally checked route can enter supervised transfer. Voice and recorded previews cannot start it.

## Checks and troubleshooting

- The camera and tracker run on Windows. The tracker keeps the newest synchronized color and depth pair and the wrist reading at its arrival. If processing takes longer than one frame, it skips older pairs. The local HTTP feed only encodes a mask or depth image when requested. Each multipart image carries `X-Frame-Age-Ms`, the time from receiving the sensor pair in Python to preparing the HTTP response. It excludes camera, USB, network and browser delay. WebSockets carry controls and telemetry. WSL handles Instant Policy inference.
- Check `trackingQuality` in `/api/status` for measured pixel counts, tray depth agreement, jaw coverage, processing time and skipped pairs since camera startup. When an error interrupts a hardware take, `.runtime/last-tracking-failure.local.json` retains up to 100 recent observations for diagnosis. The report stays local and excludes images, audio and point clouds.
- Both teaching modes use the same measured joints and fixed finger geometry. If the cross is off, check the pivot and rail direction first, then compare the stationary wrist and fixed finger in more than one pose. An error in one view is insufficient to set joint offsets.

- The **Devices & settings** panel reports camera, serial, Gemini and checkpoint status. Close other camera viewers and serial monitors before connecting. If you plug in the arm during setup, select **Retry arm connection**. If a take was interrupted, start setup again.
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
