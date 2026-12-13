"""One state machine for the browser and wearable. No AI output can authorize alignment."""

import json
import logging
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import numpy as np

from . import simulation as sim
from . import voice
from .grasp_check import hand_preview, hand_states, live_opening
from .pad_scan import PadScan, idle_scan, pickup_projection, sensor_check
from .policy import BASE, MAX_SAMPLES, validate_samples
from .rollout import MAX_QUERIES, geometry, table_points
from .ring_demos import RingDemos, RingTake
from .workspace import Workspace

MOTION = {
    "capture",
    "range_ready",
    "return",
    "countdown",
    "aligning",
    "relaxing",
    "teaching",
    "pad_scan",
    "transfer",
}
IDLE = {"idle", "stopped", "error", "preview"}
MAX_COVER_SECONDS = 2.0
TRACKING_REPORT = BASE / ".runtime" / "last-tracking-failure.local.json"
RANGE_PROMPTS = {
    "c": "Bend your elbow as far as comfortable.",
    "d": "Your elbow can stay bent. Hold your upper arm at a comfortable height.",
    "e": "Face forward and reach comfortably to your left.",
    "f": "Keep facing forward and reach comfortably to your right.",
}


def save_tracking_report(rows):
    """One bounded local trace. Keep images, audio and point clouds out of logs."""
    try:
        temp = TRACKING_REPORT.with_suffix(".tmp")
        temp.write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
        temp.replace(TRACKING_REPORT)
    except (OSError, TypeError, ValueError):
        logging.getLogger(__name__).exception("Could not save tracking diagnostics")


def observation_gap(frame):
    """Describe what was missing when a take timed out, before the view changes."""
    if frame is None:
        return "No fresh camera frame. Check the Gemini 2 feed."
    if not frame.calibrated:
        return "Table alignment lost. Check the marker and camera."
    if frame.cloud is not None:
        return "Objects visible, but no synchronized arm and camera reading for 0.5 s."
    issues = frame.issues or {}
    if "Tray" in issues:
        return "Tray tracking interrupted. " + issues["Tray"]
    if frame.can is not None:
        return "Can tracking interrupted. " + issues.get("Block", "Check the visible wall in Mask.")
    if "rimVisible" in (getattr(frame, "bottle", None) or {}):
        return "Bottle tracking interrupted. " + issues.get("Block", "Check the rim and body in Mask.")
    return "Object tracking interrupted. " + issues.get("Block", "Check the mask and try again.")


class Session:
    def __init__(self, rig, policy, speaker, skills=None):
        self.rig, self.policy, self.speaker = rig, policy, speaker
        self.skills = skills
        self.ring_demos = RingDemos(BASE / "recordings" / "ring-demos")
        self.ring_take = None
        self.save_job = None
        self.library_run = None
        self.transfer = None
        self.sim = rig is None
        self.workspace, self.alternate = Workspace.load_pair()
        if rig:
            rig.camera.configure(self.workspace)
        self.releasing = None
        self.checking_off = False
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.now = time.monotonic()
        self.phase, self.entered, self.revision = "idle", self.now, 0
        self.message = "Double-press the joystick or ask me to help train PAUL."
        self.samples = []
        self.covered = []
        self.bridged = 0
        self.tracking_history = deque(maxlen=100)
        self.prediction = self.job = self.voice_job = None
        self.preview_id = None
        self.cancel_rollout = threading.Event()
        self.query_number = 0
        self.voice_cancel = threading.Event()
        self.voice_state, self.transcript, self.level = "", "", 0.0
        self.elapsed = self.remaining = 0
        self.capture_stage = ""
        self.use_mounts = False
        self.ranges_only = False
        self.notice = ""
        self.last_heartbeat = self.now
        self.authorized = False
        self.cached_key = bool(voice.key())
        self.last_sample = 0
        self.live_query = False
        self.hand = False
        self.hand_owner = None
        self.pad_scan = None

    def reset_take(self):
        self.pad_scan = None
        self.hold()
        self.cancel_input()
        self.save_job = None
        self.samples.clear()
        self.bridged = 0
        self.job = self.prediction = None
        self.elapsed = 0
        self.capture_stage = self.transcript = ""
        self.live_query = self.use_mounts = False

    def switch_mode(self, target):
        if (
            target not in ("simulation", "hardware")
            or (target == "simulation") == self.sim
        ):
            return
        if (
            self.phase not in IDLE | {"preparing", "ready"}
            or self.voice_state
            or self.releasing
        ):
            self.notice = "Stop the current session before switching modes."
            return
        self.reset_take()
        self.hand = False
        if target == "hardware":
            from .rig import Rig

            replacement = Rig()
            try:
                replacement.camera.configure(self.workspace)
                replacement.start()
            except Exception:
                replacement.close()
                raise
            self.rig = replacement
            self.sim = False
            self.set(
                "idle",
                "Real camera selected. Check workspace calibration before teaching.",
                "",
            )
        else:
            retired = self.rig
            self.rig = None
            self.sim = True
            self.set("switching", "Releasing the camera and serial ports…", "")
            self.releasing = self.pool.submit(retired.close)

    def calibrate_table(
        self,
        height,
        forward,
        right,
        travel,
        marker_mm,
        screen_mm,
        yaw=0,
        source="",
        *,
        model_offsets=None,
        encoder_id=None,
        pickup_fit=None,
        reach_trim=None,
    ):
        if (
            not self.rig
            or self.phase not in IDLE | {"preparing", "ready"}
            or self.voice_state
        ):
            self.notice = (
                "Select Real and stop the current demonstration before calibration."
            )
            return
        # Only a validated server-side proposal can supply joint corrections.
        # Changing the marker or carriage must not change the encoder model.
        workspace = Workspace(
            height,
            forward,
            right,
            travel,
            marker_mm,
            screen_mm,
            yaw,
            source,
            self.workspace.model_offsets if model_offsets is None else model_offsets,
            self.workspace.encoder_id if encoder_id is None else encoder_id,
            self.workspace.pickup_fit if pickup_fit is None else pickup_fit,
            self.workspace.reach_trim if reach_trim is None else reach_trim,
        )
        other = (
            self.workspace
            if workspace.source != self.workspace.source
            else self.alternate
        )
        workspace.save(other)
        self.reset_take()
        self.workspace, self.alternate = workspace, other
        self.rig.camera.configure(workspace)
        self.rig.frame = None
        self.set(
            "idle",
            "Workspace saved. Check the pivot and +X arrow in Mask before teaching.",
            "",
        )

    def set(self, phase, message, prompt=None):
        if phase == "teaching":
            self.tracking_history.clear()
        self.phase, self.message = phase, message
        self.entered = self.now
        self.remaining, self.notice = 0, ""
        self.revision += 1
        if prompt != "":
            self.speaker.say(prompt or message)

    def cancel_input(self):
        self.voice_cancel.set()
        self.voice_job, self.voice_state, self.level = None, "", 0.0
        self.speaker.say("")

    def hold(self, *, release=False, reason=None):
        self.ring_take = None
        if self.transfer:
            self.transfer.finish(self, reason or self.message)
        self.transfer = None
        if self.library_run is not None:
            self.library_run.set()
        self.cancel_rollout.set()
        self.preview_id = None
        self.authorized = False
        self.hand_owner = None
        self.covered.clear()
        self.ranges_only = False
        if self.rig:
            if release:
                self.rig.stop(release=True)
            else:
                self.rig.stop()

    def stop(
        self, reason="Stopped. The arm is on hold.", error=False, *, release=False
    ):
        interrupted_take = error and self.phase == "teaching"
        interrupted = self.pad_scan if self.phase == "pad_scan" else None
        self.pad_scan = None
        self.checking_off = bool(release and self.rig and self.rig.online)
        if self.checking_off:
            reason = "Stopping. Checking torque on all six motors."
        elif release:
            reason = "Stopped. No arm connection to verify torque."
        elif self.hand and self.phase in {"relaxing", "teaching"}:
            reason = (
                reason if error else "Recording stopped."
            ) + " Support the arm. Stop releases the gripper."
        self.hold(release=self.checking_off,reason=reason)
        if interrupted_take and self.tracking_history:
            self.pool.submit(save_tracking_report, list(self.tracking_history))
        if self.checking_off:
            self.off_requested_at = time.perf_counter()
        self.cancel_input()
        self.job = None
        self.set("error" if error else "stopped", reason)
        if interrupted and interrupted.data["checks"]:
            interrupted.save_report(self, failure=reason)

    def prepare(self, redo=False):
        if self.phase not in IDLE | {"ready", "preparing"}:
            raise ValueError("Stop the current demonstration first.")
        if self.stack_pending():
            if not self.ring_demos.slot:
                raise ValueError("Choose a demo slot to record again.")
            self.hand = self.rig.hand = False
        if self.hand and redo:
            raise ValueError("Choose PAUL to recalibrate the wearable.")
        self.hold()
        self.save_job = None
        self.prediction = None
        self.samples.clear()
        self.bridged = 0
        self.capture_stage = ""
        self.elapsed = 0
        self.use_mounts = not redo and bool(self.rig and self.rig.model.mounts)
        self.set(
            "preparing",
            "Checking the arm and camera. Keep the arm supported."
            if self.hand
            else "Checking the arm, wearable and camera.",
            "Let’s get your demonstration ready.",
        )
        if self.rig:
            self.rig.connect()

    def capture(self, stage):
        self.capture_stage = stage
        text = {
            "a": "Reach straight forward at shoulder height, palm down.",
            "b": "Lower your straight arm toward the floor.",
            "recenter": "Reach forward comfortably, palm down.",
            **RANGE_PROMPTS,
        }[stage]
        self.set("capture", text + " Hold still.")
        self.collecting = False

    def range_prompt(self, stage, error=""):
        self.capture_stage = stage
        prompt = RANGE_PROMPTS[stage] + " Click once when ready."
        self.set("range_ready", prompt)
        if error:
            self.notice = error

    def finish_capture(self):
        stage = self.capture_stage
        try:
            complete = self.sim or self.rig.complete(stage)
        except ValueError as error:
            if stage not in RANGE_PROMPTS:
                raise
            self.range_prompt(stage, str(error))
            return
        if self.sim:
            self.countdown()
        elif stage in RANGE_PROMPTS:
            if not complete:
                order = list(RANGE_PROMPTS)
                self.range_prompt(order[order.index(stage) + 1])
            elif self.ranges_only:
                self.ranges_only = False
                self.capture_stage = ""
                self.set("idle", "All four PAUL ranges saved. Start setup when ready.")
                self.notice = self.message
            else:
                self.set(
                    "return",
                    "Four ranges saved. Reach straight forward, palm down, to start the countdown.",
                )
        elif not complete:
            self.capture("b")
        elif self.ranges_only or not self.rig.ranges_saved:
            self.range_prompt("c")
        elif stage == "b":
            self.set("return", "Return to the straight forward pose, palm down.")
        else:
            self.countdown()

    def start_prediction(self, live=False):
        if len(self.samples) < 10:
            raise ValueError(
                "I need at least ten clear observations. Please demonstrate again."
            )
        if not self.policy.ready:
            raise ValueError(self.policy.message)
        # First preview conditions on the scene at the beginning of the take.
        samples = hand_preview(self.samples) if self.hand else self.samples
        current = samples[0]
        if live:
            current = (
                sim.observe(0, self.workspace.height)
                if self.sim
                else self.rig.observe()
            )
            if current is None or (self.rig and not self.rig.online):
                raise ValueError(
                    "Need a fresh view of the block, tray and measured robot pose."
                )
            if not self.sim:
                current = live_opening(samples, current)
        self.live_query = live
        self.preview_id = uuid.uuid4().hex
        self.cancel_rollout = cancel = threading.Event()
        self.query_number = 0

        def progress(number):
            if self.cancel_rollout is cancel and not cancel.is_set():
                self.query_number = number

        scene = geometry(current.cloud, self.sim)
        self.prediction = None
        self.set(
            "processing",
            "Simulating the task on the digital twin.",
            "Got it. Let me show you what I learned.",
        )
        floor = sim.layout(self.workspace.height)[3] if self.sim else self.workspace.z
        demo, simulated, saved = (
            list(samples),
            self.sim,
            self.save_job,
        )

        def infer():
            # Finish writing the demonstration before GPU work. A disk error
            # should be visible without making the in-memory take unusable.
            key = saved.result() if saved and saved.exception() is None else None
            result = self.policy.infer(
                demo,
                current,
                simulated=simulated,
                floor=floor,
                cancel=cancel,
                progress=progress,
            )
            result.update(scene)
            if key and not live and not cancel.is_set():
                self.cache_prediction(key, result)
            return result

        self.job = self.pool.submit(infer)

    def cache_prediction(self, key, result):
        try:
            self.skills.save_policy(key, result)
        except (OSError, ValueError, TypeError, KeyError):
            logging.exception("Saved demonstration without the optional forecast")

    def save_take(self):
        if not self.skills:
            return
        validate_samples(self.samples)
        samples, workspace = list(self.samples), self.workspace
        source = "simulation" if self.sim else "hand" if self.hand else "paul"
        floor = sim.layout(workspace.height)[3] if self.sim else workspace.z
        elapsed = self.elapsed
        cached = (
            self.prediction if self.phase == "preview" and not self.live_query else None
        )

        def save():
            try:
                key = self.skills.save(
                    samples,
                    source=source,
                    workspace=workspace,
                    floor=floor,
                    duration=elapsed,
                )
                if cached:
                    self.cache_prediction(key, cached)
                return key
            except Exception:
                logging.exception("Could not save the demonstration")
                raise

        self.save_job = self.pool.submit(save)

    def saved(self):
        job = self.save_job
        if not job:
            return None
        if not job.done():
            return {"state": "saving"}
        return (
            {"state": "error"}
            if job.exception()
            else {"state": "saved", "id": job.result()}
        )

    def finish(self):
        if self.ring_take is not None:
            take = self.ring_take
            self.hold()
            info = self.ring_demos.save(take)
            self.set("idle", f"Demo {take.slot} saved. " + (
                info["issue"] or ("Reset the ring for the next take." if self.ring_demos.slot
                else "Select your demos for Instant Policy.")
            ))
            return
        if self.covered:
            self.stop(
                "Block still covered. The unverified end of the take was discarded.",
                True,
            )
            return
        self.hold()
        if not self.sim:
            self.samples = hand_states(self.samples)
        self.save_take()
        self.start_prediction()

    def trace_tracking(self, obs):
        frame = self.rig.frame
        quality = getattr(frame, "quality", None)
        if not quality or (
            self.tracking_history and self.tracking_history[-1]["stamp"] == frame.stamp
        ):
            return
        self.tracking_history.append({
            **quality,
            "stamp": frame.stamp,
            "elapsed": self.elapsed,
            "state": frame.tracking,
            "issues": frame.issues,
            "method": "hand" if self.hand else "paul",
            "object": "can" if frame.can else "bottle" if frame.bottle else "part",
            "sample": "missing" if obs is None else "estimated" if obs.estimated else "measured",
            "jawPctOpen": round(self.rig.pose[5], 1),
        })

    def record(self, obs, now):
        """Keep covered observations provisional until the block reappears."""
        recent = self.covered or self.samples
        if obs is None or (recent and obs.stamp <= recent[-1].stamp):
            return
        if recent and obs.stamp - recent[-1].stamp > 0.5:
            raise ValueError("Missing synchronized measurements. Check camera and arm.")
        if self.covered or obs.estimated:
            if not self.samples:
                return
            if obs.stamp - self.samples[-1].stamp > MAX_COVER_SECONDS:
                raise ValueError(
                    "Block hidden for over two seconds. Uncover it and retry."
                )

            def center(sample):
                return np.median(sample.cloud[:1024], axis=0)

            if np.linalg.norm(center(obs) - center(recent[-1])) > 0.045:
                raise ValueError(
                    "The block moved outside its expected location. Recheck the mask."
                )
        if obs.estimated:
            self.covered.append(obs)
        else:
            self.bridged += len(self.covered)
            self.samples.extend(self.covered)
            self.covered.clear()
            self.samples.append(obs)
        self.last_sample, self.last_good = now, now

    def voice_request(self, text=""):
        if self.voice_state:
            self.cancel_input()
            return
        if self.phase in MOTION:
            self.stop("Voice requested. Motion paused.")
        if not self.cached_key:
            raise ValueError("Gemini key missing. Use the manual controls.")
        self.speaker.say("")
        self.transcript = ""
        self.voice_cancel = threading.Event()
        cancel = self.voice_cancel
        self.voice_state = "thinking" if text else "listening"
        self.voice_rev = self.revision

        def process():
            def meter(v):
                if not cancel.is_set():
                    self.level = v

            data = text or voice.listen(cancel, meter)
            if cancel.is_set():
                return None
            self.voice_state = "thinking"
            return voice.interpret(data)

        self.voice_job = self.pool.submit(process)

    def handle_reply(self):
        future, self.voice_job = self.voice_job, None
        self.voice_state, self.level = "", 0
        answer = future.result()
        if not answer:
            return
        intent, self.transcript = answer
        if intent == "stop":
            self.stop()
        elif self.voice_rev != self.revision:
            self.notice = "Session changed. Ask again."
        elif intent == "prepare":
            self.prepare()
        elif (
            intent in ("finish", "preview")
            and self.phase in IDLE
            and len(self.samples) >= 10
        ):
            self.start_prediction()
        elif intent == "status":
            missing = [] if self.sim else self.rig.missing()
            self.notice = ("Check " + ", ".join(missing)) if missing else self.message
            self.speaker.say(self.notice)
        else:
            self.notice = "Say “Help me train PAUL” to start the guided setup."
            self.speaker.say(self.notice)

    def command(self, action, **args):
        if action in ("transfer_watch", "transfer_end"):
            t = self.transfer
            if (
                self.phase == "transfer" and t and t.owner is args.get("owner")
                and t.ticket == args.get("token")
            ):
                if action == "transfer_end":
                    self.stop(
                        "Run paused. Check the path to start again."
                        if t.run_once else "Button released. Motion stopped. Check the arm."
                    )
                else:
                    now = time.monotonic()
                    if 0 <= now - t.watch < 0.24:
                        t.watch = now
            return
        if action == "hand_grip":
            target = args.get("target")
            if (
                self.hand
                and self.rig
                and self.authorized
                and self.phase == "teaching"
                and self.hand_owner is not None
                and args.get("owner") is self.hand_owner
                and not self.voice_state
                and self.now - self.last_heartbeat <= 1.5
                and target in ("open", "close", "watch", "cancel")
            ):
                try:
                    self.rig.hand_input(target)
                except (ValueError, RuntimeError, OSError) as exc:
                    self.stop(str(exc), True)
            return
        self.notice = ""
        try:
            if action == "stop":
                self.stop()
                return
            if action == "stop_off":
                self.stop(release=True)
                return
            if self.checking_off:
                return
            if self.releasing:
                return
            if self.phase == "transfer":
                if action in ("voice", "click"):
                    self.stop("Transfer interrupted. Check the arm.")
                return
            if action == "ring_slot":
                slot = args.get("target")
                if (self.phase in IDLE and self.stack_pending() and not self.library_run
                    and type(slot) is int and 1 <= slot <= 4):
                    self.ring_demos.slot = slot
                    self.transfer = None
                    self.revision += 1
                return
            if action == "ring_button" and not self.stack_pending():
                return
            if action == "ring_button":
                action = "click"
            if action == "transfer_begin":
                if self.phase not in IDLE or not self.transfer or self.sim:
                    raise ValueError("Check the real path first.")
                self.transfer.confirm(
                    self, args.get("owner"), args.get("token"), args.get("clear")
                )
                self.set(
                    "transfer",
                    "Stay clear. Pause or Esc to hold."
                    if self.transfer.run_once else "Stay clear. Release the button to hold.",
                    "",
                )
                self.remaining = 2
                return
            if self.phase == "pad_scan":
                if action in ("voice", "click"):
                    self.stop(
                        "Calibration interrupted. Check the arm before starting again."
                    )
                return
            if action in (
                "scan_connect",
                "scan_table",
                "scan_plan",
                "scan_refit",
                "scan_begin",
                "scan_apply",
            ):
                if (
                    self.sim
                    or not self.rig
                    or self.phase not in ("idle", "stopped", "error")
                    or self.voice_state
                    or self.library_run is not None
                    or self.samples
                ):
                    raise ValueError(
                        "Use Real with no active take, voice request or prediction."
                    )
                owner = args.get("owner")
                pickup = bool(
                    getattr(getattr(self.rig, "encoder", None), "offsets", None)
                )
                if action == "scan_connect":
                    self.rig.connect()
                    self.notice = "Connecting to the SO-101 for read-only measurements."
                elif action == "scan_table":
                    frame = sensor_check(self.rig)
                    if not frame.lock_data:
                        raise ValueError("Show the marker to check pickup depth.")
                    _, table = pickup_projection(frame, self.workspace)
                    self.notice = (
                        f"Table checked · {table['tiles']} patches · "
                        f"{table['pickupTiles']} near pickup. "
                        f"Pickup depth vs current plane {table['pickupDeltaMm']:+.1f} mm. "
                        f"New plane RMS {table['pickupRmsMm']:.1f} mm near pickup. Preview only."
                    )
                elif action == "scan_refit":
                    self.pad_scan = None
                    scan = PadScan(
                        self.rig, self.workspace, owner, reviewing=True, pickup=pickup
                    )
                    scan.refit(self)
                    self.pad_scan = scan
                elif action == "scan_plan":
                    self.pad_scan = None
                    self.pad_scan = PadScan(
                        self.rig, self.workspace, owner, pickup=pickup
                    )
                    self.set("idle", "Path checked. Confirm the sweep is clear.", "")
                elif not self.pad_scan:
                    raise ValueError("Check the route first.")
                elif action == "scan_begin":
                    if args.get("closeJaws") is not True:
                        raise ValueError(
                            "Refresh the console to confirm empty gripper closure."
                        )
                    self.pad_scan.arm(
                        self.rig, self.workspace, owner, args.get("clear")
                    )
                    self.set(
                        "pad_scan",
                        "Stand clear. The empty gripper will close after the countdown.",
                        "",
                    )
                    self.remaining = 5
                else:
                    self.pad_scan.apply(self, owner)
                return
            if action != "sound":
                self.pad_scan = None
            if action == "reference":
                if (
                    not self.rig
                    or self.phase not in IDLE | {"preparing", "ready"}
                    or self.voice_state
                    or self.library_run is not None
                ):
                    self.notice = "Stop teaching or predicting before changing the camera reference."
                    return
                self.rig.camera.lock_reference(args.get("target"))
                self.rig.frame = None
                self.revision += 1
                return
            if action == "save_again":
                if self.phase in IDLE and self.saved() == {"state": "error"}:
                    self.save_take()
                return
            if action == "mode":
                self.switch_mode(args.get("target"))
                return
            if action == "method":
                if (
                    not self.rig
                    or self.voice_state
                    or self.phase not in IDLE | {"preparing", "ready"}
                ):
                    self.notice = (
                        "Stop the current demonstration to change the teaching method."
                    )
                    return
                target = args.get("target")
                if target not in ("paul", "hand") or self.hand == (target == "hand"):
                    return
                self.hold()
                self.hand = self.rig.hand = target == "hand"
                self.set(
                    "idle",
                    "Hand teaching selected. Setup only reads the arm."
                    if self.hand
                    else "PAUL selected. Start setup to use the wearable.",
                    "",
                )
                return
            if action == "workspace":
                if self.rig and getattr(self.rig.camera, "fixed", None) is not None:
                    self.notice = "Replace the marker and unlock alignment before changing calibration."
                    return
                self.calibrate_table(
                    args.get("height"),
                    args.get("forward"),
                    args.get("right"),
                    args.get("travel", self.workspace.travel),
                    args.get("marker_mm", self.workspace.marker_mm),
                    args.get("screen_mm", self.workspace.screen_mm),
                    args.get("yaw", self.workspace.yaw),
                    args.get("source", ""),
                )
                return
            if action == "sound":
                self.speaker.enabled = not self.speaker.enabled
                self.speaker.say(self.message)
                return
            if action == "voice":
                self.voice_request(str(args.get("text", ""))[:400].strip())
                return
            if (
                action == "pick"
                and self.rig
                and self.phase in IDLE | {"preparing", "ready"}
            ):
                if args.get("target") in ("stack", "standard") and (
                    self.phase not in IDLE or self.samples or self.library_run or self.voice_state
                ):
                    self.notice = "Finish the current session before changing tasks."
                    return
                try:
                    self.rig.camera.pick(
                        args["target"],
                        args.get("x"),
                        args.get("y"),
                        args.get("outline"),
                        **({"height": args.get("height", 0)} if args["target"] == "stack" else {}),
                    )
                except ValueError as exc:
                    self.notice = str(exc)
                    return
                except (TypeError, KeyError):
                    self.notice = "Click inside the live RGB image to select an object."
                    return
                self.rig.frame = None
                self.notice = ""
                if self.phase in {"preparing", "ready"}:
                    self.set("preparing", "Rechecking the objects.", "")
                else:
                    self.revision += 1
                return
            if action == "click":
                if self.voice_state or self.library_run or self.now - self.last_heartbeat > 1.5:
                    return
                if self.hand and not self.stack_pending() and self.phase != "teaching":
                    return
                if self.phase in IDLE and not self.sim:
                    if self.stack_pending() and (self.transfer or not self.ring_demos.slot):
                        return
                    action = "prepare"
                else:
                    action = {
                        "ready": "confirm",
                        "range_ready": "confirm",
                        "teaching": "finish",
                    }.get(self.phase)
                if not action:
                    return
            if action == "hand_begin" and (
                self.voice_state or self.now - self.last_heartbeat > 1.5
            ):
                self.notice = "Wait for an active console and finish voice input first."
                return
            self.cancel_input()
            if action == "ranges":
                if (
                    self.sim
                    or self.hand
                    or self.phase not in IDLE | {"preparing", "ready"}
                ):
                    raise ValueError(
                        "Stop the current session and select Real and PAUL."
                    )
                if not self.rig.fresh:
                    raise ValueError(
                        "Connect both wearable boards before learning ranges."
                    )
                self.hold()
                self.ranges_only = True
                if self.rig.model.mounts:
                    self.capture_stage = "recenter"
                    self.set(
                        "range_ready",
                        "Reach forward comfortably, palm down. Click once to recenter. The robot stays still.",
                    )
                else:
                    self.capture("a")
            elif action == "zero_lift":
                if not (
                    self.phase == "range_ready"
                    and self.capture_stage == "d"
                    and self.rig
                    and self.rig.fresh
                    and not self.hand
                ):
                    self.notice = "Use 0° is available during the shoulder step."
                    return
                # The recenter reference is exactly zero additional lift.
                self.rig.learn_range("d", self.rig.model.reference)
                self.range_prompt("e")
            elif action == "confirm" and self.phase == "range_ready":
                if self.rig and self.rig.fresh and self.rig.centered:
                    self.capture(self.capture_stage)
                else:
                    self.notice = "Center the joystick and check both boards."
            elif action in ("prepare", "remount"):
                self.prepare(action == "remount")
            elif (
                action == "hand_begin"
                and self.hand
                and self.phase == "ready"
                and self.rig
            ):
                if (
                    args.get("supported") is not True
                    or not self.policy.ready
                    or self.rig.missing()
                ):
                    self.notice = "Support the arm at rest and check setup before releasing the motors."
                    return
                self.rig.release_for_teaching()
                self.hand_owner = args.get("owner")
                self.authorized = True
                self.set(
                    "relaxing",
                    "Keep supporting the arm while PAUL checks all six motors.",
                    "",
                )
            elif action == "confirm" and not self.hand and self.phase == "ready":
                if not self.policy.ready or (self.rig and self.rig.missing()):
                    raise ValueError("Recheck your devices before calibration.")
                if self.stack_pending():
                    self.ring_take = RingTake(
                        self.ring_demos.slot, self.rig.frame, self.workspace.z
                    )
                self.authorized = True
                self.capture("recenter" if self.use_mounts else "a")
            elif action == "finish" and self.phase == "teaching":
                self.finish()
            elif action in ("preview", "live") and self.phase in IDLE:
                self.start_prediction(action == "live")
            else:
                raise ValueError("That step isn’t available yet.")
        except (ValueError, OSError, RuntimeError, TypeError, KeyError) as exc:
            if self.phase in MOTION or self.phase == "preparing":
                self.stop(str(exc), True)
            else:
                self.notice = str(exc)

    def tick(self, now):
        self.now = now
        if self.releasing:
            if not self.releasing.done():
                return
            job, self.releasing = self.releasing, None
            job.result()
            if self.phase == "switching":
                self.set(
                    "idle",
                    "Simulation ready. Use Start setup to run the virtual demonstration.",
                    "",
                )
            return
        if self.rig:
            action = self.rig.poll()
            if self.checking_off:
                torque = self.rig.state.get("torque", {})
                if (
                    self.rig.online
                    and len(torque) == 6
                    and not any(torque.values())
                    and self.rig.state.get("sample_time", 0) > self.off_requested_at
                ):
                    self.checking_off = False
                    self.set("stopped", "Stopped. Torque off on all six motors.", "")
                elif now - self.entered > 1 or not self.rig.online:
                    self.checking_off = False
                    self.set(
                        "error",
                        "Torque off unverified. Keep clear and check motor power.",
                        "",
                    )
                return
            if not self.hand and self.rig.reset_detected and self.phase in MOTION:
                self.stop("Wearable restarted. Recenter before following.", True)
                return
            if action:
                self.command(action)
        if self.phase == "transfer":
            try:
                self.transfer.tick(self)
            except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
                self.stop(str(exc), True)
            return
        if self.phase == "pad_scan":
            try:
                self.pad_scan.tick(self)
            except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
                self.stop(str(exc), True)
            return
        if self.pad_scan and self.phase == "idle":
            if self.pad_scan.data["state"] == "fitting":
                self.pad_scan.finish_fit(self)
            else:
                self.pad_scan.preview(self)
        if self.voice_job and self.voice_job.done():
            try:
                self.handle_reply()
            except Exception as exc:
                self.notice = str(exc)
                if self.phase == "preparing":
                    self.stop(self.notice, True)
        age = now - self.entered
        if self.ranges_only:
            # Standalone IMU calibration never requests or authorizes motor
            # control, and needs neither selected objects nor the policy.
            if (
                self.phase not in ("capture", "range_ready")
                or now - self.last_heartbeat > 1.5
                or not self.rig.fresh
            ):
                self.stop(
                    "Wearable or console disconnected. Recenter to try again.", True
                )
                return
            if self.phase == "capture":
                self.tick_capture(age)
            return
        if self.phase in MOTION:
            if not self.authorized or now - self.last_heartbeat > 1.5:
                self.stop("Console disconnected. Start setup again.", True)
                return
            if not self.policy.ready:
                self.stop("Instant Policy went offline. Restart the console.", True)
                return
            if self.rig:
                if not self.rig.online or (not self.hand and not self.rig.fresh):
                    raise ValueError("Arm or wearable disconnected. Motion stopped.")
                if not self.rig.frame or not self.rig.frame.calibrated:
                    raise ValueError(
                        "Lost the calibrated camera view. Recheck the marker."
                    )
        if self.phase == "preparing":
            gaps = [] if self.sim else self.rig.missing()
            if not self.policy.ready:
                gaps.append("Instant Policy")
            if gaps:
                self.message = "Waiting for " + ", ".join(gaps) + "."
                if age > 60:
                    raise ValueError(self.message)
            elif age >= 1.5:
                if self.hand:
                    self.set(
                        "ready",
                        "Support the arm before releasing all six motors. During recording, the arrow keys power only the gripper.",
                        "",
                    )
                    return
                action = "recenter" if self.use_mounts else "calibrate"
                if self.rig and (not self.use_mounts or not self.rig.ranges_saved):
                    self.set(
                        "ready",
                        f"Click once to {action} and learn four ranges. Return to forward after the last pose to align and follow.",
                    )
                    return
                self.set(
                    "ready",
                    f"Click once to {action}. The arm will align and follow after the countdown.",
                    "Clear the workspace. The robot will follow after calibration. Click once when you’re ready for calibration.",
                )
        elif self.phase == "ready" and (
            not self.policy.ready or (self.rig and self.rig.missing())
        ):
            self.set("preparing", "Rechecking devices.")
        elif self.phase == "capture":
            self.tick_capture(age)
        elif self.phase == "return":
            if age > 30:
                raise ValueError("Return pose timed out. Start setup again.")
            if self.rig.at_reference():
                self.countdown()
        elif self.phase == "countdown":
            self.remaining = max(0, 3 - age)
            if self.rig and (not self.rig.centered or not self.rig.at_reference()):
                self.set("return", "Return to pose A and release the joystick.")
            elif age >= 3:
                if self.rig:
                    self.rig.align()
                self.set("aligning", "Aligning the arm. Hold still.")
        elif self.phase == "relaxing":
            if age > 2:
                raise ValueError("Motor release could not be verified.")
            if self.rig.relaxed():
                if self.rig.missing():
                    raise ValueError("Check the objects before hand teaching.")
                self.set(
                    "teaching",
                    "Support the arm. Keep fingers clear of the jaws when using the arrow keys.",
                    "",
                )
                self.last_sample = now - 0.11
                self.last_good = now
        elif self.phase == "aligning":
            if age > 35:
                raise ValueError("Alignment timed out.")
            if (self.sim and age > 0.6) or (self.rig and self.rig.aligned()):
                self.set(
                    "teaching",
                    "Pick up the ring and place it over the peg. Click once to save."
                    if self.ring_take is not None else
                    "Move the block into the tray. Click once when you’re done.",
                )
                self.last_sample = now - 0.11
                self.last_good = now
        elif self.phase == "teaching":
            self.elapsed = round(age, 2)
            if self.hand and not self.rig.relaxed():
                raise ValueError("Motor release could not be verified.")
            if self.rig and not self.hand and not self.rig.aligned():
                raise ValueError("Following stopped. Recheck calibration.")
            if self.ring_take is not None:
                if now - self.last_sample >= 0.097 and self.ring_take.sample(self.rig):
                    self.last_sample = self.last_good = now
                if now - self.last_good > 0.5:
                    raise ValueError("No synchronized camera and arm reading for 0.5 s.")
                if len(self.ring_take.rows) >= MAX_SAMPLES or age >= 120:
                    self.finish()
                return
            if now - self.last_sample >= 0.097:
                obs = (
                    sim.observe(age, self.workspace.height)
                    if self.sim
                    else self.rig.observe(allow_covered=True)
                )
                if self.rig:
                    self.trace_tracking(obs)
                self.record(obs, now)
                if now - self.last_good > 0.5:
                    raise ValueError(observation_gap(self.rig.frame if self.rig else None))
            if (
                len(self.samples) >= MAX_SAMPLES
                or age >= 120
                or (self.sim and age >= sim.END)
            ):
                self.finish()
        elif self.phase == "processing" and self.job and self.job.done():
            self.prediction = self.job.result()
            self.job = None
            self.set("preview", "Prediction ready. Watch the digital twin.")

    def tick_capture(self, age):
        # Range poses are confirmed once the wearer is in position. Allow
        # the button to settle before collecting two seconds of fresh IMUs.
        settle = 0.5 if self.capture_stage in RANGE_PROMPTS else 3.0
        duration = 1.5 if self.sim else settle + 2
        self.remaining = max(0, duration - age)
        if self.rig and age >= settle and not self.collecting:
            self.rig.begin_capture()
            self.collecting = True
        if age >= duration:
            self.finish_capture()

    def countdown(self):
        self.set("countdown", "Hold still. Following starts in three seconds.")

    def stack_pending(self):
        camera = getattr(self.rig, "camera", None)
        picks = getattr(camera, "picks", None)
        pick = picks[0] if isinstance(picks, tuple) and picks else None
        if getattr(pick, "stack_mm", None) is not None:
            return {"riseMm": pick.stack_mm, "issues": ["Waiting for fresh camera measurements."]}
        return None

    def view(self, *, include_preview=True, owner=None):
        rig = self.rig
        f = rig.frame if rig else None
        height = self.workspace.height
        if self.sim:
            scene, block, yaw = sim.scene_at(self.elapsed, height)
            pose, cloud = scene.pose, scene.cloud
            _, _, tray, floor = sim.layout(height)
        else:
            block, tray, yaw = None, None, 0
            pose, cloud = rig.pose, f.cloud if f else None
            floor = self.workspace.z
        return dict(
            scan=self.pad_scan.data if self.pad_scan else idle_scan(rig),
            transferActive=bool(
                owner is not None and self.phase == "transfer" and self.transfer
                and self.transfer.owner is owner
            ),
            transferFeedback=(
                dict(attempt=self.transfer.tries, queries=self.transfer.queries,
                     lift=self.transfer.lift,
                     jawLoad=abs(rig.state["loads"]["gripper"]) if rig and rig.state else None)
                if self.phase=="transfer" and self.transfer else None
            ),
            workspace=asdict(self.workspace),
            modelFit=bool(
                rig
                and rig.online
                and getattr(rig, "encoder", None)
                and rig.encoder.offsets
            ),
            locked=bool(rig and getattr(rig.camera, "fixed", None) is not None),
            lockable=bool(f and getattr(f, "lock_data", None) is not None),
            alternateWorkspace=asdict(self.alternate) if self.alternate else None,
            savedSkill=self.saved(),
            projection=f.projection if f else None,
            floor=floor,
            flatFallback=self.sim and floor != self.workspace.z,
            alignment=f.alignment if f else "",
            planeRms=f.rms if f else None,
            viewAngle=f.angle if f else None,
            reach=f.reach if f else None,
            targetIssues=(f.issues or {}) if f else {},
            tracking=f.tracking if f else "",
            trackingQuality=getattr(f, "quality", None),
            stack=getattr(f, "stack", None) or self.stack_pending(),
            ringDemos=list(self.ring_demos.slots.values()),
            ringSlot=self.ring_demos.slot,
            ringCount=len(self.ring_take.rows) if self.ring_take else 0,
            bottle=getattr(f, "bottle", None),
            can=getattr(f, "can", None),
            covered=len(self.covered),
            bridged=self.bridged,
            manualTargets=bool(f and any(f.picks)),
            stableTargets=self.sim or bool(f and f.stable),
            changeable=self.phase in IDLE | {"preparing", "ready"}
            and not self.checking_off
            and not self.voice_state
            and not self.releasing,
            method="hand" if self.hand else "paul",
            handKeys=bool(
                self.hand
                and self.phase == "teaching"
                and self.authorized
                and owner is not None
                and owner is self.hand_owner
            ),
            handGrip=(
                rig.state.get("hand_grip")
                if self.hand
                and rig
                and rig.online
                and isinstance(getattr(rig, "state", None), dict)
                else None
            ),
            jawPowered=bool(
                rig
                and rig.online
                and isinstance(getattr(rig, "state", None), dict)
                and rig.state.get("torque", {}).get("gripper") == 1
            ),
            points=table_points(cloud, self.sim),
            phase=self.phase,
            revision=self.revision,
            message=self.message,
            notice=self.notice,
            mode="simulation" if self.sim else "hardware",
            sound=self.speaker.enabled,
            remaining=round(self.remaining, 1),
            elapsed=self.elapsed,
            samples=len(self.samples),
            pose=pose,
            goal=rig.preview if rig and self.phase == "countdown" else None,
            block=block,
            blockYaw=yaw,
            tray=list(tray) if self.sim else None,
            previewId=self.preview_id
            if self.phase in ("processing", "preview")
            else None,
            queryNumber=self.query_number,
            queryLimit=MAX_QUERIES,
            prediction=self.prediction
            if include_preview and self.phase == "preview"
            else None,
            liveQuery=self.live_query,
            voice=self.voice_state,
            level=self.level,
            transcript=self.transcript,
            gemini=self.cached_key,
            camera=self.sim or bool(f),
            registered=self.sim or bool(f and f.calibrated),
            labels=["Block", "Tray"] if self.sim else (f.labels if f else []),
            cameraError=rig.camera.error if rig else "",
            wearable=self.sim or rig.fresh,
            arm=self.sim or rig.online,
            armStatus=rig.reason if rig else "Simulated SO-101",
            clawInput=(
                rig.state.get("claw_input", "off")
                if rig and rig.online and isinstance(getattr(rig, "state", None), dict)
                else "off"
            ),
            ports=rig.ports if rig else [],
            policy=self.policy.ready,
            policyStatus=self.policy.message,
            calibration=self.capture_stage,
            mounted=bool(rig and rig.model.mounts),
            rangesSaved=bool(rig and getattr(rig, "ranges_saved", False)),
            rangesOnly=self.ranges_only,
            rangeAngles=rig.range_angles
            if rig and isinstance(getattr(rig, "range_angles", None), list)
            else [],
            wearableControls=(
                rig.state.get("controls")
                if rig and rig.online and isinstance(getattr(rig, "state", None), dict)
                else None
            ),
        )

    def close(self):
        self.hold()
        self.voice_cancel.set()
        if self.releasing:
            self.releasing.result(timeout=10)
        if self.save_job and not self.save_job.done():
            self.save_job.exception()
        self.pool.shutdown(wait=False, cancel_futures=False)
        if self.rig:
            self.rig.close()
        self.policy.close()
