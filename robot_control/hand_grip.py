"""Single-stroke keyboard gripper for a hand-guided, unpowered arm."""

from .joints import BODY


class HandGrip:
    # Raw Present_Load magnitude, independent of wearable grasp control.
    MAX_LOAD = 500
    WATCH_SECONDS = 0.32

    def __init__(self, ticket, generation, limits):
        self.ticket, self.generation = ticket, generation
        self.low, self.high = limits
        if not 0 <= self.low < self.high <= 4095:
            raise ValueError("Invalid hand gripper travel.")
        self.span = self.high - self.low
        self.powered = False
        self.state = "free"
        self.direction = 0
        self.blocked = 0
        self.loaded_since = None
        self.peak = 0

    def verify(self, torque):
        if any(torque.get(n) != 0 for n in BODY):
            raise ValueError("Hand teaching requires all five arm motors off.")
        if torque.get("gripper") != int(self.powered):
            raise ValueError("Unexpected gripper torque during hand teaching.")

    def stop(self, reason, measured):
        self.direction = 0
        self.state = reason
        self.target = measured
        return measured if self.powered else None

    def step(self, action, measured, load, dt, now):
        """Return one bounded position or None. No background grasp regulation."""
        if not self.powered and action not in ("open", "close"):
            # A manually guided jaw can cross an encoder endpoint. The saved
            # range is required before a motor command, not for passive capture.
            self.loaded_since = None
            return None
        if not self.low <= measured <= self.high:
            raise ValueError("Hand gripper outside its saved range.")
        effort = abs(load)
        if effort >= self.MAX_LOAD:
            self.peak = max(self.peak, effort)
            if self.loaded_since is None:
                self.loaded_since = now
                self.blocked = self.direction or self.blocked or (
                    1 if self.state == "open" or action == "open" else -1
                )
                return self.stop("limited", measured)
            return None
        self.loaded_since = None
        if action == "cancel":
            return self.stop("paused", measured) if self.direction else None
        if action in ("open", "close"):
            direction = 1 if action == "open" else -1
            if direction == self.direction or direction == self.blocked:
                return None
            self.blocked = 0
            self.peak = effort
            self.state = "opening" if direction > 0 else "closing"
            self.direction = direction
            self.started = self.progress_at = now
            self.best = self.target = measured
        if not self.direction:
            return None

        self.peak = max(self.peak, effort)
        end = self.high if self.direction > 0 else self.low
        if abs(end - measured) <= max(3, 0.004 * self.span):
            return self.stop("open" if self.direction > 0 else "closed", measured)
        if self.direction * (measured - self.best) > 3:
            self.best, self.progress_at = measured, now
        if now - self.progress_at > 0.35 or now - self.started > 3:
            self.blocked = self.direction
            return self.stop("stalled", measured)
        # Bound outstanding motion even if the computer or serial link stalls.
        step = self.span * 0.85 * min(max(dt, 0), 0.03)
        lead = self.span * 0.015
        advance = self.direction * (self.target - measured) + step
        self.target = measured + self.direction * min(lead, max(0, advance))
        self.target = min(self.high, max(self.low, self.target))
        return self.target

    def sustained_overload(self, now):
        return (
            self.powered
            and self.loaded_since is not None
            and now - self.loaded_since >= 0.12
        )

    def status(self, load):
        return {
            "state": self.state,
            "powered": self.powered,
            "load": abs(load),
            "peak": self.peak,
            "limit": self.MAX_LOAD,
        }
