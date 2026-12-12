"""Debounced PAUL joystick gestures, reset across board epochs."""

DOUBLE_CLICK_S = 0.35
HOLD_STOP_S = 0.7


class ClickGestures:
    def __init__(self):
        self.reset()

    def reset(self):
        self.epoch = None
        self.raw = self.down = False
        self.changed = self.pressed_at = 0.0
        self.first = None
        self.suppressed = True
        self.long_sent = False
        self.second = False
        self.just_pressed = False

    def held(self, now):
        return (
            self.down and not self.suppressed and now - self.pressed_at >= HOLD_STOP_S
        )

    def update(self, pressed, epoch, now):
        self.just_pressed = False
        if self.epoch != epoch:
            self.reset()
            self.epoch = epoch
            self.raw = self.down = bool(pressed)
            self.changed = self.pressed_at = now
            self.suppressed = bool(pressed)
            return None
        if bool(pressed) != self.raw:
            self.raw, self.changed = bool(pressed), now
        if self.raw != self.down and now - self.changed >= 0.02:
            self.down = self.raw
            if self.down:
                self.pressed_at = now
                self.just_pressed = not self.suppressed
                self.long_sent = False
                self.second = (
                    self.first is not None and now - self.first <= DOUBLE_CLICK_S
                )
            elif self.suppressed or self.long_sent:
                self.suppressed = False
                self.first = None
            elif self.second:
                self.first = None
                return "voice"
            else:
                self.first = now
        if self.held(now) and not self.long_sent:
            self.long_sent = True
            self.first = None
            return "stop"
        if (
            self.first is not None
            and not self.down
            and not self.raw
            and now - self.first > DOUBLE_CLICK_S
        ):
            self.first = None
            return "click"
        return None
