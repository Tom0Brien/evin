"""Optional: tell the software when the case's E-STOP is pressed.

The E-STOP itself cuts the servos' 12 V in hardware, so this is not what makes Evin safe: it only lets the
Pi stop the running skill, disarm the watchers and refuse new moves until the button is released (and
then re-enable the servos). Wire the E-stop's NO contact between a GPIO and GND, then set
config["estop"]["gpio"] (BCM number, e.g. 17).
"""
import threading, time


class EStop:
    def __init__(self, robot, brain, cfg):
        self.r, self.brain, self.pressed = robot, brain, False
        pin = (cfg.get("estop") or {}).get("gpio")
        self.button = None
        if pin is None:
            return
        try:
            from gpiozero import Button
            self.button = Button(pin, pull_up=True, bounce_time=0.05)   # NO contact closes to GND when pressed
        except Exception as e:
            brain.log(f"E-STOP input on GPIO {pin} unavailable ({e}); the hardware cut-off still works", "warn")
            return
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            now = self.button.is_pressed
            if now and not self.pressed:
                self.pressed = True
                self.brain.estopped = True
                self.r.stop_flag.set()
                for w in self.brain.watchers.values():
                    w.disarm()
                self.brain.log("E-STOP pressed: servo power cut, watchers disarmed", "alert")
            elif not now and self.pressed:
                self.pressed = False
                time.sleep(1.0)                       # let the servos boot
                try:
                    if hasattr(self.r, "enable"):
                        self.r.enable()
                    self.brain.log("E-STOP released: servos back on. Press Home before carrying on.", "alert")
                except Exception as e:
                    self.brain.log(f"E-STOP released but the servos didn't answer: {e}", "warn")
                self.brain.estopped = False
            time.sleep(0.05)
