"""Evin's face: two expressive eyes on a 128x64 SSD1306 OLED.

The same `Face.state()` dict drives the OLED, the dashboard's SVG face and the eyes on the
in-browser sim, so all three always show the same mood.

Moods: idle (blinks, glances around), happy (^ ^), focus (narrowed, used while grasping),
look (eyes follow a target), surprised, sleepy, sad (something failed), love (heart eyes).
"""
import math, random, threading, time

MOODS = ("idle", "happy", "focus", "surprised", "sleepy", "sad", "love")

class Face:
    def __init__(self, oled=None):
        self.oled = oled                  # SSD1306 instance or None (sim / no display)
        self.mood = "idle"
        self.look = [0.0, 0.0]            # -1..1 horizontal, vertical
        self.blink = 0.0                  # 0 open .. 1 closed
        self._until = 0.0
        self._next_blink = time.time() + 2
        self._next_glance = time.time() + 3
        self._run = False

    def set(self, mood, seconds=None, look=None):
        if mood in MOODS:
            self.mood = mood
            self._until = time.time() + seconds if seconds else 0.0
        if look is not None:
            self.look = [max(-1, min(1, look[0])), max(-1, min(1, look[1]))]

    def state(self):
        return {"mood": self.mood, "look": [round(v, 2) for v in self.look], "blink": round(self.blink, 2)}

    def _tick(self):
        now = time.time()
        if self._until and now > self._until:
            self.mood, self._until = "idle", 0.0
        # blinking: quick close/open every 2-6 s
        if now > self._next_blink:
            phase = (now - self._next_blink) / 0.18
            self.blink = math.sin(min(phase, 1) * math.pi)
            if phase >= 1:
                self.blink = 0.0
                self._next_blink = now + random.uniform(2, 6)
        if self.mood == "idle" and now > self._next_glance:
            self.look = [random.uniform(-0.7, 0.7), random.uniform(-0.4, 0.4)]
            self._next_glance = now + random.uniform(1.5, 4)

    def start(self, fps=15):
        self._run = True
        def loop():
            while self._run:
                self._tick()
                if self.oled:
                    try:
                        self.oled.show(render(self.state()))
                    except OSError:
                        pass
                time.sleep(1 / fps)
        threading.Thread(target=loop, daemon=True).start()

    def stop(self):
        self._run = False

def render(st, w=128, h=64):
    """Draw the eyes into a 1-bit PIL image."""
    from PIL import Image, ImageDraw
    img = Image.new("1", (w, h), 0)
    d = ImageDraw.Draw(img)
    mood, (lx, ly), blink = st["mood"], st["look"], st["blink"]
    for side in (-1, 1):                       # big eyes: they fill the OLED behind Evin's face window
        cx, cy = w / 2 + side * 30 + lx * 8, h / 2 + ly * 6
        ew, eh = 38, 44 * (1 - 0.9 * blink)
        if mood == "happy":
            d.arc([cx - 19, cy - 8, cx + 19, cy + 26], 200, 340, fill=1, width=6)
        elif mood == "love":
            r = 10
            d.ellipse([cx - 2 * r, cy - r - 5, cx, cy + r - 5], fill=1)
            d.ellipse([cx, cy - r - 5, cx + 2 * r, cy + r - 5], fill=1)
            d.polygon([(cx - 2 * r + 1, cy), (cx + 2 * r - 1, cy), (cx, cy + 2 * r + 2)], fill=1)
        elif mood == "sleepy":
            d.rounded_rectangle([cx - 19, cy + 2, cx + 19, cy + 8], 3, fill=1)
        else:
            if mood == "focus":
                eh *= 0.5
            if mood == "surprised":
                ew, eh = 42, 50 * (1 - 0.9 * blink)
            d.rounded_rectangle([cx - ew / 2, cy - eh / 2, cx + ew / 2, cy + eh / 2], min(14, eh / 2), fill=1)
            if mood == "sad":                      # droopy lid
                d.polygon([(cx - ew / 2 - 1, cy - eh / 2 - 1), (cx + ew / 2 + 1, cy - eh / 2 - 1),
                           (cx + ew / 2 + 1 if side < 0 else cx - ew / 2 - 1, cy)], fill=0)
            elif blink < 0.5 and mood != "focus":  # sparkle
                d.ellipse([cx + 5, cy - eh / 2 + 6, cx + 13, cy - eh / 2 + 14], fill=0)
    return img

class SSD1306:
    """Tiny SSD1306 128x64 I2C driver (address 0x3C)."""
    def __init__(self, bus=1, address=0x3C):
        from smbus2 import SMBus
        self.bus, self.addr = SMBus(bus), address
        for c in (0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40, 0x8D, 0x14, 0x20, 0x00, 0xA1, 0xC8,
                  0xDA, 0x12, 0x81, 0xCF, 0xD9, 0xF1, 0xDB, 0x40, 0xA4, 0xA6, 0xAF):
            self.bus.write_byte_data(self.addr, 0x00, c)

    def show(self, img):
        px = img.load()
        buf = bytearray(1024)
        for page in range(8):
            for x in range(128):
                b = 0
                for bit in range(8):
                    if px[x, page * 8 + bit]:
                        b |= 1 << bit
                buf[page * 128 + x] = b
        for c in (0x21, 0, 127, 0x22, 0, 7):
            self.bus.write_byte_data(self.addr, 0x00, c)
        for i in range(0, 1024, 32):
            self.bus.write_i2c_block_data(self.addr, 0x40, list(buf[i:i + 32]))


class SH1106(SSD1306):
    """Most 1.3" 128x64 I2C OLEDs use the SH1106: same commands, but page
    addressing only and its 132-column RAM starts 2 columns early."""
    def __init__(self, bus=1, address=0x3C):
        from smbus2 import SMBus
        self.bus, self.addr = SMBus(bus), address
        for c in (0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40, 0xAD, 0x8B, 0xA1, 0xC8,
                  0xDA, 0x12, 0x81, 0xCF, 0xD9, 0x22, 0xDB, 0x35, 0xA4, 0xA6, 0xAF):
            self.bus.write_byte_data(self.addr, 0x00, c)

    def show(self, img):
        px = img.load()
        for page in range(8):
            row = [sum(1 << bit for bit in range(8) if px[x, page * 8 + bit]) for x in range(128)]
            for c in (0xB0 + page, 0x02, 0x10):
                self.bus.write_byte_data(self.addr, 0x00, c)
            for i in range(0, 128, 32):
                self.bus.write_i2c_block_data(self.addr, 0x40, row[i:i + 32])

def open_oled(cfg):
    """The OLED named in config ("sh1106" for the 1.3" face, "ssd1306" for 0.96" modules)."""
    cls = SH1106 if cfg.get("driver", "ssd1306") == "sh1106" else SSD1306
    return cls(address=cfg["i2c_address"])
