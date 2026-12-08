"""Minimal driver for Feetech STS-series serial bus servos (STS3215), e.g. through the
Waveshare "Bus Servo Adapter (A)" plugged into the Pi by USB.

Protocol: 0xFF 0xFF ID LEN INSTR PARAMS... CHECKSUM, little-endian 16-bit registers, 1 Mbaud
by default. Positions are 0..4095 for one turn (0.088 deg per count).
"""
import struct, threading, time

PING, READ, WRITE, SYNC_WRITE = 0x01, 0x02, 0x03, 0x83
# STS control table (subset)
ID_ADDR, MIN_LIM, MAX_LIM, OFS = 5, 9, 11, 31
TORQUE_EN, ACC, GOAL_POS, GOAL_TIME, GOAL_SPEED, TORQUE_LIMIT = 40, 41, 42, 44, 46, 48
LOCK = 55
PRESENT_POS, PRESENT_SPEED, PRESENT_LOAD, PRESENT_VOLT, PRESENT_TEMP, MOVING, PRESENT_CURRENT = 56, 58, 60, 62, 63, 66, 69

class STSError(IOError):
    pass

def _signed(v, bit=15):
    return -(v & ~(1 << bit)) if v & (1 << bit) else v

class STSBus:
    def __init__(self, port="/dev/ttyACM0", baud=1_000_000, timeout=0.02):
        import serial
        self.ser = serial.Serial(port, baud, timeout=timeout)
        self.lock = threading.Lock()

    # ---------------------------------------------------------------- framing
    def _tx(self, sid, instr, params=b""):
        body = bytes([sid, len(params) + 2, instr]) + bytes(params)
        pkt = b"\xff\xff" + body + bytes([(~sum(body)) & 0xFF])
        self.ser.reset_input_buffer()
        self.ser.write(pkt)

    def _rx(self, sid):
        hdr = self.ser.read(4)
        if len(hdr) < 4 or hdr[0] != 0xFF or hdr[1] != 0xFF or hdr[2] != sid:
            raise STSError(f"servo {sid}: no/garbled reply")
        rest = self.ser.read(hdr[3])
        if len(rest) < hdr[3]:
            raise STSError(f"servo {sid}: short reply")
        err, data, chk = rest[0], rest[1:-1], rest[-1]
        if (~(sid + hdr[3] + err + sum(data))) & 0xFF != chk:
            raise STSError(f"servo {sid}: bad checksum")
        if err & 0x20:
            raise STSError(f"servo {sid}: overload")
        if err & 0x04:
            raise STSError(f"servo {sid}: overheated")
        return data

    def ping(self, sid):
        with self.lock:
            self._tx(sid, PING)
            try:
                self._rx(sid); return True
            except STSError:
                return False

    def write(self, sid, addr, data):
        with self.lock:
            self._tx(sid, WRITE, bytes([addr]) + bytes(data))
            self._rx(sid)

    def read(self, sid, addr, n):
        with self.lock:
            self._tx(sid, READ, bytes([addr, n]))
            return self._rx(sid)

    def write8(self, sid, addr, v):
        self.write(sid, addr, [v & 0xFF])

    def write16(self, sid, addr, v):
        self.write(sid, addr, struct.pack("<H", v & 0xFFFF))

    def read16(self, sid, addr):
        return struct.unpack("<H", self.read(sid, addr, 2))[0]

    # ---------------------------------------------------------------- high level
    def torque(self, sid, on):
        self.write8(sid, TORQUE_EN, 1 if on else 0)

    def position(self, sid):
        return self.read16(sid, PRESENT_POS)

    def load(self, sid):
        """Present load, -1000..1000 (0.1 % of max torque); sign = direction."""
        return _signed(self.read16(sid, PRESENT_LOAD), 10)

    def telemetry(self, sid):
        d = self.read(sid, PRESENT_POS, 15)
        pos, spd, load = struct.unpack("<HHH", d[:6])
        return {"pos": pos, "speed": _signed(spd), "load": _signed(load, 10), "volt": d[6] / 10,
                "temp": d[7], "moving": d[10], "current_ma": round(struct.unpack("<H", d[13:15])[0] * 6.5)}

    def sync_goal(self, goals, speed=0, acc=0):
        """goals: {id: position 0..4095}. One packet moves every servo together."""
        params = bytearray([GOAL_POS, 6])
        for sid, pos in goals.items():
            params += bytes([sid]) + struct.pack("<HHH", int(pos) & 0xFFFF, 0, speed)
        with self.lock:
            self._tx(0xFE, SYNC_WRITE, params)        # broadcast: no reply

    def set_torque_limit(self, sid, permille):
        self.write16(sid, TORQUE_LIMIT, max(0, min(1000, int(permille))))

    def set_acc(self, sid, acc):
        self.write8(sid, ACC, max(0, min(254, int(acc))))

    def change_id(self, old, new):
        self.write8(old, LOCK, 0)
        self.write8(old, ID_ADDR, new)
        time.sleep(0.05)
        self.write8(new, LOCK, 1)

    def close(self):
        self.ser.close()
