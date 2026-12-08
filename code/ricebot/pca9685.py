"""Minimal PCA9685 driver over I2C (smbus2). Works on every Pi model incl. Pi 5.

Wiring (Pi header -> PCA9685): pin1 3V3 -> VCC, pin6 GND -> GND, pin3 SDA -> SDA, pin5 SCL -> SCL.
Servo power comes from the 5 V 4 A supply into the PCA9685 V+ screw terminal - never from the Pi.
"""
import time

MODE1, MODE2, PRESCALE, LED0_ON_L = 0x00, 0x01, 0xFE, 0x06

class PCA9685:
    def __init__(self, bus=1, address=0x40, freq_hz=50, osc_hz=25_000_000):
        from smbus2 import SMBus
        self.bus = SMBus(bus)
        self.addr = address
        self.freq = freq_hz
        self.osc = osc_hz
        self._w(MODE1, 0x00)
        self._w(MODE2, 0x04)          # totem-pole outputs
        self.set_freq(freq_hz)

    def _w(self, reg, val):
        self.bus.write_byte_data(self.addr, reg, val & 0xFF)

    def set_freq(self, hz):
        prescale = int(round(self.osc / (4096 * hz))) - 1
        old = self.bus.read_byte_data(self.addr, MODE1)
        self._w(MODE1, (old & 0x7F) | 0x10)   # sleep
        self._w(PRESCALE, prescale)
        self._w(MODE1, old)
        time.sleep(0.005)
        self._w(MODE1, old | 0xA0)            # restart + auto-increment
        self.freq = self.osc / (4096 * (prescale + 1))

    def set_pulse_us(self, channel, us):
        """us=0 turns the output off (servo goes limp)."""
        if us <= 0:
            self.bus.write_i2c_block_data(self.addr, LED0_ON_L + 4 * channel, [0, 0, 0, 0x10])
            return
        ticks = int(round(us * self.freq * 4096 / 1e6))
        ticks = max(0, min(4095, ticks))
        self.bus.write_i2c_block_data(self.addr, LED0_ON_L + 4 * channel, [0, 0, ticks & 0xFF, ticks >> 8])

    def close(self):
        for ch in range(16):
            self.set_pulse_us(ch, 0)
        self.bus.close()
