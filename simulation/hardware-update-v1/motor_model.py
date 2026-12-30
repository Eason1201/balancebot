"""Approximate 6 V JGA25-370 170 RPM geared DC motor + DRV8833 model.

Reference (NOT unit-certified) 170 RPM motor: 3.3 kgf.cm stall torque,
2.6 A stall current. Actual purchased motor may differ. Power stage caps
current to a conservative estimated 1.3 A per channel. This is a torque
curve approximation, not an electrical / thermal / PWM-switching simulation.
"""
import math


class DCMotor:
    def __init__(self, nominal_voltage=6.0, no_load_rpm=170.0,
                 stall_torque_kgcm=3.3, stall_current=2.6,
                 driver_current_limit=1.3, battery_voltage=7.4):
        self.nominal_voltage = nominal_voltage
        self.no_load_speed = no_load_rpm * (2.0 * math.pi / 60.0)
        self.stall_torque = stall_torque_kgcm * 0.0980665
        self.stall_current = stall_current
        self.driver_current_limit = driver_current_limit
        self.battery_voltage = battery_voltage

    @property
    def torque_limit(self):
        # Estimated motor torque at driver-limited current (includes motor's
        # zero-load current only approximately; calibrate from measurements).
        return self.stall_torque * min(1.0, self.driver_current_limit / self.stall_current)

    def calculate_torque(self, action, omega):
        """Return gearbox output torque (N.m) from signed action and shaft rad/s.

        action=1 means max permitted nominal 6 V at the motor, NOT 100%
        battery duty. Firmware must cap PWM by 6 V / actual battery voltage.
        At action=0 model assumes active braking, not freewheel/coast.
        """
        u = max(-1.0, min(1.0, float(action)))
        voltage = u * min(self.nominal_voltage, self.battery_voltage)
        torque = self.stall_torque * (
            voltage / self.nominal_voltage - float(omega) / self.no_load_speed
        )
        return max(-self.torque_limit, min(self.torque_limit, torque))
