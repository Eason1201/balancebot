BalanceBot hardware update v1 (2026-10-31)

Confirmed purchases:
- ESP32-S3 N16R8
- 2x JGA25-370 6V 170 RPM Hall AB geared motors (reference gear ratio 35:1)
- 2x 65mm diameter wheels
- MPU6050 GY-521
- DRV8833 dual H-bridge
- 2S 7.4V 2200mAh pack, 5A continuous / 16A peak with protection
- MP1584 fixed 5V buck (for board, subject to proper connector/pin matching)
- frame, posts, wiring

Changed in supplied files:
- XML wheel radius .03 -> .0325 m, wheel center height -> .0325 m
- XML motor mass represented by 88g reference placeholder on each side
- Chassis lumped mass remains an ASSUMPTION, not measured (0.35kg)
- Wheel mass 0.04kg each remains an ASSUMPTION
- Motor voltage-speed and stall torque curve + assumed 1.3A channel cap
- Same Actor observation (5 inputs) and action (one signed input)
- Full roll-angle fall detection in addition to pitch

Reference motor variant specs (NOT independently verified for the exact unit):
170 RPM no-load speed at 6V; stall 3.3kgf.cm; stall current 2.6A;
nominal/rated torque 0.6kgf.cm; motor weight 88g. Actual motor and driver
module vary. Confirm before hardware tests. 2S pack is higher than 6V motor;
cap average motor voltage ~6V (duty <= 6/Vbattery) or use dedicated regulated
motor voltage. Be aware DRV8833 thermal/current ratings may make it unsuitable
for full 2.6A stall duty on each motor. See TI data sheet and module details.

Use:
1. Copy models/balance_bot.xml, motor_model.py, balence_env.py into your
   existing project, keeping existing observation.py, train.py, evaluate.py.
2. Rename old trained model before new training (e.g. balancebot_ideal.zip).
3. python check_env.py
4. python evaluate.py  (OLD policy will likely degrade; expected)
5. python train.py     (train new policy under new actuation)
6. python evaluate.py

NOT YET REALISTIC: encoder angle/count resolution, body/world x estimate,
MPU6050 fusion, gyro bias/noise/delay, motor inductance, PWM switching, gear
backlash, rolling resistance and parameter randomization.
