Sim-to-Real V2 first-pass update (2026-11-10)

Files:
  models/balance_bot.xml -> copy to project models/balance_bot.xml
  balence_env.py -> replace project balence_env.py (back up old files)

Measurements incorporated:
  Total 0.650 kg; wheel radius .0325 m; wheel spacing .170 m;
  whole-robot COM approx 0.040 m above ground (0.0075 m above axle);
  encoder x2 counts approximately 735/wheel revolution;
  DRV8833 motor input nominal 5V regulated; 1kHz PWM, <= 60% tested.

Assumptions still requiring identification:
  wheel masses 0.04 kg each (original guess); rigid chassis = 0.570 kg;
  chassis COM from whole-robot COM assuming wheel COMs coincide with axle;
  inertias from rough bounding box; motor stall torque 0.05Nm, free-speed
  150RPM/100%-equivalent, breakaway deadzone 0.32, driver lag 20ms.
  Do not equate free-wheel mechanical spin-up with torque response time.

Critical: The single-axis motor and observation sign conventions still need
  bench verification. Do NOT run the trained policy on the floor yet.
  Motor response remains provisional and may need re-identification under load.

Basic checks locally:
  python3 -m py_compile balence_env.py
  python3 -c 'import mujoco; m=mujoco.MjModel.from_xml_path("models/balance_bot.xml"); print(m.nq,m.nv,m.nu,sum(m.body_mass))'
  Run your previous gym smoke test, then train/evaluate from scratch and/or
  fine-tune previous PPO using the exact same 5D observation convention.
