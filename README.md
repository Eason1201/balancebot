# BalanceBot

Two-wheel self-balancing robot prototype exploring reinforcement learning and sim-to-real transfer. The available source snapshots include a MuJoCo / Gymnasium environment, observation functions, disturbance checks and ESP32 bench-test sketches. Physical closed-loop balancing is not claimed.

## Layout

- [simulation/hardware-update-v1](simulation/hardware-update-v1/): source snapshot with motor model and XML.
- [simulation/sim-to-real-v2](simulation/sim-to-real-v2/): updated MuJoCo model and environment; supplied observation function copied alongside it.
- [simulation/archived-environment](simulation/archived-environment/): standalone source uploads and direction/force evaluation scripts; includes the separately archived XML (compatibility has not been runtime-verified); requires matching policy files.
- [firmware](firmware/): archived Arduino/ESP32 actor, serial and motor bench tests. A separate exported actor-weight header is retained for provenance; it is not interchangeable with the serial-test implementation.

## Local setup

Install the dependencies in a fresh Python environment:

```bash
python -m pip install -r requirements.txt
```

Read each simulation snapshot's original notes before running. The original training entry point and matching policy checkpoints are not included in this source-only export. Evaluation scripts require the corresponding saved Stable-Baselines3 model. The archived observations and geometry assumptions differ between snapshots, so do not mix policies or treat the simulator as a calibrated digital twin.

Firmware is prototype bench-test code; see the source and original documentation. Verify the electrical and mechanical setup before energizing hardware. Hardware stability and safety were not validated in this export.
