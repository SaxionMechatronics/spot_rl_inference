![Spot RL Inference](media/handstand_real.gif)

---

# Spot RL Inference

Real-time deployment runtime for running reinforcement learning policies on the Boston Dynamics
Spot quadruped. It takes ONNX policies exported from
[spot_rl_train](https://github.com/SaxionMechatronics/spot_rl_train) and runs them on the real
robot through the Spot SDK.

The runtime streams robot state from Spot, builds the same observation vector used during
training, runs the policy, and streams joint position commands back to the robot.

## Installation

This project uses [Pixi](https://pixi.sh) to manage its environment. The Boston Dynamics SDK
wheels (v5.1.1) are included in `vendor/`.

1. Install Pixi by following the [installation guide](https://pixi.sh/latest/#installation).

2. Clone this repository:

   ```bash
   git clone git@github.com:SaxionMechatronics/spot_rl_inference.git && cd spot_rl_inference
   ```

3. Install the dependencies:

   ```bash
   pixi install
   ```

4. Convert the training config of the policy you want to deploy. Run the converter and, when
   prompted, enter the path to the `params/` directory of a
   [spot_rl_train](https://github.com/SaxionMechatronics/spot_rl_train) checkpoint (the one
   containing `env.yaml`). It writes an `env_cfg.json` next to `env.yaml`:

   ```bash
   pixi run python spot_rl_runtime/utils/env_convert.py
   # Enter the path to the env.yaml directory
   # /path/to/spot_rl_train/checkpoints/<run>/params
   ```

5. Copy the exported policy and the converted config into `models/`:

   ```bash
   cp /path/to/spot_rl_train/checkpoints/<run>/exported/policy.onnx models/policy.onnx
   cp /path/to/spot_rl_train/checkpoints/<run>/params/env_cfg.json models/env_cfg.json
   ```

## Usage

Before running, set your robot's credentials and IP address in [`pixi.toml`](pixi.toml):

```toml
[activation.env]
BOSDYN_CLIENT_USERNAME="user"
BOSDYN_CLIENT_PASSWORD="PutYourPasswordHere"

[tasks]
doyourthing = "python spot_rl_demo.py 192.168.50.3 --policy_file_path ./models -v"
```

Then start the control loop:

```bash
pixi run doyourthing
```

This connects to Spot, loads the policy from `./models`, and begins streaming commands.

### Run sequence

`doyourthing` loads the handstand policy from `./models` and the landing policy from `./models/land_obstacle`. Spot
powers on, stands and scans for obstacles, then each step waits for **Enter**:

1. Start the handstand policy.
2. Land: the landing policy takes over from the next command on. Make sure the robot is balancing in the handstand
   first.
3. Stand: once the robot has landed and squared up its feet, the policy stream stops and Spot's own stand command takes
   over. Wait at least 3 s after step 2.
4. Sit and power off.

Ctrl-C at any point stops the stream, sits the robot and powers it off. The landing policy takes over within the same
command stream, so it must use the same gains, default joint positions and action scale as the handstand policy; the
runtime refuses to start otherwise. Without `--land_policy_file_path`, the demo runs the handstand policy alone as
before: Enter starts it, Enter stops it.

### Landing policies

| Directory | Inputs | Behaviour |
|---|---|---|
| `models/land_obstacle` | 47 | Avoids the nearest scanned obstacle, then steps its feet back under the hips. Lands almost straight back when there is none. |
| `models/land` | 45 | Ignores obstacles. Always lands behind-left. |

The runtime picks the observation from the policy's input size. The obstacle policy gets the position of the obstacle
nearest to the body, relative to the robot's heading, updated at every step from odometry. The scan itself is taken once,
standing, before the handstand.

It was trained with a single obstacle of 0.30 m radius, up to 0.30 m tall. The demo warns about larger ones in the
scan. Only the nearest obstacle is passed on, so keep at least one side behind the robot clear. The policy only steers
the landing: Spot also moves backwards by 0.6 to 0.8 m while kicking up into the handstand, so keep that area clear too.

## Contact

Kousheek Chakraborty - kousheekc@gmail.com

Project Link: https://github.com/SaxionMechatronics/spot_rl_inference

If you encounter any difficulties, feel free to reach out through the Issues section. If you find any bugs or have improvements to suggest, don't hesitate to make a pull request.

## Citation

If you use this work in your research, please cite:

```bibtex
@inproceedings{chakraborty2026actuator,
  author    = {Chakraborty, Kousheek and Rajendra, Chandan K. and Alharbat, Ayham and Mersha, Abeje Y.},
  title     = {Actuator Dynamics Curricula for Narrow-Viability Tasks in Legged Robot Learning},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2026},
}
```
