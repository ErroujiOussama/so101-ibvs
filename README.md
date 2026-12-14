# so101-ibvs

[![CI](https://github.com/ErroujiOussama/so101-ibvs/actions/workflows/ci.yml/badge.svg)](https://github.com/ErroujiOussama/so101-ibvs/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Image-based visual servoing (IBVS) for the SO-101 arm in ROS 2, with learned feature matching.
Show the arm a view once. Move the objects, move the arm, and it drives its wrist camera back to
the same view, using only the camera and the joint encoders. No markers, CAD model or depth sensor.

![The arm recovers a taught view after the objects were moved](docs/media/ibvs.gif)

*Gazebo at real-time speed. Right: the wrist camera with live matches, and the feature error.*

> **Simulation only.** Every result here comes from Gazebo. The controller has not been run on a
> physical SO-101 yet. See [Limitations](#limitations).

## Results

A trial succeeds when the camera ends within 2 mm and 0.5° of the taught view, measured against
simulator ground truth that the controller never sees. Objects are displaced and the arm starts
from a random pose in every trial.

| Test | Condition | Success | Position error, median [max] |
|---|---|---|---|
| **Objects moved** | **this controller** | **20/20** | **0.02 [0.10] mm** |
| | classical IBVS | 20/20 | 0.08 [0.68] mm |
| | replay of the taught joint angles, no camera | 0/20 | 66 [92] mm |
| **20 % wrong matches** | **this controller** | **10/10** | **0.02 [0.07] mm** |
| | same, plain least squares | 0/10 | 30 [49] mm |
| **40 % wrong matches** | **this controller** | **10/10** | **0.07 [0.88] mm** |
| | same, plain least squares | 0/10 | 76 [87] mm |
| **Assumed depth 3× too small** | **this controller** | **10/10** | **0.01 [0.04] mm** |
| | same, depth kept fixed | 7/10 | 1.32 [3.13] mm |
| **Assumed depth 3× too large** | **this controller** | **9/10** | **0.05 [2.04] mm** |
| | same, depth kept fixed | 10/10 | 0.07 [0.14] mm |
| **Camera mount off by 15°** | **this controller** | **20/20** | **0.03 [0.08] mm** |
| **Focal length off by −20 % / +25 %** | **this controller** | **40/40** | **0.02 [0.13] mm** |

Classical IBVS here means a constant interaction matrix, a guessed depth, a fixed gain and plain least squares.

![Benchmark](docs/figures/benchmark.png)

**Where the robust part matters.** With clean matches, classical IBVS also solves every trial; this
controller is only more precise. The difference appears when matches are wrong:

![Robust and plain least squares with 20 % wrong matches](docs/media/outliers.gif)

![Robustness](docs/figures/robustness.png)

<details>
<summary><b>One trial in detail</b></summary>

![Convergence](docs/figures/convergence.png)
![Filmstrip](docs/figures/filmstrip.png)

</details>

<details>
<summary><b>Moving objects</b></summary>

The objects swing about the base while the arm follows ([video](docs/media/tracking.mp4)). Estimating
the target's motion and feeding it forward cuts the lag, but does not remove it. The final error in
the 8 s case is still about 7.5 mm, which does not meet the success threshold.

![Tracking](docs/figures/tracking.png)

</details>

<details>
<summary><b>Matching front-ends</b></summary>

All four work on these well-textured objects. ORB is the fastest and the least precise.
Latency was measured on an RTX 3060 Laptop GPU shared with Gazebo.

![Front-ends](docs/figures/frontends.png)

</details>

Raw numbers are in [`results/`](results); print them as tables with `python3 analysis/summarize.py results`.

## How it works

![System](docs/figures/system.png)

1. **Match.** ALIKED keypoints in the live image are matched to the taught image with LightGlue,
   then checked with MAGSAC++ epipolar geometry.
2. **Estimate depth.** Encoders give the camera motion, so each track can be triangulated. One scene
   depth is estimated and single points may deviate from it only a little. Independent point depths
   can absorb the last few pixels of error as fake 3D structure and stall the arm short of the goal.
3. **Reject bad matches.** An M-estimator (Tukey weights, MAD scale) fits the camera motion and gives
   low weight to matches that disagree with it.
4. **Control.** Joint velocities come from the weighted, damped least-squares solution of

   $$\dot{\mathbf q} = -\lambda(\lVert\mathbf e\rVert)\,(\mathbf W\,\mathbf L\,\mathbf J)^{+}\,\mathbf W\,(\mathbf s-\mathbf s^*)$$

   where $\mathbf L$ is the mean of the current and desired interaction matrices, $\mathbf J$ the
   camera Jacobian and $\lambda$ an adaptive gain. Joints at a limit are removed and the rest re-solved.

The control core in [`so101_ibvs/core`](src/so101_ibvs/so101_ibvs/core) is plain NumPy with no ROS
dependency, and is tested against finite differences and a synthetic closed loop.

## Install

Tested on Ubuntu 24.04 (WSL 2), ROS 2 Jazzy, Gazebo Harmonic and an NVIDIA GPU with 6 GB.

```bash
git clone https://github.com/ErroujiOussama/so101-ibvs.git && cd so101-ibvs
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -r -y

python3 -m venv --system-site-packages .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m colcon build          # from the venv, so the nodes use its Python
source install/setup.bash
```

Network weights are downloaded on first use.

## Run

```bash
ros2 launch so101_bringup simulation.launch.py      # Gazebo, arm, controllers
ros2 launch so101_ibvs ibvs.launch.py               # matcher, controller, RViz
```

Then teach a view, disturb the arm and let it recover:

```bash
move() { ros2 topic pub --once /arm_position_controller/commands std_msgs/msg/Float64MultiArray "{data: [$1]}"; }

move "0.0, -0.5, 0.6, 0.8, 0.0"                                  # goal view
ros2 service call /ibvs/set_reference std_srvs/srv/Trigger       # teach it
move "0.2, -0.6, 0.7, 0.7, 0.2"                                  # go somewhere else
ros2 service call /ibvs/enable std_srvs/srv/SetBool "{data: true}"
```

![RViz](docs/media/rviz.png)

Choose a matcher with `frontend:=aliked_lightglue`, `superpoint_lightglue`, `superpoint_superglue`,
`sift` or `orb`. SuperGlue is not included: clone
[the original repository](https://github.com/magicleap/SuperGluePretrainedNetwork) and set
`SUPERGLUE_PATH` to it. SuperPoint and SuperGlue weights are licensed for noncommercial research only.

## Reproduce the experiments

```bash
ros2 launch so101_bringup simulation.launch.py gui:=false
ros2 launch so101_ibvs ibvs.launch.py rviz:=false
python3 experiments/run_trials.py experiments/suites/main.yaml --out results
python3 analysis/make_figures.py --bags results/bags
```

Each trial is written to its own rosbag. Trials are seeded, so conditions in a suite share the same
starts. Gazebo's memory use grows during long runs; restart it between suites.

## Layout

| Path | Contents |
|---|---|
| `src/so101_ibvs` | control core, matcher, servo and visualisation nodes, tests |
| `src/so101_ibvs_interfaces` | messages |
| `src/so101_bringup` | Gazebo world, controllers, launch files |
| `src/so101_description` | SO-101 model with wrist camera |
| `experiments`, `analysis` | benchmark suites; figures, videos and tables from rosbags |

## Limitations

- **No hardware results.** Simulated joints follow commands exactly. A real SO-101 has backlash,
  friction and servo deadband, so expect larger errors than the ones above.
- **Easy visual conditions.** One set of textured objects under fixed light, without occlusion or clutter.
- **Local method.** Starts were drawn so that enough of the taught view is visible. If it is not, there
  is nothing to match.
- **Five joints.** The arm cannot follow every object motion. After sideways shifts it cannot reproduce,
  it settles at a compromise (median 13.5 mm off, 0/10 within threshold).
- **Moving objects.** Depth from motion assumes static objects and is switched off in the tracking tests.
- **It moves the camera, not the objects.** Grasping is not implemented, and there is no collision checking.

## References

- F. Chaumette, S. Hutchinson. *Visual servo control, Part I: Basic approaches.* IEEE RAM, 2006.
- E. Malis. *Improving vision-based control using efficient second-order minimization techniques.* ICRA, 2004.
- A. I. Comport, E. Marchand, F. Chaumette. *Statistically robust 2-D visual servoing.* IEEE T-RO 22(2), 2006. [doi](https://doi.org/10.1109/TRO.2006.870666)
- A. De Luca, G. Oriolo, P. Robuffo Giordano. *Feature depth observation for image-based visual servoing.* IJRR, 2008. [doi](https://doi.org/10.1177/0278364908096706)
- P. Lindenberger, P.-E. Sarlin, M. Pollefeys. *LightGlue: Local feature matching at light speed.* ICCV, 2023. [arXiv](https://arxiv.org/abs/2306.13643)
- X. Zhao et al. *ALIKED: A lighter keypoint and descriptor extraction network via deformable transformation.* IEEE TIM, 2023. [arXiv](https://arxiv.org/abs/2304.03608)
- P.-E. Sarlin et al. *SuperGlue: Learning feature matching with graph neural networks.* CVPR, 2020. [arXiv](https://arxiv.org/abs/1911.11763)

## License

Apache-2.0. The arm model comes from [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100); see [NOTICE](NOTICE).
