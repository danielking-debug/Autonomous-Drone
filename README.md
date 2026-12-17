# Automou

**An AI-powered autonomous drone navigation project.**

Automou is an autonomous drone development project focused on building a simulation-first aerial robotics system capable of understanding its environment, planning navigation paths, and executing missions while avoiding obstacles.

The project follows a staged development approach, beginning with software-in-the-loop (SITL) simulation and progressing toward more advanced autonomy, hardware-in-the-loop testing, and eventually physical flight.

## Project Objectives

- Develop programmatic drone control and autonomous navigation.
- Implement waypoint-based mission execution.
- Integrate computer vision for environmental perception.
- Develop obstacle detection and avoidance capabilities.
- Build a modular architecture that can eventually support onboard computing.
- Validate flight behaviour in simulation before introducing physical hardware.

## Current Development Status

Automou is currently in its simulation, flight-control, and environmental-perception development phase.

| Milestone | Description | Status |
|---|---|---|
| M1 | Simulation environment and development setup | Completed |
| M2 | Programmatic flight using MAVSDK | Completed |
| M3 | Single and multiple waypoint navigation | Completed |
| M4 | Mission execution and flight safety supervision | Completed |
| M5 | Camera integration and environmental perception | Completed |
| M5 | Camera integration and environmental perception | Completed |
| M6 | Obstacle avoidance and integrated autonomy | In progress |
| M7 | Hardware-in-the-loop testing | Planned |
| M8 | Physical drone integration | Future work |

## Technology Stack

| Component | Technology |
|---|---|
| Flight controller software | PX4 Autopilot |
| Drone communication | MAVSDK |
| Programming language | Python |
| Computer vision | OpenCV |
| Flight simulation | Gazebo Sim |
| Robotics middleware | ROS 2 |
| Ground control | QGroundControl |
| Development environment | Ubuntu Linux |

## Project Architecture

```text
Autonomous-Drone/
│
├── camera/
│   ├── frame_buffer.py
│   ├── gazebo_subscriber.py
│   └── perception_worker.py
│
├── controllers/
│   ├── arm_test.py
│   ├── connection_loss_test.py
│   ├── connection_test.py
│   ├── local_position_test.py
│   ├── multi_waypoint_test.py
│   ├── takeoff_test.py
│   ├── telemetry.py
│   └── waypoint_test.py
│
├── navigation/
│   └── coordinates.py
│
├── perception/
│   ├── detection.py
│   ├── geometry.py
│   ├── models.py
│   ├── pipeline.py
│   └── segmentation.py
│
├── tests/
│   ├── test_camera.py
│   ├── test_frame_buffer.py
│   └── test_perception.py
│
├── docs/
│   └── M5.5_Perception_Robustness_Report.md
│
├── experiments/
│   ├── M2_programmatic_flight_test_2026-11-21.md
│   ├── M3_multi_waypoint_test_2026-11-22.md
│   ├── M3_waypoint_test_2_2026-11-22.md
│   └── camera/
│       └── results/
│           └── robustness/
│
├── LICENSE
└── README.md
```

PX4 Autopilot is maintained separately under the local `firmware/` directory and is not currently included in the Git repository.

The architecture separates flight control, navigation, camera acquisition, and perception to support independent development and future integration.

## Completed Experiments

### M2: Programmatic Flight

Successfully demonstrated programmatic drone control through MAVSDK.

Validated capabilities:

- PX4 connection and telemetry.
- Vehicle arming and disarming.
- Programmatic takeoff.
- Hovering.
- Landing.

Report: `experiments/M2_programmatic_flight_test_2026-11-21.md`

### M3: Waypoint Navigation

Successfully implemented and tested local NED waypoint navigation.

The multi-waypoint experiment demonstrated:

- Automated takeoff.
- Navigation to a northern waypoint.
- Navigation to a second waypoint northeast of the starting position.
- Return to the starting horizontal position.
- Landing and disarming.
- Restoration of the PX4 Hold navigation mode.

The mission was executed through a single Offboard control session.

Report: `experiments/M3_multi_waypoint_test_2026-11-22.md`

Additional report: `experiments/M3_waypoint_test_2_2026-11-22.md`

**Note:** These results were obtained in simulation. They do not establish physical flight readiness.

### M4: Mission Execution and Safety Supervision

Successfully implemented and validated multi-waypoint mission execution with flight safety supervision.

Validated capabilities:

- Mission validation and execution.
- Local NED waypoint navigation.
- Automated takeoff and landing.
- Waypoint arrival and stability checks.
- Mission cancellation and failure handling.
- Connection-loss detection and recovery handling.
- Post-flight safety cleanup.

The mission execution milestone was validated through PX4 SITL, including a three-waypoint navigation route.

A separate connection-loss fault-injection experiment verified the system's handling of a lost communication link during simulation.

**Note:** These results demonstrate simulation-level mission execution and fault handling, not physical flight readiness.

### M5: Camera Integration and Environmental Perception

Successfully integrated the Gazebo camera sensor with Automou's perception pipeline.

The milestone introduced a camera acquisition and processing architecture consisting of:

- Gazebo camera subscription.
- Image frame acquisition and validation.
- Frame buffering.
- Background perception processing.
- HSV colour segmentation.
- Contour-based object detection.
- Object geometry and bounding-box extraction.
- Horizontal and vertical bearing estimation.
- Supported distance estimation.
- Rejection of distance estimates for truncated detections.

The live Gazebo camera integration was validated using the simulated X500 camera environment.

The perception pipeline successfully detected coloured objects in camera frames and processed them through the camera subscriber and perception worker.

Additional robustness experiments evaluated:

- Image noise.
- Motion blur.
- Image sharpness.
- Lighting variations.
- Partial occlusion.
- Edge occlusion.
- False-positive behaviour.

The experiments established useful performance baselines and identified limitations under degraded image conditions.

Documentation: `docs/M5.5_Perception_Robustness_Report.md`

**Important:** M5 establishes camera acquisition and visual perception. It does not yet implement autonomous obstacle avoidance or demonstrate that detected objects can be safely avoided during flight.

## Development Environment

The project has been developed and tested with:

- Ubuntu 26.04.1 LTS
- Python 3.14.4
- PX4 Autopilot v1.17.0
- MAVSDK 4.2.1
- Gazebo Sim 10.5.0
- ROS 2 Lyrical
- OpenCV
- QGroundControl

Versions may change as development progresses.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/danielking-debug/Autonomous-Drone.git
cd Autonomous-Drone
```

### 2. Set up the Python environment

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install MAVSDK:

```bash
pip install mavsdk
```

Install the additional Python dependencies required by the camera and perception components according to the project's dependency requirements.

### 3. Set up PX4 SITL

PX4 Autopilot must be installed separately because its source code is not included in this repository.

Place the PX4 source under:

```text
firmware/PX4-Autopilot/
```

Configure the PX4 development environment and install the required Gazebo integration dependencies according to the official PX4 documentation.

### 4. Start the simulation

From the PX4 source directory:

```bash
cd firmware/PX4-Autopilot
make px4_sitl gz_x500
```

### 5. Run an Automou controller

From the Automou project root, activate the Python environment and run a controller.

For example:

```bash
python3 controllers/connection_test.py
```

Other available controllers include the takeoff, telemetry, waypoint, and multi-waypoint experiments.

## Safety and Development Philosophy

Automou follows a simulation-first development philosophy.

The intended progression is:

1. Software-in-the-loop simulation.
2. Autonomous navigation and perception development.
3. Integrated obstacle detection and avoidance.
4. Hardware-in-the-loop validation.
5. Physical hardware integration.
6. Controlled real-world testing.

Flight-critical stabilization and low-level control remain the responsibility of the flight controller. Automou focuses on higher-level autonomy, perception, navigation, and mission execution.

No physical flight capability is claimed at the current development stage.

## Future Development

Planned areas of development include:

- Visual obstacle detection and tracking.
- Obstacle avoidance and navigation integration.
- Real-time perception-driven navigation.
- Sensor integration and sensor fusion.
- Improved environmental understanding.
- Mission monitoring and recovery.
- Onboard AI deployment.
- Hardware-in-the-loop validation.
- Physical drone integration.

## License

This project is distributed under the license included in this repository.
