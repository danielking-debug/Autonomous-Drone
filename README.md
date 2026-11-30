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

Automou is currently in its simulation and flight-control development phase.

| Milestone | Description | Status |
|---|---|---|
| M1 | Simulation environment and development setup | Completed |
| M2 | Programmatic flight using MAVSDK | Completed |
| M3 | Single and multiple waypoint navigation | Completed |
| M4 | Autonomous mission planning | Planned |
| M5 | Computer vision and environmental perception | Planned |
| M6 | Obstacle avoidance and integrated autonomy | Planned |
| M7 | Hardware-in-the-loop testing | Planned |
| M8 | Physical drone integration | Future work |

## Technology Stack

| Component | Technology |
|---|---|
| Flight controller software | PX4 Autopilot |
| Drone communication | MAVSDK |
| Programming language | Python |
| Flight simulation | Gazebo Sim |
| Robotics middleware | ROS 2 |
| Ground control | QGroundControl |
| Development environment | Ubuntu Linux |

## Project Architecture

```text
Autonomous-Drone/
│
├── controllers/
│   ├── arm_test.py
│   ├── connection_test.py
│   ├── local_position_test.py
│   ├── multi_waypoint_test.py
│   ├── takeoff_test.py
│   ├── telemetry.py
│   └── waypoint_test.py
│
├── navigation/       # Navigation algorithms
├── perception/       # Computer vision and perception
├── simulation/       # Simulation development
├── research/         # Technical research
├── docs/             # Project documentation
│
├── experiments/      # Flight test reports
│
├── LICENSE
└── README.md
```

PX4 Autopilot is maintained separately under the local `firmware/` directory and is not currently included in the Git repository.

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

## Development Environment

The project has been developed and tested with:

- Ubuntu 26.04.1 LTS
- Python 3.14.4
- PX4 Autopilot v1.17.0
- MAVSDK 4.2.1
- Gazebo Sim 10.5.0
- ROS 2 Lyrical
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
3. Hardware-in-the-loop validation.
4. Physical hardware integration.
5. Controlled real-world testing.

Flight-critical stabilization and low-level control remain the responsibility of the flight controller. Automou focuses on higher-level autonomy, perception, navigation, and mission execution.

No physical flight capability is claimed at the current development stage.

## Future Development

Planned areas of development include:

- Autonomous mission planning.
- Computer vision and environmental understanding.
- Obstacle detection and avoidance.
- Sensor integration.
- Real-time navigation.
- Mission monitoring and recovery.
- Onboard AI deployment.

## License

This project is distributed under the license included in this repository.
