# Automou

**A simulation-first autonomous drone navigation and computer vision project.**

Automou explores how an autonomous UAV can perceive its surroundings, estimate obstacle positions, plan navigation paths, and execute missions using a monocular camera and higher-level autonomy software.

The project combines PX4 flight control, MAVSDK, Gazebo simulation, computer vision, object detection, spatial estimation, and navigation software.

Development followed a staged progression from basic simulated flight control to camera-based perception and experimental obstacle-aware navigation.

## Project Status

Automou has reached a substantial simulation and software development stage. Core flight-control experiments, mission execution, camera integration, visual perception, YOLO-based detection, and spatial estimation experiments have been implemented.

However, the project has not established reliable end-to-end autonomous obstacle avoidance or physical flight readiness.

| Milestone | Description | Status |
|---|---|---|
| M1 | Simulation and development environment | Completed |
| M2 | Programmatic flight using MAVSDK | Validated in SITL |
| M3 | Single and multiple waypoint navigation | Validated in SITL |
| M4 | Mission execution and flight safety supervision | Validated in SITL |
| M5 | Camera integration and classical visual perception | Implemented and experimentally validated |
| M6 | YOLO object detection, tracking, and spatial estimation | Implemented; experimental limitations identified |
| M7 | Obstacle-aware planning and autonomy integration | Components implemented; end-to-end reliability not established |
| M8 | Hardware-in-the-loop validation | Not started |
| M9 | Physical drone integration and flight testing | Not started |

**Validation boundary:** Results documented in this repository primarily concern software tests and simulation experiments. They must not be interpreted as evidence of real-world flight performance.

## Technology Stack

| Component | Technology |
|---|---|
| Flight controller | PX4 Autopilot v1.17.0 |
| Drone communication | MAVSDK |
| Main programming language | Python |
| Classical computer vision | OpenCV |
| Object detection | Ultralytics YOLO |
| Simulation | Gazebo Sim |
| Robotics middleware | ROS 2 |
| Ground control | QGroundControl |
| Development environment | Ubuntu Linux |

## Architecture

The project separates flight control, navigation, perception, and simulation to support independent development and testing.

```text
Automou
│
├── controllers/
│   ├── Flight control
│   ├── Mission execution
│   └── Waypoint experiments
│
├── navigation/
│   ├── Coordinate transformations
│   ├── Mission planning
│   └── Obstacle-aware planning
│
├── camera/
│   ├── Gazebo camera acquisition
│   ├── Frame buffering
│   └── Perception worker
│
├── perception/
│   ├── Classical detection
│   ├── Image geometry
│   ├── YOLO integration
│   ├── Object tracking
│   └── Spatial estimation
│
├── experiments/
│   ├── Camera experiments
│   ├── YOLO dataset generation
│   ├── Model training
│   ├── Spatial validation
│   └── Evaluation results
│
├── simulation/
│   └── gazebo/
│       ├── worlds/
│       ├── patches/
│       └── README.md
│
├── tests/
│
├── docs/
│
└── README.md
```

PX4 Autopilot is maintained separately under the local `firmware/PX4-Autopilot` directory. Its source and build artifacts are not part of the main Automou Git history.

## Development and Experiments

### M2: Programmatic Flight

Implemented programmatic flight control through MAVSDK and PX4 SITL.

Validated capabilities included:

- PX4 connection and telemetry.
- Vehicle arming and disarming.
- Programmatic takeoff.
- Hovering.
- Landing.

Report: `experiments/M2_programmatic_flight_test_2026-11-21.md`

### M3: Waypoint Navigation

Implemented local NED waypoint navigation using a single Offboard control session.

The multi-waypoint experiment demonstrated:

- Automated takeoff.
- Navigation to multiple waypoints.
- Return to the starting horizontal position.
- Landing and disarming.
- Restoration of PX4 Hold navigation mode.

Reports:

- `experiments/M3_multi_waypoint_test_2026-11-22.md`
- `experiments/M3_waypoint_test_2_2026-11-22.md`

### M4: Mission Execution and Safety Supervision

Implemented mission execution and flight supervision.

Validated capabilities included:

- Mission validation and execution.
- Waypoint arrival and stability checks.
- Mission cancellation and failure handling.
- Connection-loss detection and recovery handling.
- Post-flight safety cleanup.

A separate fault-injection experiment examined communication loss during simulated flight.

### M5: Camera Integration and Classical Perception

Integrated the Gazebo monocular camera with a perception pipeline.

Implemented capabilities included:

- Gazebo camera subscription.
- Image acquisition and validation.
- Frame buffering.
- Background perception processing.
- HSV colour segmentation.
- Contour-based object detection.
- Bounding-box and object geometry extraction.
- Bearing estimation.
- Supported distance estimation.
- Rejection of distance estimates for truncated detections.

Robustness experiments examined lighting variations, image noise, sharpness, motion blur, and partial occlusion.

Reports:

- `docs/M5.3_Lighting_Robustness_Report.md`
- `docs/M5.4.7_Image_Quality_and_Sharpness_Report.md`
- `docs/M5.5_Perception_Robustness_Report.md`

### M6: YOLO Detection, Tracking, and Spatial Estimation

Introduced a YOLO-based perception pipeline and experiments using synthetic obstacle data.

Implemented work included:

- Synthetic dataset generation from Gazebo obstacle geometry.
- Geometry-based bounding-box and polygon label generation.
- Near-plane clipping.
- Multiple camera viewpoints.
- YOLO model training and evaluation.
- Live object detection.
- Object tracking.
- Bearing estimation.
- Monocular spatial estimation experiments.

The synthetic environment contains three obstacle classes:

| Class ID | Obstacle |
|---|---|
| 0 | Red cube |
| 1 | Blue cylinder |
| 2 | Green wall |

A 150-viewpoint dataset-generation run was completed. Multiple model configurations were trained and compared.

The strongest recorded validation result came from the polygon-corrected, scale-augmented training experiment:

| Metric | Validation result |
|---|---:|
| Precision | 99.26% |
| Recall | 99.96% |
| mAP50 | 100.00% |
| mAP50-95 | 91.75% |

These are dataset validation metrics, not independent real-world accuracy measurements.

Spatial validation also exposed limitations. In the recorded multi-view experiment, red-cube detections were consistent, but distance estimation exhibited measurable bias. Blue-cylinder detections were absent in the tested protocol, while green-wall detections varied across viewpoints.

Detection frequencies must be interpreted in the context of obstacle visibility. Frames in which an object was outside the camera's field of view were not excluded from the reported per-class denominators.

### M7: Obstacle-Aware Navigation

Obstacle-aware planning and navigation software components were developed and tested.

However, the existence of individual planning, perception, and navigation components does not establish that the complete perception-to-navigation loop can reliably detect obstacles, plan around them, and execute safe autonomous flight.

End-to-end reliability remains unverified.

## Simulation Environment

The custom Gazebo environment includes:

- PX4 X500 monocular-camera vehicle.
- Red cube obstacle.
- Blue cylinder obstacle.
- Green wall obstacle.
- Custom simulation worlds.
- Experimental magnetometer noise configuration.

Preserved simulation assets are located in:

```text
simulation/gazebo/
├── README.md
├── worlds/
│   ├── automou_obstacles.sdf
│   └── automou_background.sdf
└── patches/
    └── x500_magnetometer_noise.patch
```

See `simulation/gazebo/README.md` for restoration instructions and experimental configuration notes.

## Testing

The Automou test suite was run independently of the nested PX4 firmware tests.

Recorded result:

```text
167 passed
1 warning
5 subtests passed
```

The warning concerned a deprecated Protobuf datetime API.

The project test command is:

```bash
PYTHONPATH="/usr/lib/python3/dist-packages${PYTHONPATH:+:$PYTHONPATH}" \
~/Projects/Robotics/.venv-automou/bin/python -m pytest -q tests/
```

Running unrestricted pytest from the repository root can collect unrelated tests inside the nested PX4 source tree. Use `tests/` when validating Automou.

## Development Environment

The recorded development environment included:

- Ubuntu 26.04.1
- Python 3.14.4
- PX4 Autopilot v1.17.0
- MAVSDK 4.2.1
- Gazebo Sim 10.5.0
- ROS 2 Lyrical
- OpenCV
- Ultralytics

These versions describe the development environment used during the project, not a guarantee that every dependency installation is reproducible on a clean machine.

## Starting the Simulation

PX4 Autopilot and its Gazebo dependencies must be installed separately.

The custom simulation target used during development is:

```bash
cd firmware/PX4-Autopilot
make px4_sitl gz_x500_mono_cam_automou_obstacles
```

The custom worlds and model configuration must first be restored as described in `simulation/gazebo/README.md`.

The project also contains individual controller experiments under `controllers/`.

## Known Limitations

The following limitations remain important:

- Validation has primarily been conducted in simulation.
- The synthetic dataset covers a limited set of obstacle geometries.
- YOLO validation metrics do not establish generalisation to unseen real-world environments.
- Monocular spatial estimation has measurable error and bias.
- Detection performance varies by obstacle class and viewpoint.
- Visibility-aware evaluation requires further work.
- Sim-to-real performance has not been established.
- Hardware-in-the-loop testing has not been completed.
- Physical flight testing has not been completed.
- End-to-end autonomous obstacle avoidance has not been established as reliable.

## Future Research and Development

Potential continuation areas include:

- Independent viewpoint-based training and evaluation splits.
- Visibility-aware detection metrics.
- Improved monocular distance estimation.
- Additional obstacle geometries and orientations.
- Sim-to-real evaluation.
- Improved perception-to-navigation integration.
- Hardware-in-the-loop testing.
- Onboard inference and compute optimisation.
- Controlled physical flight experiments.

## Safety

PX4 remains responsible for low-level flight control and stabilization. Automou focuses on higher-level perception, navigation, and mission execution.

No physical flight readiness or real-world obstacle avoidance capability is claimed.

## License

This project is distributed under the license included in this repository.
