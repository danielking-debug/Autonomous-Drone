# Automou Final Test Report

**Project:** Automou Autonomous Drone Simulation
**Validation date:** 24 December 2026
**Scope:** Automated software tests and recorded simulation experiments

## 1. Summary

Automou's automated test suite completed successfully.

| Result | Value |
|---|---:|
| Tests passed | 167 |
| Failed tests | 0 |
| Warnings | 1 |
| Subtests passed | 5 |

The warning concerned use of the deprecated Protobuf `datetime.datetime.utcfromtimestamp()` API.

These results apply to the Automou test directory. They do not represent a successful run of the complete PX4 test suite.

## 2. Automated Test Execution

The validated command was:

```bash
PYTHONPATH="/usr/lib/python3/dist-packages${PYTHONPATH:+:$PYTHONPATH}" \
~/Projects/Robotics/.venv-automou/bin/python -m pytest -q tests/
```

Recorded result:

```text
167 passed, 1 warning, 5 subtests passed
```

### Test coverage

The test directory includes coverage for:

- Camera acquisition and frame buffering.
- Coordinate transformations.
- Geometry calculations.
- Flight supervision.
- Mission planning and validation.
- Mission execution.
- Navigation management.
- Obstacle avoidance and obstacle-aware planning.
- Perception.
- Spatial estimation.
- Object tracking.
- YOLO integration.
- YOLO spatial integration.

## 3. PX4 SITL Experiments

Automou's flight-control and mission experiments were conducted using PX4 Software-in-the-Loop simulation.

### M2: Programmatic flight

Demonstrated programmatic control through MAVSDK, including connection, telemetry, arming, takeoff, hovering, and landing.

### M3: Waypoint navigation

Demonstrated multiple waypoint navigation using a single Offboard control session.

### M4: Mission execution and supervision

Validated mission execution, waypoint arrival checks, mission cancellation, failure handling, and communication-loss handling in simulation.

### M5: Camera and perception

Integrated the Gazebo monocular camera with the perception pipeline.

Recorded experiments covered image acquisition, coloured-object detection, lighting robustness, image quality, and degraded image conditions.

### M6: YOLO perception

Implemented synthetic dataset generation, YOLO training, object detection, tracking, and spatial estimation experiments.

The recorded multi-view experiment processed 150 camera frames across five viewpoints.

### M7: Obstacle-aware navigation

Obstacle-aware planning and navigation components were implemented and tested. However, successful component tests do not establish reliable end-to-end autonomous obstacle avoidance.

## 4. Recorded Multi-View Experiment

The experiment dated 21 December 2026 used:

- Model: `polygon_corrected_scale_augmented_10_epochs`
- Confidence threshold: 0.20
- Image size: 416
- Viewpoints: B, C, D, E, F
- Frames per viewpoint: 30
- Total frames: 150

Recorded execution:

| Measurement | Result |
|---|---:|
| Frames processed | 150 |
| Camera frames attempted | 150 |
| Detection rows | 450 |
| Pose messages | 2,428 |
| Missing pose frames | 0 |
| Stale pose frames | 0 |
| Moving pose frames | 0 |
| Mean inference time | 191.86 ms |
| Median inference time | 177.84 ms |
| P95 inference time | 308.09 ms |
| Maximum inference time | 610.49 ms |

### Per-class observations

| Obstacle | Detections | Observed detection frequency |
|---|---:|---:|
| Red cube | 150/150 | 100% |
| Blue cylinder | 0/150 | 0% |
| Green wall | 60/150 | 40% |

These frequencies use all 150 frames as the denominator. They are not visibility-adjusted detection metrics. Some obstacles were outside the camera's field of view.

## 5. Test Collection Limitation

Running unrestricted pytest from the repository root can collect unrelated tests inside the nested PX4 source tree.

The attempted broad collection encountered missing ROS Python dependencies and a PX4 C++ test-data file that is not valid Python.

These are separate from the Automou test-suite result.

Use `pytest tests/` for the Automou test suite.

## 6. Validation Boundaries

The results establish software-level and simulation-level functionality.

They do not establish:

- Physical drone flight readiness.
- Real-world obstacle detection accuracy.
- Reliable end-to-end autonomous obstacle avoidance.
- Robust performance under real-world lighting and weather.
- Hardware-in-the-loop performance.
- Sim-to-real generalisation.

## 7. Final Assessment

Automou reached a substantial simulation and software development milestone.

The strongest demonstrated areas are programmatic flight control, waypoint mission execution, camera integration, synthetic dataset generation, YOLO training, and experimental monocular spatial estimation.

The remaining work concerns independent evaluation, improved spatial estimation, visibility-aware detection metrics, integrated obstacle avoidance, and hardware validation.
