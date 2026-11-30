# M4: Integrated Autonomous Mission Execution Experiment

**Date:** 30 November 2026  
**Project:** Automou Autonomous Drone  
**Status:** SUCCESSFUL

## 1. Objective

Validate the integrated Automou mission execution architecture using PX4 SITL, Gazebo Sim, and MAVSDK.

The experiment evaluates the integration of:
- Mission representation and validation.
- Execution planning.
- Local NED coordinate conversion.
- Autonomous waypoint navigation.
- Position and velocity-based arrival verification.
- Mission progress tracking.
- Landing, disarming, and post-flight safety cleanup.

The drone must execute a complete three-waypoint mission without manual flight intervention.

## 2. Environment

| Component | Version / Configuration |
|---|---|
| PX4 Autopilot | v1.17.0 |
| Gazebo Sim | 10.5.0 |
| MAVSDK | 4.2.1 |
| Python | 3.14.4 |
| Vehicle | X500 |
| Simulation | PX4 SITL |
| Control interface | MAVSDK native asyncio API |
| Ground Control Station | QGroundControl |

## 3. Software Architecture

The experiment exercised the integrated mission execution pipeline:

1. Mission definition.
2. Mission validation.
3. Execution plan creation.
4. PX4 connection through MAVSDK.
5. Vehicle health verification.
6. Mission origin capture.
7. Arming and takeoff.
8. Offboard control activation.
9. Navigation through the execution plan.
10. Landing and post-flight cleanup.

The mission runner reused the existing safety and flight-supervision helpers from:

`controllers/multi_waypoint_test.py`

The existing reference controller was not modified for this integration.

## 4. Mission Configuration

Mission name: M3 Triangular Navigation Route.

Mission ID:

`39473e7c-a5fc-4024-90fc-dc16374e734b`

Takeoff altitude: 2.0 metres.

Waypoint offsets relative to the mission origin:

| Waypoint | North offset | East offset | Altitude |
|---|---:|---:|---:|
| 1 | +2.0 m | 0.0 m | 2.0 m |
| 2 | +2.0 m | +2.0 m | 2.0 m |
| 3 | 0.0 m | 0.0 m | 2.0 m |

The third waypoint returns the vehicle to its starting horizontal position.

One continuous Offboard session was used throughout waypoint navigation.

## 5. Preflight and Starting Position

PX4 initially reported that no GCS connection was available.

QGroundControl was subsequently launched, and PX4 established the connection.

Final preflight verification:

`INFO [commander] Preflight check: OK`

MAVSDK successfully discovered PX4 at:

`127.0.0.1:14580`

Vehicle health checks confirmed:
- Local position available.
- Global position available.
- Home position available.
- Vehicle armable.
- Vehicle initially disarmed and on the ground.

### Mission origin

Captured before takeoff:

| Coordinate | Value |
|---|---:|
| North | 0.03 m |
| East | -0.01 m |
| Down | -0.02 m |

### Airborne starting position

Captured after takeoff stabilization:

| Coordinate | Value |
|---|---:|
| North | 0.03 m |
| East | 0.01 m |
| Down | -1.86 m |
| Yaw | 95.75° |

The measured altitude stabilized at approximately 1.84 m.

**Result: SUCCESSFUL**

## 6. Navigation Results

### Waypoint 1

Target offset:
- North: +2.0 m.
- East: 0.0 m.
- Altitude: 2.0 m.

Final reported distance: approximately 0.09 m.

Arrival stability requirements were satisfied.

**Result: SUCCESSFUL**

### Waypoint 2

Target offset:
- North: +2.0 m.
- East: +2.0 m.
- Altitude: 2.0 m.

Final reported distance: approximately 0.09 m.

Arrival stability requirements were satisfied.

**Result: SUCCESSFUL**

### Waypoint 3

Target offset:
- North: 0.0 m.
- East: 0.0 m.
- Altitude: 2.0 m.

The vehicle returned to its starting horizontal position.

Final reported distance: approximately 0.08 m.

Arrival stability requirements were satisfied.

**Result: SUCCESSFUL**

### Navigation Performance Summary

| Metric | Observed result |
|---|---:|
| Total waypoints | 3 |
| Completed waypoints | 3 |
| Mission progress | 100% |
| WP1 final distance | ~0.09 m |
| WP2 final distance | ~0.09 m |
| WP3 final distance | ~0.08 m |
| Maximum observed navigation speed | ~2.03 m/s |

All waypoints were reached within the configured 0.3 m acceptance radius.

## 7. Landing and Post-Flight Verification

After successful completion of all waypoints:

1. MAVSDK issued the landing command.
2. PX4 accepted the landing command.
3. PX4 entered LAND mode.
4. Landing was detected.
5. PX4 automatically disarmed the vehicle.
6. The controller confirmed ON_GROUND.
7. The controller confirmed DISARMED.
8. The post-flight cleanup detected that the vehicle was not yet in Hold mode.
9. MAVSDK requested Hold mode.
10. Hold mode was confirmed.

Final post-flight output:

```text
Armed: False
Landed state: 1
Vehicle confirmed landed and disarmed.
Requesting Hold mode...
Post-flight Hold confirmed.
```

## 8. Software Regression Testing

Before the integrated SITL experiment, the project regression suite was executed.

| Test module | Tests passed |
|---|---:|
| Coordinate conversion | 6 |
| Mission planner | 19 |
| Mission validator | 13 |
| Navigation manager | 11 |
| **Total** | **49** |

Final test result:

```text
Ran 49 tests in 1.157s

OK
```

All regression tests passed.

**Result: SUCCESSFUL**

## 9. Overall Result

The integrated Automou mission execution architecture successfully completed the experiment.

The system demonstrated:

- Successful mission definition and validation.
- Successful execution plan generation.
- Correct local NED coordinate handling.
- Autonomous sequential waypoint navigation.
- Position-based and velocity-based arrival verification.
- Mission progress tracking.
- Successful landing and automatic disarming.
- Post-flight Hold mode confirmation.

All three waypoints were completed, and the vehicle returned to its starting horizontal position before landing.

**Overall Experiment Status: SUCCESSFUL**

## 10. Next Development Stage

The next development stage is M4.4: Mission Interruption and Recovery.

Planned areas of investigation:

1. Mission cancellation during execution.
2. Waypoint navigation timeout.
3. MAVSDK connection loss.
4. Offboard control interruption.
5. Safe recovery and landing.
6. Verification of vehicle state after interruption.

The objective is to ensure that Automou handles unexpected mission interruptions safely rather than only succeeding under normal operating conditions.
