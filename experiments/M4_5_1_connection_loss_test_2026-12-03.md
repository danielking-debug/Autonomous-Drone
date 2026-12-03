# M4.5.1: Real SITL Connection-Loss Fault Injection

**Date:** 2026-12-03
**Status:** PASSED

## 1. Objective

Validate Automou's connection-loss monitoring and flight-supervision behaviour against a running PX4 SITL instance.

The test intentionally interrupts the MAVLink connection used by Automou while preserving the PX4 simulation and QGroundControl connection.

The vehicle must remain disarmed throughout the experiment.

## 2. Test Environment

- PX4: v1.17.0 SITL
- Simulator: Gazebo Sim 10.5.0
- MAVSDK: v4.2.1
- Vehicle: PX4 X500
- Automou connection: UDP port 14540
- PX4 MAVLink local port: 14580
- QGroundControl: Connected through a separate MAVLink instance

## 3. Test Procedure

### Step 1: Establish the Initial Connection

Executed:

`python controllers/connection_test.py`

Result:

```text
SUCCESS: Connected to PX4!
Automou communication link established.
```

### Step 2: Start the Connection-Loss Integration Test

Executed:

`python controllers/connection_loss_test.py`

The test established the connection and started the supervision monitor.

Observed:

```text
Initial connection: True

Test operation started.
Waiting for connection-loss detection...
Connection monitor started.
```

The test operation was a waiting coroutine. No arming, takeoff, navigation, landing, or other flight commands were issued.

### Step 3: Inject the Connection Failure

In the PX4 shell, executed:

`mavlink stop -u 14580`

PX4 confirmed:

```text
INFO [mavlink] exiting channel 1
```

Only the MAVLink instance used by Automou was stopped. The QGroundControl connection was preserved.

### Step 4: Verify Failure Detection and Supervision

MAVSDK reported:

```text
Heartbeats from system 1 timed out
```

The integration test reported:

```text
PASS: Supervision cancelled the waiting operation.

PASS: CONNECTION LOSS DETECTED
PASS: SUPERVISION REPORTED THE FAILURE
```

This confirmed that the connection monitor detected the lost link, supervision cancelled the monitored operation, and the failure propagated correctly.

### Step 5: Restore the MAVLink Connection

In the PX4 shell, executed:

`mavlink start -u 14580 -o 14540 -t 127.0.0.1`

PX4 confirmed:

```text
INFO [mavlink] mode: Normal, data rate: 2880 B/s on udp port 14580 remote port 14540
```

Then executed:

`python controllers/connection_test.py`

Result:

```text
SUCCESS: Connected to PX4!
Automou communication link established.
```

The Automou communication link was successfully restored.

## 4. Regression Testing

Executed:

`python -m unittest discover -s tests -v`

Result:

```text
Ran 68 tests in 9.085s

OK
```

All 68 regression tests passed with zero failures.

## 5. Safety Verification

- Vehicle remained DISARMED.
- No flight commands were issued.
- No takeoff or navigation sequence was executed.
- PX4 SITL and Gazebo remained running.
- QGroundControl's separate MAVLink connection was preserved.
- Only Automou's MAVLink instance was interrupted.
- The Automou connection was restored successfully.

## 6. Final Result

**M4.5.1 REAL SITL CONNECTION-LOSS FAULT INJECTION: PASSED**

The experiment demonstrated that Automou can detect a real MAVLink connection interruption, propagate the connection failure through its supervision mechanism, cancel the monitored operation, and reconnect after communication is restored.

The existing regression suite also passed completely.

## 7. Next Step

Proceed to the next M4.5 fault-injection scenario after reviewing its safety requirements and test coverage.
