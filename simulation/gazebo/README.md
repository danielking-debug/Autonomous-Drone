# Automou Gazebo Simulation Assets

This directory preserves the custom Gazebo assets used by Automou.

## Preserved assets

- `worlds/automou_obstacles.sdf`: obstacle environment with configured
  magnetic field.
- `worlds/automou_background.sdf`: background environment.
- `patches/x500_magnetometer_noise.patch`: experimental X500 magnetometer
  noise adjustment.

## Development environment

- PX4: v1.17.0
- Simulator: Gazebo Sim
- Vehicle: X500 with monocular camera

## Restoring the assets

Run from the Automou repository root after initializing the PX4 submodules.

```bash
PX4="firmware/PX4-Autopilot"
GZ="$PX4/Tools/simulation/gz"

# Install the custom worlds.
if [ -L "$GZ/worlds/automou_obstacles.sdf" ]; then
    rm "$GZ/worlds/automou_obstacles.sdf"
fi

cp simulation/gazebo/worlds/automou_obstacles.sdf \
   "$GZ/worlds/automou_obstacles.sdf"

cp simulation/gazebo/worlds/automou_background.sdf \
   "$GZ/worlds/automou_background.sdf"

# Check the patch before applying it.
git -C "$GZ" apply --check \
    "$PWD/simulation/gazebo/patches/x500_magnetometer_noise.patch"

# Apply the experimental noise adjustment.
git -C "$GZ" apply \
    "$PWD/simulation/gazebo/patches/x500_magnetometer_noise.patch"

```

## Important notes

- The magnetometer noise adjustment is experimental and has not been
  independently calibrated against physical sensor measurements.
- The PX4 GZBridge magnetometer implementation is preserved unchanged.
- The obstacle world's magnetic field configuration is a simulation
  parameter, not evidence of magnetometer calibration.
- The patch expects the original X500 model from the corresponding
  PX4/Gazebo version.

## Launch

From the PX4 repository root, after configuring the custom world
and the appropriate vehicle target:

`make px4_sitl gz_x500_mono_cam_automou_obstacles`

Consult the PX4 build configuration if the target name differs.
