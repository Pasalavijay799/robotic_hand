# Installing ikpy for Inverse Kinematics

The robot arm control now uses the `ikpy` library for proper forward and inverse kinematics calculations.

## Installation on Raspberry Pi

SSH into your Raspberry Pi and run:

```bash
pip install ikpy
```

Or if you're using a virtual environment:

```bash
source venv/bin/activate  # Activate your virtual environment
pip install ikpy
```

## What ikpy provides:

- **Forward Kinematics (FK)**: Calculate end-effector position from joint angles
- **Inverse Kinematics (IK)**: Calculate joint angles needed to reach a target position
- **Proper DH parameter handling**: Accurate kinematic chain modeling
- **Collision detection support**: Better path planning

## Fallback behavior:

If ikpy is not installed, the system will automatically fall back to the manual 2-link IK solver. However, this is less accurate and doesn't support full 3D positioning.

## Verification:

After installing, restart your Flask server. You should see:

```
Robot arm web control running
Using ikpy library: True
```

If you see `False`, check your installation.
