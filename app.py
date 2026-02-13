import time, threading, json, os, csv
import board, busio
from flask import Flask, jsonify, request, render_template
from adafruit_pca9685 import PCA9685
import numpy as np
try:
    from ikpy.chain import Chain
    from ikpy.link import OriginLink, URDFLink
    IKPY_AVAILABLE = True
except ImportError:
    IKPY_AVAILABLE = False
    print("WARNING: ikpy not installed. Install with: pip install ikpy")

app = Flask(__name__)

# =========================
# PCA9685 INIT
# =========================
i2c = busio.I2C(board.SCL, board.SDA)
pca = PCA9685(i2c)
pca.frequency = 50

# =========================
# CHANNEL MAP
# =========================
GRIPPER = 0
WRIST_PITCH = 1
WRIST_ROLL = 2
ELBOW = 3
SHOULDER = 4
BASE = 5

# =========================
# GRIPPER PULSES
# =========================
GRIPPER_CLOSE = 278
GRIPPER_OPEN  = 345

# =========================
# HOME PULSES (SAFE)
# =========================
HOME = {
    GRIPPER: GRIPPER_OPEN,   # 345
    WRIST_PITCH: 350,
    WRIST_ROLL: 350,
    ELBOW: 286,
    SHOULDER: 290,
    BASE: 286,
}

# =========================
# SOFTWARE SAFETY LIMITS
# (UI sliders ignore limits – backend still protects hardware)
# =========================
LIMITS = {
    GRIPPER: (275, 345),
    WRIST_PITCH: (169, 500),
    WRIST_ROLL: (93, 500),
    ELBOW: (0, 600),
    SHOULDER: (0, 600),
    BASE: (0, 600),
}

# =========================
# MOTION PARAMETERS
# =========================
STEP_BIG = 2        # shoulder / elbow / base
STEP_SMALL = 1     # wrist / gripper
DEADBAND = 2
DT = 0.03           # ~33 Hz
speed_scale = 1.0

# =========================
# STATE
# =========================
cur = HOME.copy()
tgt = HOME.copy()
last_written = {}
pick_phase = ""    # current auto-pick phase for status endpoint

# =========================
def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def moveToward(cur, tgt, step):
    if abs(cur - tgt) <= DEADBAND:
        return tgt
    return cur + step if cur < tgt else cur - step

def write_pwm(ch, pulse):
    p = int(pulse)
    if last_written.get(ch) == p:
        return
    last_written[ch] = p
    pca.channels[ch].duty_cycle = int(p * 65535 / 4096)

# =========================
# CONTROL LOOP (CORE)
# =========================
def control_loop():
    while True:
        for ch in cur:
            if ch == GRIPPER:
                step = 1   # protect gripper
            else:
                base = STEP_BIG if ch in (ELBOW, SHOULDER, BASE) else STEP_SMALL
                step = max(1, int(base * speed_scale))

            cur[ch] = moveToward(cur[ch], tgt[ch], step)
            write_pwm(ch, cur[ch])

        time.sleep(DT)

threading.Thread(target=control_loop, daemon=True).start()


# =========================
# ROUTES
# =========================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/home")
def home():
    for k in tgt:
        tgt[k] = HOME[k]
    return jsonify(ok=True)

@app.route("/grip/<state>")
def grip(state):
    tgt[GRIPPER] = GRIPPER_OPEN if state == "open" else GRIPPER_CLOSE
    return jsonify(ok=True)

@app.route("/joy", methods=["POST"])
def joy():
    data = request.json
    x = data.get("x", 0)
    y = data.get("y", 0)

    # Forward / back → shoulder + elbow
    if abs(y) > 10:
        tgt[SHOULDER] += int(y * 0.4)
        tgt[ELBOW]    += int(y * 0.3)

    # Left / right → base
    if abs(x) > 10:
        tgt[BASE] += int(x * 0.4)

    # Clamp after update
    for ch in (SHOULDER, ELBOW, BASE):
        tgt[ch] = clamp(tgt[ch], *LIMITS[ch])

    return jsonify(ok=True)

@app.route("/wrist/<axis>/<dir>")
def wrist(axis, dir):
    ch = WRIST_PITCH if axis == "pitch" else WRIST_ROLL
    delta = 10 if dir == "up" else -10
    tgt[ch] = clamp(tgt[ch] + delta, *LIMITS[ch])
    return jsonify(ok=True)

@app.route("/speed/<val>")
def speed(val):
    global speed_scale
    speed_scale = max(0.2, min(2.0, float(val)))
    return jsonify(ok=True, speed=speed_scale)

@app.route("/set/<int:ch>/<int:val>")
def set_joint(ch, val):
    if ch in tgt:
        tgt[ch] = clamp(val, *LIMITS[ch])
    return jsonify(ok=True)

# New feature: API endpoint for current joint positions and status
@app.route("/status")
def status():
    fk_pos = get_current_position_fk()
    response = {
        "ok": True,
        "joints": cur,
        "target": tgt,
        "speed": speed_scale,
        "pick_phase": pick_phase
    }
    if fk_pos:
        response["position"] = fk_pos
    return jsonify(response)

# Set all joints at once
@app.route("/set_all", methods=["POST"])
def set_all():
    data = request.json
    joints = data.get("joints", [])
    for i, val in enumerate(joints):
        if i in tgt:
            tgt[i] = clamp(int(val), *LIMITS[i])
    return jsonify(ok=True)

# =========================
# SAVED PATHS (file-based storage)
# =========================
PATHS_FILE = os.path.join(os.path.dirname(__file__), "saved_paths.json")
PATHS_DIR = os.path.join(os.path.dirname(__file__), "saved_paths")
os.makedirs(PATHS_DIR, exist_ok=True)

def load_all_paths():
    if os.path.exists(PATHS_FILE):
        with open(PATHS_FILE, "r") as f:
            return json.load(f)
    return {}

def save_all_paths(paths):
    with open(PATHS_FILE, "w") as f:
        json.dump(paths, f, indent=2)

# --- CSV helpers ---
def save_path_as_csv(name, actions):
    """Save a recorded path as a CSV file for future ML/training use."""
    filepath = os.path.join(PATHS_DIR, name + ".csv")
    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "time_ms", "type", "idx_or_axis", "value", "x", "y", "action", "state_or_type"])
        for i, act in enumerate(actions):
            t = act.get("t", 0)
            atype = act.get("type", "")
            data = act.get("data", {})
            if atype == "slider":
                writer.writerow([i, t, "slider", data.get("idx",""), data.get("value",""), "", "", "", ""])
            elif atype == "joy":
                writer.writerow([i, t, "joy", "", "", data.get("x",""), data.get("y",""), "", ""])
            elif atype == "button":
                writer.writerow([i, t, "button", "", "", "", "", data.get("action",""), data.get("state", data.get("type",""))])
            else:
                writer.writerow([i, t, atype, "", "", "", "", "", ""])

def load_path_from_csv(name):
    """Load a recorded path from CSV back into actions list."""
    filepath = os.path.join(PATHS_DIR, name + ".csv")
    if not os.path.exists(filepath):
        return None
    actions = []
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            atype = row["type"]
            t = int(float(row["time_ms"])) if row["time_ms"] else 0
            if atype == "slider":
                actions.append({"type":"slider", "data":{"idx":int(row["idx_or_axis"]), "value":row["value"]}, "t":t})
            elif atype == "joy":
                actions.append({"type":"joy", "data":{"x":float(row["x"]), "y":float(row["y"])}, "t":t})
            elif atype == "button":
                act_name = row["action"]
                if act_name == "grip":
                    actions.append({"type":"button", "data":{"action":"grip", "state":row["state_or_type"]}, "t":t})
                elif act_name == "preset":
                    actions.append({"type":"button", "data":{"action":"preset", "type":row["state_or_type"]}, "t":t})
    return actions

# --- YAML helper (optional, try import) ---
try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

def save_path_as_yaml(name, actions):
    """Save a recorded path as YAML for readable configs."""
    if not HAS_YAML:
        return False
    filepath = os.path.join(PATHS_DIR, name + ".yaml")
    with open(filepath, "w") as f:
        yaml.dump({"name": name, "steps": len(actions), "actions": actions}, f, default_flow_style=False)
    return True

@app.route("/save_path", methods=["POST"])
def save_path():
    data = request.json
    name = data.get("name", "")
    acts = data.get("actions", [])
    if not name or not acts:
        return jsonify(ok=False, error="Name and actions required")
    paths = load_all_paths()
    paths[name] = acts
    save_all_paths(paths)
    # Also save as YAML if available
    save_path_as_yaml(name, acts)
    return jsonify(ok=True)

@app.route("/save_path_csv", methods=["POST"])
def save_path_csv():
    data = request.json
    name = data.get("name", "")
    acts = data.get("actions", [])
    if not name or not acts:
        return jsonify(ok=False, error="Name and actions required")
    save_path_as_csv(name, acts)
    return jsonify(ok=True, file=name + ".csv")

@app.route("/load_path/<name>")
def load_path(name):
    # Try JSON first, then CSV
    paths = load_all_paths()
    if name in paths:
        return jsonify(ok=True, actions=paths[name])
    csv_actions = load_path_from_csv(name)
    if csv_actions:
        return jsonify(ok=True, actions=csv_actions)
    return jsonify(ok=False, error="Path not found")

@app.route("/list_paths")
def list_paths():
    paths = load_all_paths()
    result = {k: len(v) for k, v in paths.items()}
    # Also list CSV files not in JSON
    if os.path.isdir(PATHS_DIR):
        for f in os.listdir(PATHS_DIR):
            if f.endswith(".csv"):
                n = f[:-4]
                if n not in result:
                    result[n] = -1  # -1 means count unknown (CSV only)
    return jsonify(ok=True, paths=result)

@app.route("/delete_path/<name>", methods=["DELETE"])
def delete_path(name):
    paths = load_all_paths()
    if name in paths:
        del paths[name]
        save_all_paths(paths)
    # Also remove CSV/YAML files
    for ext in (".csv", ".yaml"):
        fpath = os.path.join(PATHS_DIR, name + ext)
        if os.path.exists(fpath):
            os.remove(fpath)
    return jsonify(ok=True)

@app.route("/auto_pick", methods=["POST"])
def auto_pick():
    """
    Compute IK for picking.
    Body: {distance, height, width, length, angle, execute}
    If execute=true, also runs the pick sequence.
    """
    try:
        data    = request.json
        dist    = float(data.get("distance", 0))
        height  = float(data.get("height", 0))
        width   = float(data.get("width", 0))
        length  = float(data.get("length", 0))
        angle   = float(data.get("angle", 0))
        execute = data.get("execute", False)

        result = solve_pick_ik(dist, height, width, length, angle)

        if "error" in result:
            return jsonify(ok=False, error=result["error"])

        if execute:
            global pick_running
            if pick_running:
                return jsonify(ok=False, error="Pick sequence already running")
            threading.Thread(
                target=execute_pick_sequence,
                args=(result["phases"],),
                daemon=True
            ).start()

        return jsonify(result)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify(ok=False, error=str(e))

@app.route("/stop_pick")
def stop_pick():
    global pick_running, pick_phase
    pick_running = False
    pick_phase = "stopped"
    # Freeze arm in place
    for ch in cur:
        tgt[ch] = cur[ch]
    return jsonify(ok=True)

@app.route("/get_position")
def get_position():
    """Get current end-effector position using forward kinematics."""
    fk_pos = get_current_position_fk()
    if fk_pos:
        return jsonify(ok=True, position=fk_pos)
    else:
        return jsonify(ok=False, error="FK not available (ikpy not installed or error)")

@app.route("/test_coordinate_frame")
def test_coordinate_frame():
    """Debug endpoint to verify coordinate frame configuration."""
    return jsonify(
        ok=True,
        config={
            "X_FORWARD_SIGN": X_FORWARD_SIGN,
            "Y_LEFT_SIGN": Y_LEFT_SIGN,
            "BASE_ROTATION_SIGN": BASE_ROTATION_SIGN,
        },
        info={
            "X_positive": "forward" if X_FORWARD_SIGN == 1 else "backward",
            "Y_positive": "left" if Y_LEFT_SIGN == 1 else "right",
            "base_rotation": "CCW" if BASE_ROTATION_SIGN == 1 else "CW",
        },
        instructions={
            "forward_backward_wrong": "Set X_FORWARD_SIGN to -1 in app.py",
            "left_right_wrong": "Set Y_LEFT_SIGN to -1 in app.py",
            "rotation_wrong": "Set BASE_ROTATION_SIGN to -1 in app.py",
        }
    )

# =========================
# DH PARAMETERS
# =========================
# Link | a (m) | alpha (rad) | d (m) | theta (rad)
# ------------------------------------------------
#  1   | 0     | pi/2        | 0.15  | q1
#  2   | 0.152 | 0           | 0     | q2
#  3   | 0.12  | 0           | 0     | q3
#  4   | 0.06  | 0           | 0     | q4
#  5   | 0.15  | 0           | 0     | q5 (endeffector)

# Robot arm link lengths (meters)
ARM_D1  = 0.15       # base height (ground to shoulder)
ARM_L2  = 0.152      # shoulder to elbow
ARM_L3  = 0.12       # elbow to wrist
ARM_L4  = 0.06       # wrist joint
ARM_L5  = 0.15       # end-effector / gripper length
ARM_LEE = ARM_L4 + ARM_L5  # 0.21m combined wrist-to-tip

# =========================
# SERVO ANGLE CALIBRATION
# =========================
# Pulse range: ~100 (0°) to ~500 (180°), centre 300 ≈ 90°
SERVO_0_PULSE   = 100
SERVO_180_PULSE = 500
SERVO_PPD       = (SERVO_180_PULSE - SERVO_0_PULSE) / 180.0   # ≈ 2.222 pulse/deg
SERVO_PPR       = (SERVO_180_PULSE - SERVO_0_PULSE) / np.pi   # ≈ 127.3 pulse/rad

# Direction flags  (set -1 if physical servo is mounted backwards)
SERVO_DIR = {
    BASE: 1,
    SHOULDER: -1,
    ELBOW: -1,
    WRIST_PITCH: -1,
    WRIST_ROLL: 1,
}

# Physical angle of each joint when servo is at HOME pulse
# BASE  : 0 rad  → facing forward
# SHOULDER: π/2  → arm pointing straight up
# ELBOW : 0      → forearm aligned with upper arm (straight)
# WRIST_PITCH: 0 → gripper aligned with forearm
HOME_ANGLE = {
    BASE:        0.0,
    SHOULDER:    np.pi / 2,
    ELBOW:       0.0,
    WRIST_PITCH: 0.0,
}

GRIPPER_MAX_OPEN_CM = 6.0   # max jaw opening in cm at GRIPPER_OPEN(345)

# =========================
# COORDINATE FRAME CONFIGURATION
# =========================
# If robot moves backward when it should go forward, change X_FORWARD_SIGN to -1
# If robot rotates wrong direction, change BASE_ROTATION_SIGN to -1
X_FORWARD_SIGN = -1   # 1 = X+ is forward, -1 = X- is forward (FIXED: was going backward)
Y_LEFT_SIGN = 1      # 1 = Y+ is left, -1 = Y- is left
BASE_ROTATION_SIGN = 1  # 1 = positive angle is CCW, -1 = CW

# =========================
# ROBOT CHAIN DEFINITION (using ikpy)
# =========================
if IKPY_AVAILABLE:
    # Define robot arm chain with DH parameters
    robot_chain = Chain(name='robot_arm', links=[
        OriginLink(),  # Base (fixed)
        URDFLink(
            name="base",
            origin_translation=[0, 0, ARM_D1],
            origin_orientation=[0, 0, 0],
            rotation=[0, 0, 1],  # Rotate around Z
        ),
        URDFLink(
            name="shoulder",
            origin_translation=[0, 0, 0],
            origin_orientation=[0, 0, 0],
            rotation=[0, 1, 0],  # Rotate around Y
        ),
        URDFLink(
            name="elbow",
            origin_translation=[ARM_L2, 0, 0],
            origin_orientation=[0, 0, 0],
            rotation=[0, 1, 0],  # Rotate around Y
        ),
        URDFLink(
            name="wrist",
            origin_translation=[ARM_L3, 0, 0],
            origin_orientation=[0, 0, 0],
            rotation=[0, 1, 0],  # Rotate around Y
        ),
        URDFLink(
            name="end_effector",
            origin_translation=[ARM_LEE, 0, 0],
            origin_orientation=[0, 0, 0],
            rotation=[0, 0, 0],  # Fixed end effector
        ),
    ])
else:
    robot_chain = None

def get_current_position_fk():
    """Use forward kinematics to compute current end-effector position."""
    if not IKPY_AVAILABLE or robot_chain is None:
        return None
    
    try:
        # Get current joint angles from pulses
        joint_angles = [
            0,  # Origin link
            pulse_to_ik_angle(BASE, cur[BASE]),
            pulse_to_ik_angle(SHOULDER, cur[SHOULDER]),
            pulse_to_ik_angle(ELBOW, cur[ELBOW]),
            pulse_to_ik_angle(WRIST_PITCH, cur[WRIST_PITCH]),
            0,  # End effector
        ]
        
        # Compute forward kinematics
        transformation_matrix = robot_chain.forward_kinematics(joint_angles)
        position = transformation_matrix[:3, 3]
        
        return {
            "x": float(position[0]),
            "y": float(position[1]),
            "z": float(position[2]),
        }
    except:
        return None

def ik_angle_to_pulse(ch, angle_rad):
    """Convert a physical angle (rad) to servo pulse using HOME as reference."""
    delta = angle_rad - HOME_ANGLE[ch]
    pulse = HOME[ch] + delta * SERVO_PPR * SERVO_DIR[ch]
    return int(clamp(pulse, *LIMITS[ch]))

def pulse_to_ik_angle(ch, pulse):
    """Convert servo pulse back to physical angle (rad)."""
    delta_pulse = pulse - HOME[ch]
    return HOME_ANGLE[ch] + delta_pulse / (SERVO_PPR * SERVO_DIR[ch])

# =========================
# INVERSE KINEMATICS — PICK SOLVER (using ikpy)
# =========================
def _solve_ik_with_chain(target_x, target_y, target_z, base_angle=0):
    """
    Solve IK using ikpy chain.
    Returns joint angles [base, shoulder, elbow, wrist] or None if unreachable.
    """
    if not IKPY_AVAILABLE or robot_chain is None:
        # Fallback to manual 2-link IK if ikpy not available
        return _solve_2link_ik_fallback(target_x, target_z, base_angle)
    
    # Target position in 3D space
    target_position = [target_x, target_y, target_z]
    
    # Initial joint angles (start from home position)
    initial_position = [
        0,  # Origin link (fixed)
        base_angle,  # Base rotation
        np.pi / 2,   # Shoulder (start vertical)
        0,           # Elbow (start straight)
        0,           # Wrist (start straight)
        0,           # End effector (fixed)
    ]
    
    try:
        # Solve IK
        ik_solution = robot_chain.inverse_kinematics(
            target_position=target_position,
            initial_position=initial_position,
            orientation_mode=None,  # Position only
        )
        
        # Extract joint angles (skip origin link at index 0)
        base_rad = ik_solution[1]
        shoulder_rad = ik_solution[2]
        elbow_rad = ik_solution[3]
        wrist_rad = ik_solution[4]
        
        return base_rad, shoulder_rad, elbow_rad, wrist_rad
    except:
        return None

def _solve_2link_ik_fallback(target_x, target_z, base_angle=0):
    """
    Fallback 2-link IK solver if ikpy is not available.
    Solve for shoulder + elbow to reach (target_x, target_z).
    Returns (base, shoulder, elbow, wrist) angles or None.
    """
    # Adjust for base height
    wx = target_x
    wz = target_z - ARM_D1
    
    D = np.sqrt(wx**2 + wz**2)
    if D > ARM_L2 + ARM_L3 or D < abs(ARM_L2 - ARM_L3):
        return None

    cos_e = (D**2 - ARM_L2**2 - ARM_L3**2) / (2 * ARM_L2 * ARM_L3)
    cos_e = np.clip(cos_e, -1.0, 1.0)
    elbow_internal = np.arccos(cos_e)
    elbow_bend = np.pi - elbow_internal

    alpha = np.arctan2(wz, wx)
    beta = np.arctan2(ARM_L3 * np.sin(elbow_internal),
                      ARM_L2 + ARM_L3 * np.cos(elbow_internal))
    shoulder_rad = alpha + beta
    
    # Compute wrist angle to keep end effector horizontal
    forearm_angle = shoulder_rad - elbow_bend
    wrist_rad = -forearm_angle

    return base_angle, shoulder_rad, elbow_bend, wrist_rad

def solve_pick_ik(dist_cm, obj_height_cm, obj_width_cm, obj_length_cm, angle_deg=0):
    """
    Compute servo pulses to pick an object using ikpy library.

    Parameters
    ----------
    dist_cm      : horizontal distance from robot base centre to object centre (cm)
    obj_height_cm: height of the object sitting on the surface (cm)
    obj_width_cm : width / diameter of the object — gripper must span this (cm)
    obj_length_cm: depth of the object (informational, used for clearance)
    angle_deg    : horizontal direction (0=straight ahead, +ve=left)

    Returns
    -------
    dict with 'phases' for each motion step, or 'error' string.
    """
    dist   = dist_cm / 100.0
    obj_h  = obj_height_cm / 100.0
    obj_w  = obj_width_cm / 100.0
    obj_l  = obj_length_cm / 100.0
    base_rad = np.deg2rad(angle_deg)

    # Safety: minimum height constraint
    MIN_Z = 0.04  # 4cm above ground
    
    # Grasp strategy: horizontal side-approach at object mid-height
    grasp_z = max(obj_h / 2.0, MIN_Z)

    max_reach = ARM_L2 + ARM_L3 + ARM_LEE   # 0.422 m ≈ 42 cm
    min_dist  = ARM_LEE + 0.03               # 24 cm

    if dist > max_reach:
        return {"error": f"Object too far. Max reach ≈ {max_reach*100:.0f} cm"}
    if dist < min_dist:
        return {"error": f"Object too close. Min distance ≈ {min_dist*100:.0f} cm"}

    # ---- Compute phases using IK library ----
    phases_raw = {}

    # Convert cylindrical to cartesian (base rotation + xy distance)
    # Apply coordinate frame signs
    target_x = X_FORWARD_SIGN * dist * np.cos(base_rad * BASE_ROTATION_SIGN)
    target_y = Y_LEFT_SIGN * dist * np.sin(base_rad * BASE_ROTATION_SIGN)

    # 1) Pre-grasp: 5 cm above object
    pre_approach = max(dist - obj_l / 2 - 0.02, min_dist)
    pre_z = max(obj_h + 0.05, MIN_Z)
    pre_x = X_FORWARD_SIGN * pre_approach * np.cos(base_rad * BASE_ROTATION_SIGN)
    pre_y = Y_LEFT_SIGN * pre_approach * np.sin(base_rad * BASE_ROTATION_SIGN)
    
    sol = _solve_ik_with_chain(pre_x, pre_y, pre_z, base_rad)
    if sol is None:
        return {"error": "Pre-grasp position unreachable"}
    base_pre, sh_pre, eb_pre, wp_pre = sol
    phases_raw["pre_grasp"] = (base_pre, sh_pre, eb_pre, wp_pre)

    # 2) Grasp position: at object mid-height
    grasp_z_safe = max(grasp_z, MIN_Z)
    sol = _solve_ik_with_chain(target_x, target_y, grasp_z_safe, base_rad)
    if sol is None:
        return {"error": "Grasp position unreachable"}
    base_g, sh_g, eb_g, wp_g = sol
    phases_raw["grasp"] = (base_g, sh_g, eb_g, wp_g)

    # 3) Lift: 6 cm above grasp
    lift_z = max(grasp_z + 0.06, MIN_Z)
    sol = _solve_ik_with_chain(target_x, target_y, lift_z, base_rad)
    if sol is None:
        # Fallback to pre-grasp if lift unreachable
        phases_raw["lift"] = phases_raw["pre_grasp"]
    else:
        base_l, sh_l, eb_l, wp_l = sol
        phases_raw["lift"] = (base_l, sh_l, eb_l, wp_l)

    # ---- Convert angles → pulses ----
    def angles_to_pulses(base_r, sh_r, eb_r, wp_r):
        return {
            str(BASE):        int(ik_angle_to_pulse(BASE, base_r)),
            str(SHOULDER):    int(ik_angle_to_pulse(SHOULDER, sh_r)),
            str(ELBOW):       int(ik_angle_to_pulse(ELBOW, eb_r)),
            str(WRIST_PITCH): int(ik_angle_to_pulse(WRIST_PITCH, wp_r)),
            str(WRIST_ROLL):  int(HOME[WRIST_ROLL]),
        }

    phases = {
        "1_open_gripper": {str(GRIPPER): int(GRIPPER_OPEN)},
        "2_pre_grasp":    angles_to_pulses(*phases_raw["pre_grasp"]),
        "3_approach":     angles_to_pulses(*phases_raw["grasp"]),
        "4_close_grip":   {str(GRIPPER): int(_grip_pulse_for_width(obj_width_cm))},
        "5_lift":         angles_to_pulses(*phases_raw["lift"]),
    }

    # Human-readable angle info (convert numpy → native Python floats)
    angle_info = {}
    for name, (br, sr, er, wr) in phases_raw.items():
        angle_info[name] = {
            "base_deg":     float(round(np.rad2deg(br), 1)),
            "shoulder_deg": float(round(np.rad2deg(sr), 1)),
            "elbow_deg":    float(round(np.rad2deg(er), 1)),
            "wrist_deg":    float(round(np.rad2deg(wr), 1)),
        }

    return {
        "ok": True,
        "phases": phases,
        "angles": angle_info,
        "info": {
            "grasp_height_cm": float(round(grasp_z * 100, 1)),
            "max_reach_cm":    float(round(max_reach * 100, 1)),
            "min_dist_cm":     float(round(min_dist * 100, 1)),
        },
        "debug": {
            "target_xyz": {"x": float(target_x), "y": float(target_y), "z": float(grasp_z_safe)},
            "pre_xyz": {"x": float(pre_x), "y": float(pre_y), "z": float(pre_z)},
        }
    }

def _grip_pulse_for_width(obj_width_cm):
    """Compute gripper pulse to firmly hold an object of given width."""
    ratio = min(obj_width_cm / GRIPPER_MAX_OPEN_CM, 1.0)
    # Close to 70 % of the width mark for a firm grip
    pulse = int(GRIPPER_CLOSE + (GRIPPER_OPEN - GRIPPER_CLOSE) * ratio * 0.7)
    return int(clamp(pulse, GRIPPER_CLOSE, GRIPPER_OPEN))

# =========================
# PICK EXECUTION ENGINE
# =========================
pick_running = False
pick_phase   = ""        # current phase label for status endpoint

def _wait_for_target(timeout=4.0):
    """Block until all joints reach their target (within DEADBAND) or timeout."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        reached = all(abs(cur[ch] - tgt[ch]) <= DEADBAND for ch in cur)
        if reached:
            return True
        time.sleep(0.05)
    return False   # timed out — close enough

def execute_pick_sequence(phases):
    """Run through pick phases sequentially in a background thread."""
    global pick_running, pick_phase, speed_scale
    pick_running = True
    
    # Save current speed and slow down for auto-pick
    original_speed = speed_scale
    speed_scale = 0.3   # 30% speed for slow, controlled movement

    phase_order = [
        ("1_open_gripper",  2.0),   # Slow gripper opening
        ("2_pre_grasp",     5.0),   # Slow approach to pre-grasp
        ("3_approach",      4.0),   # Very slow final approach
        ("4_close_grip",    2.5),   # Slow gripper closing
        ("5_lift",          4.0),   # Slow lift with object
    ]

    for phase_name, wait_time in phase_order:
        if not pick_running:
            break
        pick_phase = phase_name
        phase_vals = phases[phase_name]
        for ch, pulse in phase_vals.items():
            tgt[int(ch)] = int(pulse)   # keys may be strings from JSON
        _wait_for_target(timeout=wait_time)
        time.sleep(0.5)   # longer dwell between phases for stability

    pick_phase = "done" if pick_running else "stopped"
    pick_running = False
    
    # Restore original speed
    speed_scale = original_speed

# --- DH Transform and Forward Kinematics ---
def dh_transform(a, alpha, d, theta):
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct, -st*ca,  st*sa, a*ct],
        [st,  ct*ca, -ct*sa, a*st],
        [0,     sa,     ca,    d],
        [0,      0,      0,    1]
    ])

def forward_kinematics(joint_angles, dh_params):
    """
    joint_angles: (N,) array
    dh_params: list of (a, alpha, d, theta_offset)
    Returns: list of 4x4 transforms, list of 3D positions (origins)
    """
    T = np.eye(4)
    positions = [T[:3, 3].copy()]
    transforms = [T.copy()]
    for i, (a, alpha, d, theta_offset) in enumerate(dh_params):
        T = T @ dh_transform(a, alpha, d, joint_angles[i] + theta_offset)
        positions.append(T[:3, 3].copy())
        transforms.append(T.copy())
    return transforms, positions

# Example DH params for a 6-DOF arm (fill with your robot's values)
dh_params = [
    (0,      np.pi/2, 0.15, 0),    # base
    (0.152,  0,       0,    0),    # shoulder
    (0.12,   0,       0,    0),    # elbow
    (0.06,   0,       0,    0),    # wrist
    (0.15,   0,       0,    0),    # end-effector
    (0,      0,       0,    0),    # dummy for 6th DOF if needed
]

# --- Numerical Jacobian (for any link point) ---
def numerical_jacobian(joint_angles, dh_params, link_index, eps=1e-6):
    """
    Compute 3xN Jacobian for the position of link_index using finite differences.
    link_index: which position in the FK chain (0=base, N=TCP)
    """
    n = len(joint_angles)
    J = np.zeros((3, n))
    _, pos0 = forward_kinematics(joint_angles, dh_params)
    p0 = pos0[link_index]
    for i in range(n):
        q_eps = joint_angles.copy()
        q_eps[i] += eps
        _, pos_eps = forward_kinematics(q_eps, dh_params)
        J[:, i] = (pos_eps[link_index] - p0) / eps
    return J

# --- Simple collision checks (geometry-based) ---
def is_ground_collision_check(joint_angles, dh_params, z_margin=0.03):
    """Returns True if any link origin is below z_margin."""
    _, positions = forward_kinematics(joint_angles, dh_params)
    for p in positions:
        if p[2] < z_margin:
            return True
    return False

def is_self_collision_check(joint_angles, dh_params, d_min=0.04):
    """Returns True if any non-adjacent links are closer than d_min."""
    _, positions = forward_kinematics(joint_angles, dh_params)
    N = len(positions) - 1
    for i in range(N - 1):
        for j in range(i + 2, N):
            d, _, _ = segment_segment_distance(
                positions[i], positions[i+1], positions[j], positions[j+1]
            )
            if d < d_min:
                return True
    return False

# --- Ground Avoidance ---
def compute_ground_avoidance(joint_angles, dh_params, k_ground=0.01, z_margin=0.03):
    _, positions = forward_kinematics(joint_angles, dh_params)
    z_tcp = positions[-1][2]
    z_min = z_margin
    if z_tcp < z_min:
        d = z_tcp - z_min
        Fz = k_ground / (d**3)
        J_tcp = numerical_jacobian(joint_angles, dh_params, len(positions) - 1)
        tau_ground = J_tcp.T @ np.array([0, 0, Fz])
    else:
        tau_ground = np.zeros(len(joint_angles))
    return tau_ground

# --- Self-Collision Avoidance ---
def segment_segment_distance(p1, p2, q1, q2):
    u = p2 - p1
    v = q2 - q1
    w0 = p1 - q1
    a = np.dot(u, u)
    b = np.dot(u, v)
    c = np.dot(v, v)
    d = np.dot(u, w0)
    e = np.dot(v, w0)
    denom = a * c - b * b
    s, t = 0, 0
    if denom != 0:
        s = (b * e - c * d) / denom
        t = (a * e - b * d) / denom
    s = np.clip(s, 0, 1)
    t = np.clip(t, 0, 1)
    cp1 = p1 + s * u
    cp2 = q1 + t * v
    return np.linalg.norm(cp1 - cp2), cp1, cp2

def compute_self_collision(joint_angles, dh_params, k_self=0.01, d_min=0.04, r_link=0.02):
    _, positions = forward_kinematics(joint_angles, dh_params)
    N = len(positions) - 1
    tau_self = np.zeros(len(joint_angles))
    for i in range(N-1):
        for j in range(i+2, N):  # non-adjacent
            d, cp1, cp2 = segment_segment_distance(
                positions[i], positions[i+1], positions[j], positions[j+1]
            )
            if d < d_min:
                F_rep = k_self / (d**3)
                direction = (cp1 - cp2) / (np.linalg.norm(cp1 - cp2) + 1e-8)
                F_vec = F_rep * direction
                Ji = numerical_jacobian(joint_angles, dh_params, i + 1)
                Jj = numerical_jacobian(joint_angles, dh_params, j + 1)
                tau_self += Ji.T @ F_vec
                tau_self -= Jj.T @ F_vec
    return tau_self

# --- Joint Soft Limits ---
def compute_joint_limits(joint_angles, joint_mins, joint_maxs, k_limit=0.01, delta=np.deg2rad(5)):
    tau_limit = np.zeros_like(joint_angles)
    for i, theta in enumerate(joint_angles):
        if theta > joint_maxs[i] - delta:
            tau_limit[i] = k_limit * (theta - joint_maxs[i])
        elif theta < joint_mins[i] + delta:
            tau_limit[i] = k_limit * (theta - joint_mins[i])
    return tau_limit

# --- Final Control Law ---
def control_law(
    joint_angles, dh_params, tau_task,
    joint_mins, joint_maxs,
    k_ground=0.01, k_self=0.01, k_limit=0.01,
    z_margin=0.03, d_min=0.04, r_link=0.02
):
    tau_ground = compute_ground_avoidance(joint_angles, dh_params, k_ground, z_margin)
    tau_self = compute_self_collision(joint_angles, dh_params, k_self, d_min, r_link)
    tau_limit = compute_joint_limits(joint_angles, joint_mins, joint_maxs, k_limit)
    tau_total = tau_task + tau_ground + tau_self + tau_limit
    # Optionally: torque saturation
    # tau_total = np.clip(tau_total, -max_torque, max_torque)
    return tau_total

# =========================
if __name__ == "__main__":
    if not IKPY_AVAILABLE:
        print("="*60)
        print("WARNING: ikpy library not found!")
        print("Install it with: pip install ikpy")
        print("Falling back to manual IK solver (less accurate)")
        print("="*60)
    print("Robot arm web control running")
    print(f"Using ikpy library: {IKPY_AVAILABLE}")
    app.run(host="0.0.0.0", port=5000)
