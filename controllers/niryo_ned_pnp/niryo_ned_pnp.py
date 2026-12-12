"""
niryo_ned_pnp.py
================
Controller kolaborasi 2 robot Niryo Ned (Cobot Estafet / Aerial Baton Handoff)
pada simulator Webots R2025a menggunakan satu skrip dengan `controllerArgs`:
  - "A" : Robot 1 (NED_1, Plane Level 1) — Pick vertikal -> Ayunan busur -> Estafet 6-DOF
  - "B" : Robot 2 (NED_2, Plane Level 2) — Terima estafet 6-DOF -> Ayunan busur -> Place vertikal

Protokol sinkronisasi via `customData` Supervisor:
  `<i>:SIAP`    (Robot A siap memegang tongkat di titik estafet)
  `<i>:GENGGAM` (Robot B sudah mencengkeram ujung bebas tongkat)
  `<i>:LEPAS`   (Robot A sudah membuka rahang & mundur aman)
  `<i>:SELESAI` (Robot B selesai meletakkan tongkat di zona target)

Mendukung studi komparasi metode IK `"dls"` vs `"jacobian"` (via `METHOD` atau env `IK_METHOD`)
dengan pencatatan metrik performa lengkap (galat posisi/orientasi, iterasi, waktu solver,
manipulabilitas Yoshikawa, condition number, usaha sendi, dan verifikasi fisik).
"""

import csv
import json
import os
import sys
import time
import numpy as np
from controller import Supervisor
from ik_solver import NiryoNedIK

# =============================================================================
# KONFIGURASI UTAMA SISTEM COBOT
# =============================================================================

METHOD = "dls"  # Default: "dls" atau "jacobian" (dapat dioverride env IK_METHOD)

# Dimensi fisik objek & lingkungan (sesuai worlds/niryo-ned-pnp.wbt)
ROD_HEIGHT = 0.080          # Tinggi tongkat silinder (8.0 cm)
GRIP_FROM_TOP = 0.015       # Jarak titik TCP dari ujung atas tongkat saat pick/place (1.5 cm)
PLANE_1_Z = 0.000           # Permukaan atas Plane Level 1
PLANE_2_Z = 0.140           # Permukaan atas Plane Level 2
TARGET_PAD_THICK = 0.005    # Ketebalan pelat warna zona target (0.5 cm)

# Titik & geometri serah-terima estafet di udara (di atas batas global x = 0.00)
# Tongkat 8 cm horizontal di X in [-0.040, +0.040], z = 0.380 m:
#   - Robot A (NED_1) memegang ujung -X di x = -0.025 m (arah gripper +X)
#   - Robot B (NED_2) memegang ujung +X di x = +0.025 m (arah gripper -X)
#   - Celah bersih antar-ujung rahang kedua gripper = 3.0 cm (bebas tabrakan)
HANDOFF_Z = 0.380
HANDOFF_A_HOLD = np.array([-0.025, 0.000, HANDOFF_Z], dtype=float)
HANDOFF_A_PRE = np.array([-0.095, 0.000, HANDOFF_Z], dtype=float)
HANDOFF_A_VERT = np.array([-0.095, 0.000, 0.300], dtype=float)

HANDOFF_B_GRIP = np.array([+0.025, 0.000, HANDOFF_Z], dtype=float)
HANDOFF_B_PRE = np.array([+0.095, 0.000, HANDOFF_Z], dtype=float)
HANDOFF_B_LIFT = np.array([+0.080, 0.000, 0.390], dtype=float)
HANDOFF_B_VERT = np.array([+0.080, 0.000, 0.310], dtype=float)

# Daftar 3 tugas estafet (urutan Green -> Red -> Blue optimal bebas tabrakan)
PICK_Z = PLANE_1_Z + (ROD_HEIGHT - GRIP_FROM_TOP)                 # 0.065 m
PRE_PICK_Z = PLANE_1_Z + ROD_HEIGHT + 0.065                       # 0.145 m
LIFT_Z = PLANE_1_Z + ROD_HEIGHT + 0.105                           # 0.185 m

PLACE_Z = PLANE_2_Z + TARGET_PAD_THICK + (ROD_HEIGHT - GRIP_FROM_TOP) + 0.002  # 0.212 m
PRE_PLACE_Z = PLANE_2_Z + TARGET_PAD_THICK + ROD_HEIGHT + 0.060                # 0.285 m

TASKS = [
    {
        "name": "Green Rod -> Green Area",
        "def_name": "GREEN_ROD",
        "pick":  [-0.54,  0.10, PICK_Z],
        "pre_pick": [-0.54, 0.10, PRE_PICK_Z],
        "lift":  [-0.54,  0.10, LIFT_Z],
        "place": [ 0.54,  0.14, PLACE_Z],
        "pre_place": [0.54, 0.14, PRE_PLACE_Z],
        "target_xy": [0.54, 0.14],
    },
    {
        "name": "Red Rod -> Red Area",
        "def_name": "RED_ROD",
        "pick":  [-0.54,  0.00, PICK_Z],
        "pre_pick": [-0.54, 0.00, PRE_PICK_Z],
        "lift":  [-0.54,  0.00, LIFT_Z],
        "place": [ 0.54,  0.00, PLACE_Z],
        "pre_place": [0.54, 0.00, PRE_PLACE_Z],
        "target_xy": [0.54, 0.00],
    },
    {
        "name": "Blue Rod -> Blue Area",
        "def_name": "BLUE_ROD",
        "pick":  [-0.54, -0.10, PICK_Z],
        "pre_pick": [-0.54, -0.10, PRE_PICK_Z],
        "lift":  [-0.54, -0.10, LIFT_Z],
        "place": [ 0.54, -0.14, PLACE_Z],
        "pre_place": [0.54, -0.14, PRE_PLACE_Z],
        "target_xy": [0.54, -0.14],
    },
]

# Posisi HOME natural bawaan inisialisasi Niryo Ned (semua sendi 0 rad)
# Karena NED_1 dan NED_2 sejajar (yaw = 0 deg), HOME [0..0] otomatis menghadap arah yang sama
HOME_JOINTS = np.zeros(6, dtype=float)

# Parameter motor, gripper, dan toleransi
MOTOR_VELOCITY = 0.75         # Kecepatan sendi lengan (rad/s)
GRIPPER_SPEED = 0.015         # Kecepatan rahang gripper (m/s)
GRIPPER_OPEN_POS = 0.01       # Bukaan penuh (~36 mm)
GRIPPER_CLOSE_POS = -0.01     # Jepit penuh untuk silinder 22 mm
GRASP_WAIT_STEPS = 50         # Jeda cengkeram mantap
RELEASE_WAIT_STEPS = 25       # Jeda buka rahang sebelum mundur
FINAL_REACH_THRESHOLD = 0.010 # Toleransi tiba di titik kunci (rad)
PATH_REACH_THRESHOLD = 0.035  # Toleransi lewat di titik lintasan halus (rad)
MAX_WAIT_STEPS = 260          # Batas tunggu per waypoint
IK_POS_TOL = 5e-4             # Toleransi galat posisi IK (0.5 mm)
IK_ROT_TOL = np.deg2rad(0.5)  # Toleransi galat orientasi IK 6-DOF (0.5 deg)


# =============================================================================
# TRANSFORMASI KOORDINAT FRAME DUNIA -> FRAME LOKAL BASIS ROBOT
# =============================================================================

class RobotFrameTransform:
    """Konversi posisi & rotasi 3D antara frame dunia Webots dan frame basis robot."""

    def __init__(self, base_pos, base_yaw):
        self.base_pos = np.asarray(base_pos, dtype=float)
        self.base_yaw = float(base_yaw)
        c, s = np.cos(-self.base_yaw), np.sin(-self.base_yaw)
        self.rot_world_to_robot = np.array([
            [c, -s, 0.0],
            [s,  c, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=float)

    def pos_to_local(self, p_world):
        return self.rot_world_to_robot @ (np.asarray(p_world, dtype=float) - self.base_pos)

    def rot_to_local(self, R_world):
        return self.rot_world_to_robot @ np.asarray(R_world, dtype=float)


# =============================================================================
# CONTROLLER UTAMA COBOT (PERAN A & PERAN B)
# =============================================================================

def detect_role(robot):
    """Tentukan peran robot ('A' atau 'B') dari controllerArgs atau nama robot."""
    if len(sys.argv) >= 2 and sys.argv[1].upper() in ("A", "B"):
        return sys.argv[1].upper()
    name = robot.getName().lower()
    return "B" if ("2" in name or "b" in name) else "A"


def extract_yaw_from_orientation(orient_9):
    """Ekstrak sudut rotasi yaw (sekitar sumbu Z) dari matriks 3x3 Supervisor."""
    R = np.asarray(orient_9, dtype=float).reshape(3, 3)
    return float(np.arctan2(R[1, 0], R[0, 0]))


def main():
    robot = Supervisor()
    timestep = int(robot.getBasicTimeStep())
    role = detect_role(robot)
    method = os.environ.get("IK_METHOD", METHOD).lower()
    auto_quit = os.environ.get("WEBOTS_AUTO_QUIT") == "1"

    self_node = robot.getSelf()
    peer_def = "NED_2" if role == "A" else "NED_1"
    peer_node = robot.getFromDef(peer_def)
    if self_node is None or peer_node is None:
        print(f"[ROBOT {role}] ERROR: Supervisor tidak menemukan node diri/partner ({peer_def}).", flush=True)
        return

    self_data_field = self_node.getField("customData")
    peer_data_field = peer_node.getField("customData")

    def set_msg(msg):
        self_data_field.setSFString(msg)

    def get_peer_msg():
        return peer_data_field.getSFString()

    # Reset protokol sinkronisasi di awal simulasi
    set_msg("INIT")

    # Baca pose basis robot langsung dari Supervisor untuk transformasi koordinat
    base_pos = np.array(self_node.getPosition(), dtype=float)
    base_yaw = extract_yaw_from_orientation(self_node.getOrientation())
    frame = RobotFrameTransform(base_pos, base_yaw)

    # Inisialisasi 6 motor & sensor sendi lengan
    motors = []
    sensors = []
    for i in range(1, 7):
        motor = robot.getDevice(f"joint_{i}")
        motor.setVelocity(min(MOTOR_VELOCITY, motor.getMaxVelocity()))
        motors.append(motor)

        sensor = robot.getDevice(f"joint_{i}_sensor")
        sensor.enable(timestep)
        sensors.append(sensor)

    # Inisialisasi gripper kiri & kanan
    gripper_left = robot.getDevice("gripper::left")
    gripper_right = robot.getDevice("gripper::right")
    for g in (gripper_left, gripper_right):
        if g is not None:
            g.setVelocity(GRIPPER_SPEED)

    def set_gripper(open_gripper=True):
        pos = GRIPPER_OPEN_POS if open_gripper else GRIPPER_CLOSE_POS
        if gripper_left is not None:
            gripper_left.setPosition(pos)
        if gripper_right is not None:
            gripper_right.setPosition(pos)

    def get_joints():
        return np.array([s.getValue() for s in sensors], dtype=float)

    def set_joints(q_cmd):
        for motor, val in zip(motors, q_cmd):
            motor.setPosition(float(val))

    def get_rod_pose(def_name):
        node = robot.getFromDef(def_name)
        if node is None:
            return None, None
        pos = np.array(node.getPosition(), dtype=float)
        R = np.array(node.getOrientation(), dtype=float).reshape(3, 3)
        # Sumbu vertikal lokal silinder adalah kolom Z (R[:, 2])
        tilt_deg = float(np.rad2deg(np.arccos(np.clip(abs(R[2, 2]), 0.0, 1.0))))
        return pos, tilt_deg

    # Orientasi dunia untuk estafet horizontal:
    #   Robot A mengarah +X, Robot B mengarah -X (saling berhadapan)
    R_world_posX = NiryoNedIK.make_approach_rotation([1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    R_world_negX = NiryoNedIK.make_approach_rotation([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    R_local_A_ho = frame.rot_to_local(R_world_posX)
    R_local_B_ho = frame.rot_to_local(R_world_negX)

    ik = NiryoNedIK()
    metrics_log = []
    physical_checks = []
    start_sim_time = robot.getTime()
    q_home = HOME_JOINTS.copy()

    # Langkah awal sinkronisasi sensor, gripper, dan posisi HOME natural [0..0]
    robot.step(timestep)
    set_gripper(open_gripper=True)
    set_joints(q_home)
    robot.step(timestep)

    print(
        f"[ROBOT {role}] Aktif | Metode: {method.upper()} | "
        f"Base: {np.round(base_pos, 3).tolist()} | Yaw: {np.rad2deg(base_yaw):.1f} deg",
        flush=True,
    )

    # =========================================================================
    # FUNGSI BANTU GERAK & EKSEKUSI LINTASAN KARTESIAN
    # =========================================================================

    def solve_and_log(target_pos_local, target_rot_local, ik_mode, task_name, phase_label, q_ref):
        t0 = time.perf_counter()
        if ik_mode == "3DOF_VERT":
            q_sol, ok, pos_err, iters, min_w, max_c = ik.solve_ik_vertical(
                target_pos_local, q_ref, method=method, tol=IK_POS_TOL
            )
            rot_err_deg = 0.0
        else:
            q_sol, ok, pos_err, rot_err, iters, min_w, max_c = ik.solve_ik_6dof(
                target_pos_local, target_rot_local, q_ref,
                method=method, pos_tol=IK_POS_TOL, rot_tol=IK_ROT_TOL
            )
            rot_err_deg = float(np.rad2deg(rot_err))
        solve_ms = (time.perf_counter() - t0) * 1000.0

        dq = q_sol - q_ref
        record = {
            "robot": role,
            "method": method,
            "task": task_name,
            "phase": phase_label,
            "ik_mode": ik_mode,
            "ok": bool(ok),
            "pos_err_mm": float(pos_err * 1000.0),
            "rot_err_deg": rot_err_deg,
            "iters": int(iters),
            "solve_ms": float(solve_ms),
            "min_manip": float(min_w),
            "max_cond": float(max_c),
            "dq_norm_rad": float(np.linalg.norm(dq)),
            "dq_max_rad": float(np.max(np.abs(dq))),
        }
        metrics_log.append(record)
        return q_sol, ok, record

    def wait_steps_sim(steps):
        for _ in range(steps):
            if robot.step(timestep) == -1:
                return False
        return True

    def move_to_joints(q_target, threshold=FINAL_REACH_THRESHOLD, max_steps=MAX_WAIT_STEPS):
        set_joints(q_target)
        for _ in range(max_steps):
            if robot.step(timestep) == -1:
                return False
            if float(np.linalg.norm(get_joints() - q_target)) < threshold:
                return True
        return True

    def execute_waypoints(waypoints, ik_mode, task_name, phase_label):
        """
        Menyelesaikan IK & mengeksekusi serangkaian waypoint Kartesian [(p_local, R_local), ...].
        Waypoint antara memakai threshold longgar agar gerak mulus; waypoint terakhir presisi penuh.
        """
        q_ref = get_joints()
        n = len(waypoints)
        for idx, (p_loc, R_loc) in enumerate(waypoints):
            is_last = (idx == n - 1)
            q_sol, ok, rec = solve_and_log(p_loc, R_loc, ik_mode, task_name, phase_label, q_ref)
            if is_last or not ok:
                rot_str = f" | RotErr: {rec['rot_err_deg']:4.2f} deg" if ik_mode == "6DOF_FULL" else ""
                print(
                    f"[ROBOT {role} | {task_name} | {phase_label:12s} | {ik_mode}] "
                    f"OK: {str(ok):5s} | Iter: {rec['iters']:3d} | "
                    f"PosErr: {rec['pos_err_mm']:5.2f} mm{rot_str} | "
                    f"Manip: {rec['min_manip']:.5f} | Cond: {rec['max_cond']:6.1f}",
                    flush=True,
                )
            if not ok:
                print(f"[ROBOT {role}] [ABORT] IK gagal pada {phase_label}!", flush=True)
                return False
            thr = FINAL_REACH_THRESHOLD if is_last else PATH_REACH_THRESHOLD
            if not move_to_joints(q_sol, threshold=thr):
                return False
            q_ref = q_sol
        return True

    def wait_for_peer(expected_msg, timeout_steps=8000):
        for _ in range(timeout_steps):
            if robot.step(timestep) == -1:
                return False
            msg = get_peer_msg()
            if msg == expected_msg:
                return True
            if msg == "ABORT":
                return False
        print(f"[ROBOT {role}] [TIMEOUT] Menunggu pesan '{expected_msg}' dari {peer_def}.", flush=True)
        return False

    # =========================================================================
    # FUNGSI EVALUASI & EKSPOR PERFORMA (JACOBIAN MURNI VS DLS)
    # =========================================================================

    def summarize_group(records):
        if not records:
            return None
        total = len(records)
        ok_cnt = sum(1 for r in records if r["ok"])
        return {
            "count": total,
            "converged": ok_cnt,
            "success_rate_pct": round(100.0 * ok_cnt / total, 2),
            "pos_err_mean_mm": round(float(np.mean([r["pos_err_mm"] for r in records])), 4),
            "pos_err_max_mm": round(float(np.max([r["pos_err_mm"] for r in records])), 4),
            "pos_err_std_mm": round(float(np.std([r["pos_err_mm"] for r in records])), 4),
            "rot_err_mean_deg": round(float(np.mean([r["rot_err_deg"] for r in records])), 4),
            "rot_err_max_deg": round(float(np.max([r["rot_err_deg"] for r in records])), 4),
            "iters_mean": round(float(np.mean([r["iters"] for r in records])), 2),
            "iters_max": int(np.max([r["iters"] for r in records])),
            "solve_mean_ms": round(float(np.mean([r["solve_ms"] for r in records])), 3),
            "manip_min": round(float(np.min([r["min_manip"] for r in records])), 6),
            "manip_mean": round(float(np.mean([r["min_manip"] for r in records])), 6),
            "cond_mean": round(float(np.mean([r["max_cond"] for r in records])), 2),
            "cond_max": round(float(np.max([r["max_cond"] for r in records])), 2),
            "total_dq_rad": round(float(np.sum([r["dq_norm_rad"] for r in records])), 3),
            "max_step_dq_rad": round(float(np.max([r["dq_max_rad"] for r in records])), 4),
        }

    def export_and_print_summary(success_all):
        sim_elapsed = robot.getTime() - start_sim_time
        rec_all = summarize_group(metrics_log)
        rec_3dof = summarize_group([r for r in metrics_log if r["ik_mode"] == "3DOF_VERT"])
        rec_6dof = summarize_group([r for r in metrics_log if r["ik_mode"] == "6DOF_FULL"])

        print(f"\n================ RINGKASAN PERFORMA ROBOT {role} ({method.upper()}) ================", flush=True)
        print(f"Status Misi             : {'BERHASIL' if success_all else 'GAGAL'}", flush=True)
        print(f"Durasi Simulasi         : {sim_elapsed:.2f} detik", flush=True)
        if rec_all:
            print(f"Total Waypoint Konvergen: {rec_all['converged']} / {rec_all['count']} ({rec_all['success_rate_pct']:.1f}%)", flush=True)
            print(f"Galat Posisi (Mean/Max) : {rec_all['pos_err_mean_mm']:.3f} mm / {rec_all['pos_err_max_mm']:.3f} mm", flush=True)
            print(f"Iterasi IK (Mean/Max)   : {rec_all['iters_mean']:.2f} / {rec_all['iters_max']}", flush=True)
            print(f"Waktu Solver Rata-rata  : {rec_all['solve_mean_ms']:.3f} ms/waypoint", flush=True)
            print(f"Total Usaha Sendi (dQ)  : {rec_all['total_dq_rad']:.3f} rad (maks langkah {rec_all['max_step_dq_rad']:.3f} rad)", flush=True)
        if rec_3dof:
            print(
                f"  [3-DOF Vertikal] Konvergen {rec_3dof['converged']}/{rec_3dof['count']} | "
                f"PosErr {rec_3dof['pos_err_mean_mm']:.3f} mm | Iter {rec_3dof['iters_mean']:.1f} | "
                f"ManipMin {rec_3dof['manip_min']:.5f} | CondMax {rec_3dof['cond_max']:.1f}",
                flush=True,
            )
        if rec_6dof:
            print(
                f"  [6-DOF Estafet ] Konvergen {rec_6dof['converged']}/{rec_6dof['count']} | "
                f"PosErr {rec_6dof['pos_err_mean_mm']:.3f} mm | RotErr {rec_6dof['rot_err_mean_deg']:.3f} deg | "
                f"Iter {rec_6dof['iters_mean']:.1f} | ManipMin {rec_6dof['manip_min']:.5f} | CondMax {rec_6dof['cond_max']:.1f}",
                flush=True,
            )
        print("=========================================================================\n", flush=True)

        # Ekspor metrik ke CSV & JSON di folder results/ untuk bahan tabel/grafik laporan
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
        os.makedirs(out_dir, exist_ok=True)
        summary_payload = {
            "robot": role,
            "method": method,
            "success": success_all,
            "sim_duration_s": round(sim_elapsed, 3),
            "overall": rec_all,
            "mode_3dof_vertical": rec_3dof,
            "mode_6dof_handoff": rec_6dof,
            "physical_checks": physical_checks,
        }
        json_path = os.path.join(out_dir, f"eval_{method}_robot_{role}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)

        csv_path = os.path.join(out_dir, f"waypoints_{method}_robot_{role}.csv")
        if metrics_log:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(metrics_log[0].keys()))
                writer.writeheader()
                writer.writerows(metrics_log)

    # =========================================================================
    # SIKLUS EKSEKUSI ROBOT A (PICK -> ARC -> ESTAFET 6-DOF)
    # =========================================================================

    success_all = True

    if role == "A":
        p_avert_loc = frame.pos_to_local(HANDOFF_A_VERT)
        R_avert_loc = ik.make_vertical_down_rotation(p_avert_loc)
        p_apre_loc = frame.pos_to_local(HANDOFF_A_PRE)
        p_ahold_loc = frame.pos_to_local(HANDOFF_A_HOLD)

        for idx, task in enumerate(TASKS):
            tname = task["name"]
            rod_def = task["def_name"]
            print(f"\n[ROBOT A] === Mulai Tugas {idx + 1}/3: {tname} ===", flush=True)

            rod_init_pos, _ = get_rod_pose(rod_def)
            p_pre_loc = frame.pos_to_local(task["pre_pick"])
            p_pick_loc = frame.pos_to_local(task["pick"])
            p_lift_loc = frame.pos_to_local(task["lift"])

            # 1. Buka gripper dan bergerak ke PRE_PICK -> turun lurus ke PICK (3-DOF vertikal)
            set_gripper(open_gripper=True)
            if not execute_waypoints([(p_pre_loc, None)], "3DOF_VERT", tname, "PRE_PICK"):
                success_all = False
                break
            line_down = ik.plan_cartesian_line(p_pre_loc, np.eye(3), p_pick_loc, np.eye(3), num_steps=4)
            if not execute_waypoints(line_down, "3DOF_VERT", tname, "PICK"):
                success_all = False
                break

            # 2. Cengkeram tongkat
            set_gripper(open_gripper=False)
            if not wait_steps_sim(GRASP_WAIT_STEPS):
                return

            # 3. Angkat lurus vertikal (LIFT) & verifikasi fisik angkat
            line_up = ik.plan_cartesian_line(p_pick_loc, np.eye(3), p_lift_loc, np.eye(3), num_steps=4)
            if not execute_waypoints(line_up, "3DOF_VERT", tname, "LIFT"):
                success_all = False
                break

            rod_lift_pos, _ = get_rod_pose(rod_def)
            if rod_lift_pos is not None and rod_init_pos is not None:
                lifted_mm = float((rod_lift_pos[2] - rod_init_pos[2]) * 1000.0)
                print(f"  [CEK ANGKAT] {rod_def} naik {lifted_mm:.1f} mm (z={rod_lift_pos[2]:.3f} m)", flush=True)
                physical_checks.append({"task": tname, "check": "LIFT", "lifted_mm": round(lifted_mm, 1), "ok": lifted_mm >= 50.0})
                if lifted_mm < 50.0:
                    print(f"  [GAGAL] {rod_def} gagal terangkat!", flush=True)
                    success_all = False
                    break

            # 4. Ayunan busur Kartesian menjaga gripper tetap menghadap ke bawah -> A_VERT
            R_lift_loc = ik.make_vertical_down_rotation(p_lift_loc)
            arc_wps = ik.plan_cartesian_arc(
                p_lift_loc, R_lift_loc, p_avert_loc, R_avert_loc,
                num_steps=8, arc_lift=0.04, min_radius=0.20,
            )
            if not execute_waypoints(arc_wps, "3DOF_VERT", tname, "ARC_CARRY"):
                success_all = False
                break

            # 5. Fase Estafet 6-DOF (Jacobian Utuh 6x6): Pitch ke horizontal (+X) -> A_PRE
            pitch_wps = ik.plan_cartesian_line(p_avert_loc, R_avert_loc, p_apre_loc, R_local_A_ho, num_steps=5)
            if not execute_waypoints(pitch_wps, "6DOF_FULL", tname, "PITCH_HO"):
                success_all = False
                break

            # 6. Geser lurus horizontal ke titik serah-terima A_HOLD -> kirim sinyal SIAP
            in_wps = ik.plan_cartesian_line(p_apre_loc, R_local_A_ho, p_ahold_loc, R_local_A_ho, num_steps=4)
            if not execute_waypoints(in_wps, "6DOF_FULL", tname, "HO_EXTEND"):
                success_all = False
                break

            if not wait_steps_sim(10):
                return
            rod_ho_pos, _ = get_rod_pose(rod_def)
            print(f"[ROBOT A] Tongkat di titik estafet {np.round(rod_ho_pos, 3).tolist()} -> kirim '{idx}:SIAP'", flush=True)
            set_msg(f"{idx}:SIAP")

            # 7. Tahan tongkat sampai Robot B menggenggam & mengirim GENGGAM
            if not wait_for_peer(f"{idx}:GENGGAM"):
                success_all = False
                break

            # 8. Buka rahang Robot A, mundur lurus horizontal ke A_PRE -> kirim sinyal LEPAS
            set_gripper(open_gripper=True)
            if not wait_steps_sim(RELEASE_WAIT_STEPS):
                return
            out_wps = ik.plan_cartesian_line(p_ahold_loc, R_local_A_ho, p_apre_loc, R_local_A_ho, num_steps=4)
            if not execute_waypoints(out_wps, "6DOF_FULL", tname, "HO_RETRACT"):
                success_all = False
                break

            rod_after_pos, _ = get_rod_pose(rod_def)
            if rod_ho_pos is not None and rod_after_pos is not None:
                drop_mm = float((rod_ho_pos[2] - rod_after_pos[2]) * 1000.0)
                print(f"  [CEK ESTAFET] {rod_def} posisi {np.round(rod_after_pos, 3).tolist()} | Penurunan Z: {drop_mm:+.1f} mm", flush=True)
                physical_checks.append({"task": tname, "check": "HANDOFF", "drop_mm": round(drop_mm, 1), "ok": abs(drop_mm) <= 20.0})
                if drop_mm > 25.0:
                    print(f"  [GAGAL] {rod_def} terjatuh saat estafet!", flush=True)
                    success_all = False
                    break

            set_msg(f"{idx}:LEPAS")
            print(f"[ROBOT A] Kirim '{idx}:LEPAS', kembali standby menunggu '{idx}:SELESAI'", flush=True)

            # 9. Kembali ke posisi HOME aman sambil menunggu Robot B menyelesaikan peletakan
            if not move_to_joints(q_home):
                return
            if not wait_for_peer(f"{idx}:SELESAI"):
                success_all = False
                break

        move_to_joints(q_home)
        export_and_print_summary(success_all)
        set_msg("ALL_DONE" if success_all else "ABORT")

    # =========================================================================
    # SIKLUS EKSEKUSI ROBOT B (ESTAFET 6-DOF -> ARC -> PLACE VERTIKAL)
    # =========================================================================

    else:
        p_bpre_loc = frame.pos_to_local(HANDOFF_B_PRE)
        p_bgrip_loc = frame.pos_to_local(HANDOFF_B_GRIP)
        p_blift_loc = frame.pos_to_local(HANDOFF_B_LIFT)
        p_bvert_loc = frame.pos_to_local(HANDOFF_B_VERT)
        R_bvert_loc = ik.make_vertical_down_rotation(p_bvert_loc)

        for idx, task in enumerate(TASKS):
            tname = task["name"]
            rod_def = task["def_name"]

            # 1. Tunggu Robot A siap memegang tongkat di titik estafet
            set_gripper(open_gripper=True)
            if not wait_for_peer(f"{idx}:SIAP"):
                success_all = False
                break

            print(f"\n[ROBOT B] === Terima Estafet {idx + 1}/3: {tname} ===", flush=True)

            # 2. Fase Estafet 6-DOF (Jacobian Utuh 6x6): Posisi siap B_PRE -> maju lurus ke B_GRIP
            if not execute_waypoints([(p_bpre_loc, R_local_B_ho)], "6DOF_FULL", tname, "HO_PRE"):
                success_all = False
                break
            in_wps = ik.plan_cartesian_line(p_bpre_loc, R_local_B_ho, p_bgrip_loc, R_local_B_ho, num_steps=4)
            if not execute_waypoints(in_wps, "6DOF_FULL", tname, "HO_APPROACH"):
                success_all = False
                break

            # 3. Cengkeram ujung bebas tongkat -> kirim sinyal GENGGAM
            set_gripper(open_gripper=False)
            if not wait_steps_sim(GRASP_WAIT_STEPS):
                return
            set_msg(f"{idx}:GENGGAM")
            print(f"[ROBOT B] Tongkat tergenggam -> kirim '{idx}:GENGGAM', tunggu '{idx}:LEPAS'", flush=True)

            # 4. Tunggu Robot A melepas & mundur aman
            if not wait_for_peer(f"{idx}:LEPAS"):
                success_all = False
                break

            # 5. Tarik mundur halus & tegakkan tongkat (Pitch 6-DOF ke vertikal bawah)
            lift_wps = ik.plan_cartesian_line(p_bgrip_loc, R_local_B_ho, p_blift_loc, R_local_B_ho, num_steps=3)
            if not execute_waypoints(lift_wps, "6DOF_FULL", tname, "HO_TAKE"):
                success_all = False
                break
            pitch_wps = ik.plan_cartesian_line(p_blift_loc, R_local_B_ho, p_bvert_loc, R_bvert_loc, num_steps=5)
            if not execute_waypoints(pitch_wps, "6DOF_FULL", tname, "PITCH_VERT"):
                success_all = False
                break

            # 6. Ayunan busur Kartesian menjaga gripper tetap menghadap ke bawah -> PRE_PLACE
            p_pplc_loc = frame.pos_to_local(task["pre_place"])
            p_plc_loc = frame.pos_to_local(task["place"])
            R_pplc_loc = ik.make_vertical_down_rotation(p_pplc_loc)
            arc_wps = ik.plan_cartesian_arc(
                p_bvert_loc, R_bvert_loc, p_pplc_loc, R_pplc_loc,
                num_steps=8, arc_lift=0.06, min_radius=0.20,
            )
            if not execute_waypoints(arc_wps, "3DOF_VERT", tname, "ARC_CARRY"):
                success_all = False
                break

            # 7. Turun lurus vertikal ke PLACE -> lepas -> naik lurus ke RETRACT
            down_wps = ik.plan_cartesian_line(p_pplc_loc, np.eye(3), p_plc_loc, np.eye(3), num_steps=4)
            if not execute_waypoints(down_wps, "3DOF_VERT", tname, "PLACE"):
                success_all = False
                break

            set_gripper(open_gripper=True)
            if not wait_steps_sim(RELEASE_WAIT_STEPS):
                return

            up_wps = ik.plan_cartesian_line(p_plc_loc, np.eye(3), p_pplc_loc, np.eye(3), num_steps=4)
            if not execute_waypoints(up_wps, "3DOF_VERT", tname, "RETRACT"):
                success_all = False
                break

            # 8. Verifikasi fisik peletakan (galat XY & ketegakan tongkat)
            if not wait_steps_sim(15):
                return
            rod_end_pos, tilt_deg = get_rod_pose(rod_def)
            if rod_end_pos is not None:
                tgt_xy = np.array(task["target_xy"], dtype=float)
                err_xy_mm = float(np.linalg.norm(rod_end_pos[:2] - tgt_xy) * 1000.0)
                ok_place = (err_xy_mm <= 35.0) and (tilt_deg <= 15.0)
                print(
                    f"  [CEK TARUH] {rod_def} di {np.round(rod_end_pos, 4).tolist()} | "
                    f"Galat XY: {err_xy_mm:.1f} mm | Kemiringan: {tilt_deg:.1f} deg",
                    flush=True,
                )
                physical_checks.append({
                    "task": tname,
                    "check": "PLACE",
                    "err_xy_mm": round(err_xy_mm, 1),
                    "tilt_deg": round(tilt_deg, 1),
                    "ok": ok_place,
                })
                if not ok_place:
                    print(f"  [GAGAL] {rod_def} melenceng atau roboh!", flush=True)
                    success_all = False
                    break

            # 9. Kembali HOME & kirim sinyal SELESAI
            if not move_to_joints(q_home):
                return
            set_msg(f"{idx}:SELESAI")
            print(f"[ROBOT B] Selesai tugas {idx + 1}/3 -> kirim '{idx}:SELESAI'", flush=True)

        move_to_joints(q_home)
        export_and_print_summary(success_all)
        set_msg("ALL_DONE" if success_all else "ABORT")

        # Tunggu Robot A selesai kembali HOME & mencetak/mengekspor ringkasan sebelum auto_quit
        if auto_quit:
            wait_for_peer("ALL_DONE", timeout_steps=500)
            wait_steps_sim(10)
            robot.simulationQuit(0 if success_all else 1)
            return

    # Biarkan simulasi tetap hidup (mode interaktif)
    while robot.step(timestep) != -1:
        if auto_quit and role == "A" and get_peer_msg() in ("ALL_DONE", "ABORT"):
            wait_steps_sim(10)
            break


if __name__ == "__main__":
    main()
