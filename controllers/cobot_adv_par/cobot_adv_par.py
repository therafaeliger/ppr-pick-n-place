"""
cobot_adv_par.py
================
Controller kolaborasi 2 robot Niryo Ned versi PARALEL (Pipelined Cobot Handoff)
pada simulator Webots R2025a untuk efisiensi waktu siklus total.

Berbeda dengan controller sekuensial (`niryo_ned_pnp`), kedua robot bekerja bersamaan:
  - Saat Robot A mengambil tongkat 1, Robot B sudah bersiaga di posisi pra-estafet (`HO_PRE`).
  - Begitu estafet 1 selesai (`LEPAS`), Robot A LANGSUNG kembali mengambil tongkat 2
    sementara Robot B secara paralel membawa & meletakkan tongkat 1 ke zona warna.
  - Begitu Robot B selesai meletakkan tongkat 1 (`SELESAI`), Robot B LANGSUNG mengayun
    kembali ke `HO_PRE` secara paralel sementara Robot A membawa tongkat 2 ke estafet.

Protokol sinkronisasi bebas-deadlock via `customData` Supervisor:
  `<i>:TUNGGU`  (Robot B sudah siaga di HO_PRE untuk tongkat ke-i)
  `<i>:SIAP`    (Robot A memegang tongkat ke-i di titik estafet)
  `<i>:GENGGAM` (Robot B sudah mencengkeram ujung bebas tongkat ke-i)
  `<i>:LEPAS`   (Robot A sudah melepas & mundur aman dari zona estafet)
  `<i>:BAWA`    (Robot B sudah keluar dari zona estafet menuju zona target)
  `<i>:SELESAI` (Robot B selesai meletakkan tongkat ke-i)

Mendukung komparasi metode IK `"dls"` vs `"jacobian"` (via `METHOD` atau env `IK_METHOD`),
lengkap dengan metrik utilisasi waktu paralel (active vs idle) dan ekspor JSON/CSV.
"""

import csv
import json
import os
import sys
import time
import numpy as np
from controller import Supervisor
from ik_solver_par import NiryoNedIK

# =============================================================================
# KONFIGURASI UTAMA SISTEM COBOT PARALEL
# =============================================================================

METHOD = "dls"  # Default: "dls" atau "jacobian" (dapat dioverride env IK_METHOD)

# Dimensi fisik objek & lingkungan (sesuai world 2-level)
ROD_HEIGHT = 0.080
GRIP_FROM_TOP = 0.015
PLANE_1_Z = 0.000
PLANE_2_Z = 0.140
TARGET_PAD_THICK = 0.005

# Titik & geometri serah-terima estafet di udara (bebas tabrakan)
# Saat Robot B menunggu di HANDOFF_B_PRE (+0.095), ujung rahang B (+0.085)
# berjarak aman 4.5 cm dari ujung bebas tongkat (+0.040) saat Robot A di HANDOFF_A_HOLD.
HANDOFF_Z = 0.380
HANDOFF_A_HOLD = np.array([-0.025, 0.000, HANDOFF_Z], dtype=float)
HANDOFF_A_PRE = np.array([-0.095, 0.000, HANDOFF_Z], dtype=float)
HANDOFF_A_VERT = np.array([-0.095, 0.000, 0.300], dtype=float)

HANDOFF_B_GRIP = np.array([+0.025, 0.000, HANDOFF_Z], dtype=float)
HANDOFF_B_PRE = np.array([+0.095, 0.000, HANDOFF_Z], dtype=float)
HANDOFF_B_LIFT = np.array([+0.080, 0.000, 0.390], dtype=float)
HANDOFF_B_VERT = np.array([+0.080, 0.000, 0.310], dtype=float)

# Daftar 3 tugas estafet (urutan Green -> Red -> Blue)
PICK_Z = PLANE_1_Z + (ROD_HEIGHT - GRIP_FROM_TOP)                 # 0.065 m
PRE_PICK_Z = PLANE_1_Z + ROD_HEIGHT + 0.065                       # 0.145 m
LIFT_Z = PLANE_1_Z + ROD_HEIGHT + 0.105                           # 0.185 m

PLACE_Z = PLANE_2_Z + TARGET_PAD_THICK + (ROD_HEIGHT - GRIP_FROM_TOP) + 0.002  # 0.212 m
PRE_PLACE_Z = PLANE_2_Z + TARGET_PAD_THICK + ROD_HEIGHT + 0.060                # 0.285 m

TASKS = [
    {
        "name": "Green Rod -> Green Area",
        "def_name": "GREEN_ROD",
        "pick": [-0.54, 0.10, PICK_Z],
        "pre_pick": [-0.54, 0.10, PRE_PICK_Z],
        "lift": [-0.54, 0.10, LIFT_Z],
        "place": [0.54, 0.14, PLACE_Z],
        "pre_place": [0.54, 0.14, PRE_PLACE_Z],
        "target_xy": [0.54, 0.14],
    },
    {
        "name": "Red Rod -> Red Area",
        "def_name": "RED_ROD",
        "pick": [-0.54, 0.00, PICK_Z],
        "pre_pick": [-0.54, 0.00, PRE_PICK_Z],
        "lift": [-0.54, 0.00, LIFT_Z],
        "place": [0.54, 0.00, PLACE_Z],
        "pre_place": [0.54, 0.00, PRE_PLACE_Z],
        "target_xy": [0.54, 0.00],
    },
    {
        "name": "Blue Rod -> Blue Area",
        "def_name": "BLUE_ROD",
        "pick": [-0.54, -0.10, PICK_Z],
        "pre_pick": [-0.54, -0.10, PRE_PICK_Z],
        "lift": [-0.54, -0.10, LIFT_Z],
        "place": [0.54, -0.14, PLACE_Z],
        "pre_place": [0.54, -0.14, PRE_PLACE_Z],
        "target_xy": [0.54, -0.14],
    },
]

# Posisi HOME natural bawaan inisialisasi Niryo Ned (semua sendi 0 rad)
HOME_JOINTS = np.zeros(6, dtype=float)

# Parameter motor, gripper, dan toleransi (identik dengan versi sekuensial agar adil saat komparasi)
MOTOR_VELOCITY = 0.75
GRIPPER_SPEED = 0.015
GRIPPER_OPEN_POS = 0.01
GRIPPER_CLOSE_POS = -0.01
GRASP_WAIT_STEPS = 50
RELEASE_WAIT_STEPS = 25
FINAL_REACH_THRESHOLD = 0.010
PATH_REACH_THRESHOLD = 0.035
MAX_WAIT_STEPS = 260
IK_POS_TOL = 5e-4
IK_ROT_TOL = np.deg2rad(0.5)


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


def detect_role(robot):
    if len(sys.argv) >= 2 and sys.argv[1].upper() in ("A", "B"):
        return sys.argv[1].upper()
    name = robot.getName().lower()
    return "B" if ("2" in name or "b" in name) else "A"


def extract_yaw_from_orientation(orient_9):
    R = np.asarray(orient_9, dtype=float).reshape(3, 3)
    return float(np.arctan2(R[1, 0], R[0, 0]))


# =============================================================================
# CONTROLLER UTAMA COBOT PARALEL (PERAN A & PERAN B)
# =============================================================================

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
        print(f"[PAR ROBOT {role}] ERROR: Supervisor tidak menemukan node diri/partner ({peer_def}).", flush=True)
        return

    self_data_field = self_node.getField("customData")
    peer_data_field = peer_node.getField("customData")

    def set_msg(msg):
        self_data_field.setSFString(msg)

    def get_peer_msg():
        return peer_data_field.getSFString()

    set_msg("INIT")

    base_pos = np.array(self_node.getPosition(), dtype=float)
    base_yaw = extract_yaw_from_orientation(self_node.getOrientation())
    frame = RobotFrameTransform(base_pos, base_yaw)

    motors = []
    sensors = []
    for i in range(1, 7):
        motor = robot.getDevice(f"joint_{i}")
        motor.setVelocity(min(MOTOR_VELOCITY, motor.getMaxVelocity()))
        motors.append(motor)

        sensor = robot.getDevice(f"joint_{i}_sensor")
        sensor.enable(timestep)
        sensors.append(sensor)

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
        tilt_deg = float(np.rad2deg(np.arccos(np.clip(abs(R[2, 2]), 0.0, 1.0))))
        return pos, tilt_deg

    R_world_posX = NiryoNedIK.make_approach_rotation([1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    R_world_negX = NiryoNedIK.make_approach_rotation([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    R_local_A_ho = frame.rot_to_local(R_world_posX)
    R_local_B_ho = frame.rot_to_local(R_world_negX)

    ik = NiryoNedIK()
    metrics_log = []
    physical_checks = []
    wait_time_s = 0.0
    start_sim_time = robot.getTime()
    q_home = HOME_JOINTS.copy()

    robot.step(timestep)
    set_gripper(open_gripper=True)
    set_joints(q_home)
    robot.step(timestep)

    print(
        f"[PAR ROBOT {role}] Aktif (MODE PARALEL) | Metode: {method.upper()} | "
        f"Base: {np.round(base_pos, 3).tolist()} | Yaw: {np.rad2deg(base_yaw):.1f} deg",
        flush=True,
    )

    # =========================================================================
    # FUNGSI BANTU GERAK & SINKRONISASI PARALEL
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
            "mode": "parallel",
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
        q_ref = get_joints()
        n = len(waypoints)
        for idx, (p_loc, R_loc) in enumerate(waypoints):
            is_last = (idx == n - 1)
            q_sol, ok, rec = solve_and_log(p_loc, R_loc, ik_mode, task_name, phase_label, q_ref)
            if is_last or not ok:
                rot_str = f" | RotErr: {rec['rot_err_deg']:4.2f} deg" if ik_mode == "6DOF_FULL" else ""
                print(
                    f"[PAR {role} | {task_name} | {phase_label:12s} | {ik_mode}] "
                    f"OK: {str(ok):5s} | Iter: {rec['iters']:3d} | "
                    f"PosErr: {rec['pos_err_mm']:5.2f} mm{rot_str} | "
                    f"Manip: {rec['min_manip']:.5f} | Cond: {rec['max_cond']:6.1f}",
                    flush=True,
                )
            if not ok:
                print(f"[PAR ROBOT {role}] [ABORT] IK gagal pada {phase_label}!", flush=True)
                return False
            thr = FINAL_REACH_THRESHOLD if is_last else PATH_REACH_THRESHOLD
            if not move_to_joints(q_sol, threshold=thr):
                return False
            q_ref = q_sol
        return True

    def wait_until(predicate, desc, timeout_steps=8000):
        """Tunggu kondisi sinkronisasi partner sambil mencatat waktu tunggu (idle)."""
        nonlocal wait_time_s
        for _ in range(timeout_steps):
            msg = get_peer_msg()
            if msg == "ABORT":
                return False
            if predicate(msg):
                return True
            if robot.step(timestep) == -1:
                return False
            wait_time_s += timestep / 1000.0
        print(f"[PAR ROBOT {role}] [TIMEOUT] Menunggu kondisi: {desc} (terakhir: '{get_peer_msg()}').", flush=True)
        return False

    # =========================================================================
    # EVALUASI & EKSPOR PERFORMA (TERMASUK UTILISASI PARALEL)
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
        active_s = max(0.0, sim_elapsed - wait_time_s)
        util_pct = (100.0 * active_s / sim_elapsed) if sim_elapsed > 1e-6 else 0.0

        rec_all = summarize_group(metrics_log)
        rec_3dof = summarize_group([r for r in metrics_log if r["ik_mode"] == "3DOF_VERT"])
        rec_6dof = summarize_group([r for r in metrics_log if r["ik_mode"] == "6DOF_FULL"])

        print(f"\n============= RINGKASAN PERFORMA PARALEL ROBOT {role} ({method.upper()}) =============", flush=True)
        print(f"Status Misi             : {'BERHASIL' if success_all else 'GAGAL'}", flush=True)
        print(f"Durasi Total Simulasi   : {sim_elapsed:.2f} detik (Aktif: {active_s:.2f} s | Tunggu: {wait_time_s:.2f} s | Utilisasi: {util_pct:.1f}%)", flush=True)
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
        print("===============================================================================\n", flush=True)

        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
        os.makedirs(out_dir, exist_ok=True)
        summary_payload = {
            "robot": role,
            "mode": "parallel",
            "method": method,
            "success": success_all,
            "sim_duration_s": round(sim_elapsed, 3),
            "active_time_s": round(active_s, 3),
            "wait_time_s": round(wait_time_s, 3),
            "utilization_pct": round(util_pct, 2),
            "overall": rec_all,
            "mode_3dof_vertical": rec_3dof,
            "mode_6dof_handoff": rec_6dof,
            "physical_checks": physical_checks,
        }
        json_path = os.path.join(out_dir, f"eval_par_{method}_robot_{role}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)

        csv_path = os.path.join(out_dir, f"waypoints_par_{method}_robot_{role}.csv")
        if metrics_log:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(metrics_log[0].keys()))
                writer.writeheader()
                writer.writerows(metrics_log)

    # =========================================================================
    # SIKLUS EKSEKUSI PARALEL ROBOT A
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
            print(f"\n[PAR ROBOT A] === Mulai Tugas {idx + 1}/3: {tname} (t={robot.getTime():.2f}s) ===", flush=True)

            rod_init_pos, _ = get_rod_pose(rod_def)
            p_pre_loc = frame.pos_to_local(task["pre_pick"])
            p_pick_loc = frame.pos_to_local(task["pick"])
            p_lift_loc = frame.pos_to_local(task["lift"])
            R_pre_loc = ik.make_vertical_down_rotation(p_pre_loc)

            # 1. Menuju PRE_PICK:
            #    - Tugas 1: langsung dari HOME
            #    - Tugas 2 & 3: langsung dari A_PRE (tanpa berhenti di HOME!) lewat pitch + busur Kartesian
            set_gripper(open_gripper=True)
            if idx == 0:
                if not execute_waypoints([(p_pre_loc, None)], "3DOF_VERT", tname, "PRE_PICK"):
                    success_all = False
                    break
            else:
                # Pitch halus dari A_PRE (horizontal) kembali ke A_VERT (vertikal) lalu ayun ke PRE_PICK baru
                ret_pitch = ik.plan_cartesian_line(p_apre_loc, R_local_A_ho, p_avert_loc, R_avert_loc, num_steps=4)
                if not execute_waypoints(ret_pitch, "6DOF_FULL", tname, "PITCH_RET"):
                    success_all = False
                    break
                ret_arc = ik.plan_cartesian_arc(
                    p_avert_loc, R_avert_loc, p_pre_loc, R_pre_loc,
                    num_steps=7, arc_lift=0.04, min_radius=0.20,
                )
                if not execute_waypoints(ret_arc, "3DOF_VERT", tname, "ARC_RETURN"):
                    success_all = False
                    break

            # 2. Turun lurus ke PICK -> cengkeram -> angkat lurus ke LIFT
            line_down = ik.plan_cartesian_line(p_pre_loc, np.eye(3), p_pick_loc, np.eye(3), num_steps=4)
            if not execute_waypoints(line_down, "3DOF_VERT", tname, "PICK"):
                success_all = False
                break

            set_gripper(open_gripper=False)
            if not wait_steps_sim(GRASP_WAIT_STEPS):
                return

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

            # 3. Ayunan busur Kartesian vertikal -> A_VERT -> Pitch 6-DOF ke A_PRE
            R_lift_loc = ik.make_vertical_down_rotation(p_lift_loc)
            arc_wps = ik.plan_cartesian_arc(
                p_lift_loc, R_lift_loc, p_avert_loc, R_avert_loc,
                num_steps=8, arc_lift=0.04, min_radius=0.20,
            )
            if not execute_waypoints(arc_wps, "3DOF_VERT", tname, "ARC_CARRY"):
                success_all = False
                break

            pitch_wps = ik.plan_cartesian_line(p_avert_loc, R_avert_loc, p_apre_loc, R_local_A_ho, num_steps=5)
            if not execute_waypoints(pitch_wps, "6DOF_FULL", tname, "PITCH_HO"):
                success_all = False
                break

            # 4. Gerbang aman zona estafet: pastikan Robot B sudah keluar dari genggaman tugas sebelumnya
            if idx > 0:
                prev_busy = f"{idx - 1}:GENGGAM"
                if not wait_until(lambda m: m != prev_busy, f"Robot B keluar dari '{prev_busy}'"):
                    success_all = False
                    break

            # 5. Masuk lurus ke A_HOLD -> kirim sinyal SIAP
            in_wps = ik.plan_cartesian_line(p_apre_loc, R_local_A_ho, p_ahold_loc, R_local_A_ho, num_steps=4)
            if not execute_waypoints(in_wps, "6DOF_FULL", tname, "HO_EXTEND"):
                success_all = False
                break

            if not wait_steps_sim(8):
                return
            rod_ho_pos, _ = get_rod_pose(rod_def)
            print(
                f"[PAR ROBOT A] Tongkat di titik estafet {np.round(rod_ho_pos, 3).tolist()} "
                f"(t={robot.getTime():.2f}s) -> kirim '{idx}:SIAP'",
                flush=True,
            )
            set_msg(f"{idx}:SIAP")

            # 6. Tahan tongkat sampai Robot B menggenggam -> buka & mundur ke A_PRE -> kirim LEPAS
            if not wait_until(lambda m: m == f"{idx}:GENGGAM", f"'{idx}:GENGGAM'"):
                success_all = False
                break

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
            if idx < len(TASKS) - 1:
                print(
                    f"[PAR ROBOT A] Kirim '{idx}:LEPAS' (t={robot.getTime():.2f}s) -> "
                    f"LANGSUNG paralel menuju tongkat {idx + 2}!",
                    flush=True,
                )
            else:
                print(f"[PAR ROBOT A] Kirim '{idx}:LEPAS' (t={robot.getTime():.2f}s) -> semua tongkat selesai diestafet, kembali HOME.", flush=True)

        # Setelah tongkat ke-3 dilepas, Robot A langsung pulang ke HOME natural
        move_to_joints(q_home)
        export_and_print_summary(success_all)
        set_msg("ALL_DONE" if success_all else "ABORT")

    # =========================================================================
    # SIKLUS EKSEKUSI PARALEL ROBOT B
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

            # 1. GERAK PARALEL KE POSISI SIAGA PRA-ESTAFET (B_PRE):
            #    - Tugas 1: langsung bergerak dari HOME ke B_PRE sembari Robot A mengambil tongkat 1!
            #    - Tugas 2 & 3: langsung mengayun balik dari RETRACT sebelumnya ke B_VERT -> B_PRE
            #      sembari Robot A mengambil tongkat berikutnya!
            set_gripper(open_gripper=True)
            if idx == 0:
                print(f"\n[PAR ROBOT B] Bergerak paralel menuju siaga estafet 1 (HO_PRE) (t={robot.getTime():.2f}s)", flush=True)
                if not execute_waypoints([(p_bpre_loc, R_local_B_ho)], "6DOF_FULL", tname, "HO_PRE"):
                    success_all = False
                    break
            else:
                prev_retract_loc = frame.pos_to_local(TASKS[idx - 1]["pre_place"])
                R_prev_ret = ik.make_vertical_down_rotation(prev_retract_loc)
                print(f"\n[PAR ROBOT B] Mengayun paralel kembali menuju siaga estafet {idx + 1} (t={robot.getTime():.2f}s)", flush=True)
                ret_arc = ik.plan_cartesian_arc(
                    prev_retract_loc, R_prev_ret, p_bvert_loc, R_bvert_loc,
                    num_steps=7, arc_lift=0.06, min_radius=0.20,
                )
                if not execute_waypoints(ret_arc, "3DOF_VERT", tname, "ARC_RETURN"):
                    success_all = False
                    break
                pitch_pre = ik.plan_cartesian_line(p_bvert_loc, R_bvert_loc, p_bpre_loc, R_local_B_ho, num_steps=4)
                if not execute_waypoints(pitch_pre, "6DOF_FULL", tname, "PITCH_PRE"):
                    success_all = False
                    break

            set_msg(f"{idx}:TUNGGU")
            print(f"[PAR ROBOT B] Siaga di HO_PRE -> kirim '{idx}:TUNGGU', tunggu '{idx}:SIAP' (t={robot.getTime():.2f}s)", flush=True)

            # 2. Tunggu sinyal SIAP dari Robot A (jika A sudah SIAP, langsung lanjut tanpa jeda!)
            if not wait_until(lambda m: m == f"{idx}:SIAP", f"'{idx}:SIAP'"):
                success_all = False
                break

            # 3. Maju lurus horizontal B_PRE -> B_GRIP -> cengkeram -> kirim GENGGAM
            in_wps = ik.plan_cartesian_line(p_bpre_loc, R_local_B_ho, p_bgrip_loc, R_local_B_ho, num_steps=4)
            if not execute_waypoints(in_wps, "6DOF_FULL", tname, "HO_APPROACH"):
                success_all = False
                break

            set_gripper(open_gripper=False)
            if not wait_steps_sim(GRASP_WAIT_STEPS):
                return
            set_msg(f"{idx}:GENGGAM")
            print(f"[PAR ROBOT B] Tongkat {idx + 1} tergenggam (t={robot.getTime():.2f}s) -> kirim '{idx}:GENGGAM'", flush=True)

            # 4. Tunggu Robot A melepas & mundur aman
            if not wait_until(lambda m: m == f"{idx}:LEPAS", f"'{idx}:LEPAS'"):
                success_all = False
                break

            # 5. Tarik keluar dari zona estafet & tegakkan tongkat -> kirim BAWA (zona estafet bebas!)
            lift_wps = ik.plan_cartesian_line(p_bgrip_loc, R_local_B_ho, p_blift_loc, R_local_B_ho, num_steps=3)
            if not execute_waypoints(lift_wps, "6DOF_FULL", tname, "HO_TAKE"):
                success_all = False
                break
            pitch_wps = ik.plan_cartesian_line(p_blift_loc, R_local_B_ho, p_bvert_loc, R_bvert_loc, num_steps=5)
            if not execute_waypoints(pitch_wps, "6DOF_FULL", tname, "PITCH_VERT"):
                success_all = False
                break

            set_msg(f"{idx}:BAWA")

            # 6. Ayunan busur Kartesian vertikal -> PRE_PLACE -> PLACE -> RELEASE -> RETRACT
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

            # 7. Verifikasi fisik peletakan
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

            set_msg(f"{idx}:SELESAI")
            print(f"[PAR ROBOT B] Selesai tugas {idx + 1}/3 (t={robot.getTime():.2f}s) -> kirim '{idx}:SELESAI'", flush=True)

        # Setelah seluruh 3 tongkat selesai diletakkan, Robot B kembali ke HOME natural
        move_to_joints(q_home)
        export_and_print_summary(success_all)
        set_msg("ALL_DONE" if success_all else "ABORT")

        if auto_quit:
            wait_until(lambda m: m in ("ALL_DONE", "ABORT"), "'ALL_DONE'", timeout_steps=500)
            wait_steps_sim(10)
            robot.simulationQuit(0 if success_all else 1)
            return

    while robot.step(timestep) != -1:
        if auto_quit and role == "A" and get_peer_msg() in ("ALL_DONE", "ABORT"):
            wait_steps_sim(10)
            break


if __name__ == "__main__":
    main()
