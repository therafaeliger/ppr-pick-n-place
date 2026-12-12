"""
ik_solver.py
============
Modul Kinematika Maju (FK), Jacobian Geometris (3x6 & utuh 6x6),
Inverse Kinematics (IK) 3-DOF vertikal & 6-DOF penuh (Jacobian Murni vs DLS),
pemilihan yaw aman, serta perencana lintasan lurus & busur Kartesian
untuk kolaborasi 2 robot 6-DOF Niryo Ned pada Webots R2025a.
"""

import numpy as np


class NiryoNedIK:
    """Solver Forward & Inverse Kinematics 3-DOF/6-DOF untuk robot Niryo Ned."""

    def __init__(self):
        # 1. Parameter Standard DH terkalibrasi terhadap geometri fisik Ned.proto
        #    Format tiap baris: [a (m), alpha (rad), d (m), theta_offset (rad), theta_sign]
        #    Offset tool TCP dipisahkan sebagai transformasi kaku T_tool setelah joint_6
        #    agar sumbu z_6 sejajar persis dengan sumbu fisik rahang gripper saat q6 berputar.
        beta2 = float(np.arctan2(0.012, 0.221))
        len_l2 = float(np.hypot(0.221, 0.012))

        self.dh_params = [
            [0.0,     -np.pi / 2, 0.1715,  np.pi / 2,         1.0],   # Joint 1 (Base)
            [len_l2,   0.0,       0.0,    -np.pi / 2 + beta2, 1.0],   # Joint 2 (Shoulder)
            [0.032,   -np.pi / 2, 0.0,    -beta2,             1.0],   # Joint 3 (Elbow)
            [0.0,      np.pi / 2, 0.230,   0.0,               1.0],   # Joint 4 (Forearm)
            [0.0,     -np.pi / 2, 0.0,     0.0,              -1.0],   # Joint 5 (Wrist pitch)
            [0.0,      0.0,       0.0,     0.0,              -1.0],   # Joint 6 (Wrist roll)
        ]

        # Offset posisi kaku dari flange joint_6 ke titik tengah celah rahang gripper (TCP)
        # (setara 100% dengan kalibrasi len_l5/beta5 + koreksi -0.7 mm pada q6 = 0)
        self.p_tool_local = np.array([0.016109, 0.0, 0.104311], dtype=float)

        # 2. Batas sudut sendi (Joint Limits) Ned.proto dalam radian
        self.joint_limits = np.array([
            [-2.8,  2.8],   # joint_1
            [-0.8,  0.8],   # joint_2
            [-1.5,  1.3],   # joint_3
            [-2.0,  2.0],   # joint_4
            [-1.5,  1.5],   # joint_5
            [-2.5,  2.5],   # joint_6
        ], dtype=float)

        self.limit_margin = 1e-4

    # =========================================================================
    # FORWARD KINEMATICS (POSISI & ORIENTASI 6-DOF)
    # =========================================================================

    @staticmethod
    def dh_matrix(a, alpha, d, theta):
        """Matriks transformasi homogen 4x4 konvensi Standard DH."""
        ct, st = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(alpha), np.sin(alpha)
        return np.array([
            [ct,  -st * ca,   st * sa,  a * ct],
            [st,   ct * ca,  -ct * sa,  a * st],
            [0.0,  sa,        ca,       d],
            [0.0,  0.0,       0.0,      1.0],
        ], dtype=float)

    def forward_kinematics_pose(self, q):
        """
        Menghitung pose penuh TCP terhadap frame dasar robot (frame-0).
        Mengembalikan:
            pos_tcp    : vektor posisi 3D [x, y, z] (m)
            rot_tcp    : matriks rotasi 3x3 (kolom z = arah menunjuk ujung gripper,
                         kolom y = sumbu buka/tutup rahang gripper)
            transforms : daftar matriks transformasi homogen T_0^0 .. T_0^6, T_0^tcp
        """
        if len(q) != 6:
            raise ValueError("Error: vektor sendi harus memiliki 6 elemen.")

        T = np.eye(4, dtype=float)
        transforms = [T.copy()]

        for i in range(6):
            a, alpha, d, theta_offset, theta_sign = self.dh_params[i]
            theta = theta_sign * float(q[i]) + theta_offset
            T = T @ self.dh_matrix(a, alpha, d, theta)
            transforms.append(T.copy())

        T_tcp = T.copy()
        T_tcp[:3, 3] = T[:3, 3] + T[:3, :3] @ self.p_tool_local
        transforms.append(T_tcp.copy())
        return T_tcp[:3, 3].copy(), T_tcp[:3, :3].copy(), transforms

    def forward_kinematics(self, q):
        """Kompatibilitas antarmuka v1: mengembalikan (pos_tcp, transforms)."""
        pos_tcp, _, transforms = self.forward_kinematics_pose(q)
        return pos_tcp, transforms

    # =========================================================================
    # MATRIKS JACOBIAN GEOMETRIS (3x6 POSISI & 6x6 PENUH)
    # =========================================================================

    def compute_position_jacobian(self, q):
        """Matriks Jacobian posisi J_v (3x6) untuk mode pick/place vertikal."""
        p_end, _, transforms = self.forward_kinematics_pose(q)
        J_v = np.zeros((3, 6), dtype=float)

        for i in range(6):
            theta_sign = self.dh_params[i][4]
            z_prev = theta_sign * transforms[i][:3, 2]
            p_prev = transforms[i][:3, 3]
            J_v[:, i] = np.cross(z_prev, p_end - p_prev)

        return p_end, J_v

    def compute_full_jacobian(self, q):
        """
        Matriks Jacobian Geometris utuh J = [J_v; J_w] berukuran 6x6:
            J_v,i = (s_i * z_{i-1}) x (p_tcp - p_{i-1})
            J_w,i = (s_i * z_{i-1})
        """
        p_end, rot_end, transforms = self.forward_kinematics_pose(q)
        J = np.zeros((6, 6), dtype=float)

        for i in range(6):
            theta_sign = self.dh_params[i][4]
            z_prev = theta_sign * transforms[i][:3, 2]
            p_prev = transforms[i][:3, 3]
            J[:3, i] = np.cross(z_prev, p_end - p_prev)
            J[3:, i] = z_prev

        return p_end, rot_end, J

    # =========================================================================
    # METRIK KINEMATIKA: MANIPULABILITAS YOSHIKAWA & CONDITION NUMBER
    # =========================================================================

    @staticmethod
    def compute_manipulability(J):
        """Indeks Manipulabilitas Yoshikawa: w = sqrt(det(J * J^T))."""
        JJT = J @ J.T
        return float(np.sqrt(max(0.0, np.linalg.det(JJT))))

    @staticmethod
    def compute_condition_number(J, cap=1e4):
        """Condition number kappa(J) = sigma_max / sigma_min (indikator singularitas)."""
        s = np.linalg.svd(J, compute_uv=False)
        if s.size == 0 or s[0] < 1e-12:
            return float(cap)
        if s[-1] < 1e-9:
            return float(cap)
        return float(min(cap, s[0] / s[-1]))

    # =========================================================================
    # UTILITAS ORIENTASI SO(3), YAW AMAN, & BATAS SENDI
    # =========================================================================

    @staticmethod
    def skew(v):
        return np.array([
            [0.0,  -v[2],  v[1]],
            [v[2],  0.0,  -v[0]],
            [-v[1], v[0],  0.0],
        ], dtype=float)

    @classmethod
    def rot_from_axis_angle(cls, rotvec):
        """Eksponensial peta SO(3): exp([rotvec]_x)."""
        theta = float(np.linalg.norm(rotvec))
        if theta < 1e-9:
            return np.eye(3, dtype=float) + cls.skew(rotvec)
        k = np.asarray(rotvec, dtype=float) / theta
        K = cls.skew(k)
        return np.eye(3, dtype=float) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)

    @staticmethod
    def rotation_error_vector(R_target, R_curr):
        """
        Vektor galat orientasi 3D e_o = log(R_target * R_curr^T)^v dalam frame dasar (rad).
        """
        R_err = R_target @ R_curr.T
        cos_theta = float(np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0))
        theta = float(np.arccos(cos_theta))

        if theta < 1e-7:
            return 0.5 * np.array([
                R_err[2, 1] - R_err[1, 2],
                R_err[0, 2] - R_err[2, 0],
                R_err[1, 0] - R_err[0, 1],
            ], dtype=float)

        if np.pi - theta < 1e-5:
            # Kasus khusus sudut mendekati 180 derajat
            diag = np.clip((np.diag(R_err) + 1.0) * 0.5, 0.0, 1.0)
            axis = np.sqrt(diag)
            idx = int(np.argmax(axis))
            for j in range(3):
                if j != idx and R_err[idx, j] + R_err[j, idx] < 0.0:
                    axis[j] = -axis[j]
            norm = float(np.linalg.norm(axis))
            if norm > 1e-9:
                axis = axis / norm
            return theta * axis

        return (theta / (2.0 * np.sin(theta))) * np.array([
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ], dtype=float)

    @classmethod
    def interpolate_rotation(cls, R_start, R_end, s):
        """Interpolasi geodesik SO(3) (SLERP) antara R_start dan R_end untuk s in [0, 1]."""
        s = float(np.clip(s, 0.0, 1.0))
        R_rel = R_start.T @ R_end
        delta_vec = cls.rotation_error_vector(R_rel, np.eye(3, dtype=float))
        return R_start @ cls.rot_from_axis_angle(s * delta_vec)

    @staticmethod
    def make_approach_rotation(z_axis, up_hint=(0.0, 0.0, 1.0)):
        """
        Membentuk matriks rotasi ortonormal 3x3 dari vektor arah pendekatan gripper (z_axis)
        dan vektor acuan atas (up_hint -> x_axis), sehingga sumbu bukaan rahang (y_axis)
        terdefinisi rapi secara horizontal/konsisten.
        """
        z = np.asarray(z_axis, dtype=float)
        z = z / np.linalg.norm(z)
        hint = np.asarray(up_hint, dtype=float)
        if abs(float(np.dot(z, hint / np.linalg.norm(hint)))) > 0.99:
            hint = np.array([1.0, 0.0, 0.0], dtype=float)
        y = np.cross(z, hint)
        y = y / np.linalg.norm(y)
        x = np.cross(y, z)
        x = x / np.linalg.norm(x)
        return np.column_stack([x, y, z])

    @staticmethod
    def make_vertical_down_rotation(target_pos_local, yaw_override=None):
        """
        Membentuk matriks rotasi gripper tegak lurus menghadap ke bawah (z_tcp = [0, 0, -1])
        dengan pemilihan yaw aman searah azimut target agar q4 = 0 dan q6 = 0
        (jauh dari batas limit sendi pergelangan).
        """
        if yaw_override is None:
            az = float(np.arctan2(target_pos_local[1], target_pos_local[0]))
        else:
            az = float(yaw_override)
        x_axis = np.array([np.cos(az), np.sin(az), 0.0], dtype=float)
        z_axis = np.array([0.0, 0.0, -1.0], dtype=float)
        y_axis = np.cross(z_axis, x_axis)
        return np.column_stack([x_axis, y_axis, z_axis])

    def clamp_joints(self, q):
        low = self.joint_limits[:, 0] + self.limit_margin
        high = self.joint_limits[:, 1] - self.limit_margin
        return np.clip(np.asarray(q, dtype=float), low, high)

    def apply_vertical_constraint(self, q):
        """Menjaga gripper tegak lurus ke bawah: q4 = 0, q6 = 0, q5 = (q2 + q3) - pi/2."""
        q_out = self.clamp_joints(q)
        q_out[3] = 0.0
        q_out[5] = 0.0
        lo5 = self.joint_limits[4, 0] + self.limit_margin
        hi5 = self.joint_limits[4, 1] - self.limit_margin
        q_out[4] = float(np.clip((q_out[1] + q_out[2]) - np.pi / 2, lo5, hi5))
        return q_out

    @staticmethod
    def is_within_rough_workspace(target_pos):
        r_xy = float(np.hypot(target_pos[0], target_pos[1]))
        return (r_xy <= 0.65) and (-0.15 <= target_pos[2] <= 0.72)

    @staticmethod
    def _wrap_angle(angle):
        return float((angle + np.pi) % (2.0 * np.pi) - np.pi)

    # =========================================================================
    # IK MODE 1: POSISI 3-DOF VERTIKAL (PICK & PLACE) — KOMPATIBEL VERSI 1
    # =========================================================================

    def _effective_jacobian(self, J, keep_vertical):
        if not keep_vertical:
            return J
        J_eff = np.zeros((3, 6), dtype=float)
        J_eff[:, 0] = J[:, 0]
        J_eff[:, 1] = J[:, 1] + J[:, 4]
        J_eff[:, 2] = J[:, 2] + J[:, 4]
        return J_eff

    def _run_iteration_3dof(self, target_pos, q_seed, method, damping, tol, max_iter, keep_vertical):
        q = self.apply_vertical_constraint(q_seed) if keep_vertical else self.clamp_joints(q_seed)
        pos_init, J_init = self.compute_position_jacobian(q)
        J_eff_init = self._effective_jacobian(J_init, keep_vertical)
        err_init = float(np.linalg.norm(target_pos - pos_init))
        min_manip = self.compute_manipulability(J_eff_init)
        max_cond = self.compute_condition_number(J_eff_init[:, :3] if keep_vertical else J_eff_init)

        best_err = err_init
        best_q = q.copy()
        best_iter = 0
        best_min_manip = min_manip
        best_max_cond = max_cond

        for iteration in range(1, max_iter + 1):
            pos_curr, J = self.compute_position_jacobian(q)
            J_use = self._effective_jacobian(J, keep_vertical)
            error = target_pos - pos_curr
            err_norm = float(np.linalg.norm(error))

            manip = self.compute_manipulability(J_use)
            cond = self.compute_condition_number(J_use[:, :3] if keep_vertical else J_use)
            min_manip = min(min_manip, manip)
            max_cond = max(max_cond, cond)

            if err_norm < best_err:
                best_err = err_norm
                best_q = q.copy()
                best_iter = iteration
                best_min_manip = min_manip
                best_max_cond = max_cond

            if err_norm <= tol:
                return q, True, err_norm, iteration, min_manip, max_cond

            if method == "dls":
                lam = (0.045 if err_norm > 0.015 else 0.020) if damping is None else float(damping)
                A = (J_use @ J_use.T) + (lam ** 2) * np.eye(3)
                try:
                    v = np.linalg.solve(A, error)
                except np.linalg.LinAlgError:
                    break
                dq = J_use.T @ v
            elif method == "jacobian":
                dq = np.linalg.pinv(J_use, rcond=1e-4) @ error
            else:
                raise ValueError("Error: method harus 'dls' atau 'jacobian'.")

            if keep_vertical:
                dq[3] = 0.0
                dq[4] = dq[1] + dq[2]
                dq[5] = 0.0

            max_dq = float(np.max(np.abs(dq)))
            if max_dq > 0.2:
                dq = dq * (0.2 / max_dq)

            accepted = False
            for gain in (1.0, 0.5, 0.25, 0.125, 0.0625):
                q_cand = q + gain * dq
                q_trial = self.apply_vertical_constraint(q_cand) if keep_vertical else self.clamp_joints(q_cand)
                pos_trial, _ = self.forward_kinematics(q_trial)
                err_trial = float(np.linalg.norm(target_pos - pos_trial))
                if err_trial < err_norm - 1e-9:
                    q = q_trial
                    accepted = True
                    break

            if not accepted:
                break

        return best_q, (best_err <= tol), best_err, best_iter, best_min_manip, best_max_cond

    def _generate_seeds_3dof(self, target_pos, q_current, keep_vertical):
        az = float(np.arctan2(target_pos[1], target_pos[0]))
        q1_front = self._wrap_angle(az - np.pi / 2)
        q1_back = self._wrap_angle(az + np.pi / 2)
        q_curr_list = list(q_current)
        seeds = [q_curr_list]

        if keep_vertical:
            for q2, q3 in ((0.5, 0.4), (0.2, 0.6), (0.7, 0.3), (-0.2, 0.7), (0.6, -0.2)):
                seeds.append([q1_front, q2, q3, 0.0, (q2 + q3) - np.pi / 2, 0.0])
            seeds.append([0.0] * 6)
        else:
            seeds.append([0.0] * 6)
            for q2, q3 in ((0.45, 0.45), (0.2, 0.6), (-0.45, 0.85), (0.45, -0.85)):
                for q1 in (q1_front, q1_back):
                    seeds.append([q1, q2, q3, 0.0, 0.0, 0.0])
        return seeds

    def solve_ik_vertical(
        self,
        target_pos,
        q_current,
        method="dls",
        damping=None,
        tol=5e-4,
        max_iter=150,
    ):
        """
        Menyelesaikan IK posisi 3-DOF dengan konstrain gripper tegak lurus ke bawah.
        Mengembalikan: (q_sol, ok, pos_err, iters, min_manip, max_cond).
        """
        target_pos = np.asarray(target_pos, dtype=float)
        q_curr = self.clamp_joints(np.asarray(q_current, dtype=float))

        if not self.is_within_rough_workspace(target_pos):
            pos_curr, J_curr = self.compute_position_jacobian(q_curr)
            err_curr = float(np.linalg.norm(target_pos - pos_curr))
            J_eff = self._effective_jacobian(J_curr, True)
            return q_curr, False, err_curr, 0, self.compute_manipulability(J_eff), self.compute_condition_number(J_eff[:, :3])

        seeds = self._generate_seeds_3dof(target_pos, q_curr, keep_vertical=True)
        best_overall = None
        successes = []

        for seed in seeds:
            res = self._run_iteration_3dof(target_pos, seed, method, damping, tol, max_iter, True)
            q_sol, ok, err, iters, min_w, max_c = res
            delta_q_sq = float(np.sum((q_sol - q_curr) ** 2))
            key = (err, delta_q_sq)

            if best_overall is None or key < best_overall[0]:
                best_overall = (key, res)
            if ok:
                successes.append((delta_q_sq, res))
                if len(successes) >= 3:
                    break

        if successes:
            _, chosen = min(successes, key=lambda item: item[0])
            return chosen
        return best_overall[1]

    def solve_ik(
        self,
        target_pos,
        q_current,
        method="dls",
        damping=None,
        tol=2e-3,
        max_iter=150,
        keep_vertical=True,
    ):
        """Antarmuka kompatibel v1: mengembalikan (q_sol, ok, err, iters, min_w)."""
        if keep_vertical:
            q_sol, ok, err, iters, min_w, _ = self.solve_ik_vertical(
                target_pos, q_current, method=method, damping=damping, tol=tol, max_iter=max_iter
            )
            return q_sol, ok, err, iters, min_w

        target_pos = np.asarray(target_pos, dtype=float)
        q_curr = self.clamp_joints(np.asarray(q_current, dtype=float))
        seeds = self._generate_seeds_3dof(target_pos, q_curr, keep_vertical=False)
        best_overall = None
        successes = []
        for seed in seeds:
            q_sol, ok, err, iters, min_w, _ = self._run_iteration_3dof(
                target_pos, seed, method, damping, tol, max_iter, False
            )
            delta_q_sq = float(np.sum((q_sol - q_curr) ** 2))
            if best_overall is None or (err, delta_q_sq) < best_overall[0]:
                best_overall = ((err, delta_q_sq), (q_sol, ok, err, iters, min_w))
            if ok:
                successes.append((delta_q_sq, (q_sol, ok, err, iters, min_w)))
                if len(successes) >= 3:
                    break
        return min(successes, key=lambda x: x[0])[1] if successes else best_overall[1]

    # =========================================================================
    # IK MODE 2: POSE PENUH 6-DOF DENGAN JACOBIAN GEOMETRIS UTUH (6x6)
    # =========================================================================

    def _run_iteration_6dof(
        self,
        target_pos,
        target_rot,
        q_seed,
        method,
        damping,
        pos_tol,
        rot_tol,
        max_iter,
        rot_weight,
    ):
        q = self.clamp_joints(q_seed)
        W = np.diag([1.0, 1.0, 1.0, rot_weight, rot_weight, rot_weight])

        pos_init, rot_init, J_init = self.compute_full_jacobian(q)
        pe_init = float(np.linalg.norm(target_pos - pos_init))
        oe_init = float(np.linalg.norm(self.rotation_error_vector(target_rot, rot_init)))
        min_manip = self.compute_manipulability(J_init)
        max_cond = self.compute_condition_number(J_init)

        best_cost = pe_init ** 2 + (rot_weight * oe_init) ** 2
        best_res = (q.copy(), False, pe_init, oe_init, 0, min_manip, max_cond)

        for iteration in range(1, max_iter + 1):
            pos_curr, rot_curr, J = self.compute_full_jacobian(q)
            e_p = target_pos - pos_curr
            e_o = self.rotation_error_vector(target_rot, rot_curr)
            pe = float(np.linalg.norm(e_p))
            oe = float(np.linalg.norm(e_o))

            manip = self.compute_manipulability(J)
            cond = self.compute_condition_number(J)
            min_manip = min(min_manip, manip)
            max_cond = max(max_cond, cond)

            cost = pe ** 2 + (rot_weight * oe) ** 2
            if cost < best_cost:
                best_cost = cost
                best_res = (q.copy(), (pe <= pos_tol and oe <= rot_tol), pe, oe, iteration, min_manip, max_cond)

            if pe <= pos_tol and oe <= rot_tol:
                return q, True, pe, oe, iteration, min_manip, max_cond

            e_w = np.concatenate([e_p, rot_weight * e_o])
            J_w = W @ J

            if method == "dls":
                lam = (0.04 if (pe > 0.02 or oe > 0.20) else 0.01) if damping is None else float(damping)
                A = (J_w @ J_w.T) + (lam ** 2) * np.eye(6)
                try:
                    v = np.linalg.solve(A, e_w)
                except np.linalg.LinAlgError:
                    break
                dq = J_w.T @ v
            elif method == "jacobian":
                dq = np.linalg.pinv(J_w, rcond=1e-4) @ e_w
            else:
                raise ValueError("Error: method harus 'dls' atau 'jacobian'.")

            max_dq = float(np.max(np.abs(dq)))
            if max_dq > 0.22:
                dq = dq * (0.22 / max_dq)

            accepted = False
            for gain in (1.0, 0.5, 0.25, 0.125, 0.0625):
                q_trial = self.clamp_joints(q + gain * dq)
                p_t, R_t, _ = self.forward_kinematics_pose(q_trial)
                pe_t = float(np.linalg.norm(target_pos - p_t))
                oe_t = float(np.linalg.norm(self.rotation_error_vector(target_rot, R_t)))
                cost_t = pe_t ** 2 + (rot_weight * oe_t) ** 2
                if cost_t < cost - 1e-10:
                    q = q_trial
                    accepted = True
                    break

            if not accepted:
                break

        return best_res

    def _generate_seeds_6dof(self, target_pos, q_current):
        az = float(np.arctan2(target_pos[1], target_pos[0]))
        q1_front = self._wrap_angle(az - np.pi / 2)
        seeds = [list(q_current)]
        # Seed bervariasi untuk pose horizontal estafet maupun vertikal
        for q2, q3, q5 in (
            (-0.30,  0.60,  0.30),
            ( 0.00,  0.95,  0.95),
            (-0.45,  1.15,  0.75),
            ( 0.30,  0.35, -0.90),
            ( 0.50,  0.40, -0.65),
            (-0.60,  0.85,  0.20),
        ):
            seeds.append([q1_front, q2, q3, 0.0, q5, 0.0])
        seeds.append([0.0] * 6)
        return seeds

    def solve_ik_6dof(
        self,
        target_pos,
        target_rot,
        q_current,
        method="dls",
        damping=None,
        pos_tol=5e-4,
        rot_tol=np.deg2rad(0.5),
        max_iter=150,
        rot_weight=0.35,
    ):
        """
        Menyelesaikan IK pose penuh 6-DOF (posisi + orientasi 3D) memakai Jacobian utuh 6x6.
        Mengembalikan: (q_sol, ok, pos_err, rot_err, iters, min_manip, max_cond).
        """
        target_pos = np.asarray(target_pos, dtype=float)
        target_rot = np.asarray(target_rot, dtype=float)
        q_curr = self.clamp_joints(np.asarray(q_current, dtype=float))

        if not self.is_within_rough_workspace(target_pos):
            p_c, R_c, J_c = self.compute_full_jacobian(q_curr)
            pe = float(np.linalg.norm(target_pos - p_c))
            oe = float(np.linalg.norm(self.rotation_error_vector(target_rot, R_c)))
            return q_curr, False, pe, oe, 0, self.compute_manipulability(J_c), self.compute_condition_number(J_c)

        seeds = self._generate_seeds_6dof(target_pos, q_curr)
        best_overall = None
        successes = []

        for seed in seeds:
            res = self._run_iteration_6dof(
                target_pos, target_rot, seed, method, damping,
                pos_tol, rot_tol, max_iter, rot_weight
            )
            q_sol, ok, pe, oe, iters, min_w, max_c = res
            delta_q_sq = float(np.sum((q_sol - q_curr) ** 2))
            score = pe + rot_weight * oe

            if best_overall is None or (score, delta_q_sq) < best_overall[0]:
                best_overall = ((score, delta_q_sq), res)

            if ok:
                successes.append((delta_q_sq, res))
                if len(successes) >= 2:
                    break

        if successes:
            _, chosen = min(successes, key=lambda item: item[0])
            return chosen
        return best_overall[1]

    # =========================================================================
    # PERENCANA LINTASAN KARTESIAN (GARIS LURUS & AYUNAN BUSUR)
    # =========================================================================

    @classmethod
    def plan_cartesian_line(cls, p_start, R_start, p_end, R_end, num_steps=6):
        """
        Menghasilkan waypoint lintasan lurus Kartesian + SLERP orientasi SO(3)
        dari (p_start, R_start) menuju (p_end, R_end).
        """
        p0 = np.asarray(p_start, dtype=float)
        p1 = np.asarray(p_end, dtype=float)
        waypoints = []
        for k in range(1, num_steps + 1):
            s = k / float(num_steps)
            p_s = (1.0 - s) * p0 + s * p1
            R_s = cls.interpolate_rotation(R_start, R_end, s)
            waypoints.append((p_s, R_s))
        return waypoints

    def plan_cartesian_arc(
        self,
        p_start,
        R_start,
        p_end,
        R_end,
        num_steps=8,
        arc_lift=0.04,
        min_radius=0.20,
        preferred_sign=None,
    ):
        """
        Menghasilkan waypoint ayunan busur Kartesian dalam koordinat silindris (r, az, z)
        di sekitar basis robot secara dinamis mengikuti lintasan sudut terpendek yang
        masih berada di dalam batas mekanis joint_1 ([-2.8, +2.8] rad) tanpa melintasi
        sumbu singular (0, 0, z), dengan lengkungan angkat halus dan SLERP orientasi SO(3).
        """
        p0 = np.asarray(p_start, dtype=float)
        p1 = np.asarray(p_end, dtype=float)

        r0 = float(np.hypot(p0[0], p0[1]))
        r1 = float(np.hypot(p1[0], p1[1]))
        az0 = float(np.arctan2(p0[1], p0[0]))
        az1 = float(np.arctan2(p1[1], p1[0]))

        # Hitung sudut joint_1 awal & akhir dalam rentang valid [-pi, pi]
        q1_lo = float(self.joint_limits[0, 0] + self.limit_margin)
        q1_hi = float(self.joint_limits[0, 1] - self.limit_margin)
        q1_0 = self._wrap_angle(az0 - np.pi / 2)
        q1_1 = self._wrap_angle(az1 - np.pi / 2)

        # Evaluasi dua kandidat arah putar (terpendek vs alternatif) terhadap limit joint_1
        d_short = self._wrap_angle(az1 - az0)
        d_alt = d_short - 2.0 * np.pi if d_short > 0.0 else d_short + 2.0 * np.pi

        def is_arc_feasible(d_az):
            # Pastikan seluruh lintasan kontinu q1(s) = q1_0 + s * d_az berada di [q1_lo, q1_hi]
            q1_end = q1_0 + d_az
            return (q1_lo <= q1_0 <= q1_hi) and (q1_lo <= q1_end <= q1_hi)

        if preferred_sign is not None:
            d_az = d_short if (d_short * preferred_sign >= 0.0) else d_alt
            if not is_arc_feasible(d_az):
                d_az = d_alt if d_az == d_short else d_short
        else:
            candidates = sorted([d_short, d_alt], key=lambda d: abs(d))
            d_az = candidates[0] if is_arc_feasible(candidates[0]) else candidates[1]

        waypoints = []
        for k in range(1, num_steps + 1):
            s = k / float(num_steps)
            r_s = max(min_radius, (1.0 - s) * r0 + s * r1)
            az_s = az0 + s * d_az
            z_s = (1.0 - s) * p0[2] + s * p1[2] + arc_lift * np.sin(np.pi * s)
            p_s = np.array([r_s * np.cos(az_s), r_s * np.sin(az_s), z_s], dtype=float)
            R_s = self.interpolate_rotation(R_start, R_end, s)
            waypoints.append((p_s, R_s))
        return waypoints
