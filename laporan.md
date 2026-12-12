# Laporan Pengembangan Sistem Kolaborasi 2 Robot (Cobot) Niryo Ned: Estafet Tongkat Silinder Berbasis Jacobian $6 \times 6$, DLS, dan Eksekusi Paralel

Dokumen ini merangkum seluruh rancangan mekanisme, pemodelan kinematika, arsitektur kode, perbandingan terhadap sistem *Pick and Place* 1 robot (`main`), perbandingan eksekusi **Sekuensial** (`niryo_ned_pnp`) vs **Paralel** (`cobot_adv_par`), serta hasil evaluasi performa **Jacobian Murni ($J^+$)** vs **Damped Least Squares (DLS)** pada simulator **Webots R2025a**.

---

## 1. Gambaran Umum Sistem & Lingkungan Simulasi

Sistem ini memperluas simulasi *Pick and Place* 1 robot menjadi sistem kolaborasi **2 robot manipulator 6-DOF Niryo Ned** (`NED_1` sebagai **Robot A** dan `NED_2` sebagai **Robot B**) yang bekerja pada **2 level landasan bertingkat** dengan selisih ketinggian **`14 cm`** untuk memindahkan **3 tongkat silinder berwarna** (Hijau, Merah, Biru) dari zona asal (Plane Level 1) menuju zona target warna masing-masing (Plane Level 2) melalui **estafet langsung di udara (*aerial baton handoff*)**.

### 1.1 Tata Letak Lingkungan 2-Level (Simetris terhadap Global `(0, 0)`)

Board *checkerboard* (`RectangleArena`) dihilangkan dan diganti dengan dua landasan solid (`SolidBox`) yang simetris terhadap pusat koordinat dunia `(0.00, 0.00)`:

| Komponen | DEF / Nama | Posisi Dunia `(X, Y, Z)` (m) | Dimensi (m) | Keterangan |
| :--- | :--- | :---: | :---: | :--- |
| **Plane Level 1** | `PLANE_LEVEL_1` | `(-0.30, 0.00, -0.03)` | `0.60 × 0.60 × 0.06` | Permukaan atas `z_top = 0.00 m`, rentang `X ∈ [-0.60, 0.00]` |
| **Plane Level 2** | `PLANE_LEVEL_2` | `(+0.30, 0.00, +0.04)` | `0.60 × 0.60 × 0.20` | Permukaan atas `z_top = 0.14 m`, rentang `X ∈ [0.00, +0.60]` |
| **Robot A** | `NED_1` (`niryo_ned_1`) | `(-0.30, 0.00, 0.00)` | Yaw `0°` | Tepat di pusat Plane 1 (`controllerArgs: ["A"]`, `supervisor TRUE`) |
| **Robot B** | `NED_2` (`niryo_ned_2`) | `(+0.30, 0.00, 0.14)` | Yaw `0°` | Tepat di pusat Plane 2 (`controllerArgs: ["B"]`, `supervisor TRUE`) |
| **3 Tongkat Awal** | `GREEN/RED/BLUE_ROD` | `(-0.54, +0.10 / 0 / -0.10, 0.04)` | `r = 0.011`, `h = 0.080` | Silinder vertikal `d = 2.2 cm × h = 8.0 cm`, massa `0.005 kg`, `Damping (0.2, 0.5)` |
| **3 Zona Target** | `GREEN/RED/BLUE_AREA` | `(+0.54, +0.14 / 0 / -0.14, 0.1425)` | `0.10 × 0.10 × 0.005` | Pelat target statis di atas Plane 2 (jarak `dx = 24 cm` identik dengan versi 1) |

### 1.2 Analisis Pemilihan Ukuran Tongkat Silinder
- **Orientasi Berdiri Vertikal:** Mencegah silinder menggelinding saat disentuh rahang gripper maupun setelah dilepas, simetris terhadap sumbu vertikal (bebas orientasi yaw), dan pas di dalam pad target `10 × 10 cm`.
- **Diameter `2.2 cm` (`radius = 0.011 m`):** Bukaan maksimum gripper Niryo Ned (`GRIPPER_OPEN_POS = +0.01 m`) menghasilkan celah rahang `~35–36 mm`. Diameter `22 mm` menyisakan *clearance* aman `~7 mm` per sisi saat rahang turun, sekaligus cukup lebar untuk menopang tongkat berdiri stabil (sudut guling kritis $\arctan(d/h) = 15.4^\circ$).
- **Tinggi `8.0 cm` (`height = 0.080 m`):** Cukup panjang untuk memberi ruang pegang bagi dua gripper sekaligus di kedua ujungnya saat estafet, namun tetap menyisakan margin aman pada batas sendi `joint_5` (`±1.50 rad`) dan jarak antar-tongkat di zona awal (`10 cm` antar-pusat → celah bersih `7.8 cm`, aman terhadap lebar luar gripper `~4.6–5.0 cm`).

---

## 2. Mekanisme Kerja Utuh Sistem Cobot

### 2.1 Transformasi Koordinat Dunia ke Basis Robot (`RobotFrameTransform`)
Setiap robot membaca posisi basis $\mathbf{p}_{\text{base}}$ dan orientasi rotasi basis $\psi_{\text{base}}$ langsung dari API `Supervisor.getSelf()`, lalu mengonversi target posisi $\mathbf{p}_w$ dan matriks rotasi $R_w$ dari frame dunia ke frame lokal masing-masing robot:

$$
\mathbf{p}_{\text{lokal}} = R_z(-\psi_{\text{base}})(\mathbf{p}_w - \mathbf{p}_{\text{base}}), \qquad R_{\text{lokal}} = R_z(-\psi_{\text{base}}) R_w
$$

Dengan cara ini, satu skrip controller (`controllerArgs: "A"` / `"B"`) bekerja generik terhadap berbagai posisi dan orientasi basis robot tanpa penulisan ulang rumus.

### 2.2 Pemodelan Forward Kinematics & Pemisahan Offset Tool
Pada versi cobot 6-DOF (`ik_solver.py` dan `ik_solver_par.py`), parameter **Standard Denavit-Hartenberg (DH)** disempurnakan dengan memisahkan offset lateral gripper dari `theta_offset` Joint 5 menjadi transformasi kaku **flange-ke-TCP** setelah Joint 6:
- Baris DH Joint 5–6 memiliki `theta_offset = 0`, sehingga sumbu rotasi $z_6$ **sejajar 100% dengan sumbu fisik jari gripper** meskipun `joint_6` diputar.
- Vektor offset kaku `p_tool_local = [0.016109, 0.0, 0.104311]` m ditambahkan setelah $T_0^6$:
  $$\mathbf{p}_{\text{tcp}} = \mathbf{p}_6 + R_6\,\mathbf{p}_{\text{tool,lokal}}, \qquad R_{\text{tcp}} = R_6$$
- Pada $q_6 = 0$, hasil FK cocok identik dengan kalibrasi v1 hingga presisi mesin ($10^{-17}\text{ m}$).

### 2.3 Matriks Jacobian Hibrida ($3 \times 6$ Vertikal & Utuh $6 \times 6$ Estafet)
Sistem menerapkan dua mode IK sesuai kebutuhan fase gerak:

1. **Mode 3-DOF Vertikal (`solve_ik_vertical`, Jacobian $3 \times 6$):**
   Digunakan saat `PICK`, `PLACE`, dan ayunan busur membawa tongkat (`ARC_CARRY`) agar gripper selalu tegak lurus menghadap ke bawah dengan konstrain $q_4 = 0$, $q_6 = 0$, dan $q_5 = (q_2 + q_3) - \pi/2$, menggunakan aturan rantai pada Jacobian posisi $J_{\text{eff}}$.
2. **Mode 6-DOF Penuh (`solve_ik_6dof`, Jacobian Geometris Utuh $6 \times 6$):**
   Digunakan pada seluruh fase transisi orientasi (*pitch*) dan **estafet horizontal di udara**, di mana gripper tidak lagi menghadap ke bawah melainkan diarahkan horizontal saling berhadapan (`+X` dan `-X`). Matriks Jacobian penuh $J(\mathbf{q}) \in \mathbb{R}^{6 \times 6}$ dibentuk oleh:

   $$
   J(\mathbf{q}) = \begin{bmatrix} J_v(\mathbf{q}) \\ J_\omega(\mathbf{q}) \end{bmatrix}, \qquad
   J_{v,i} = (s_i \mathbf{z}_{i-1}) \times (\mathbf{p}_{\text{tcp}} - \mathbf{p}_{i-1}), \qquad
   J_{\omega,i} = s_i \mathbf{z}_{i-1}
   $$

   Vektor galat 6D menggabungkan galat posisi $\mathbf{e}_p = \mathbf{p}_{\text{tgt}} - \mathbf{p}_{\text{cur}}$ dan galat orientasi eksak peta logaritmik $SO(3)$:

   $$
   \mathbf{e}_o = \log(R_{\text{tgt}} R_{\text{cur}}^T)^\vee \in \mathbb{R}^3, \qquad
   \mathbf{e}_w = \begin{bmatrix} \mathbf{e}_p \\ w_r \mathbf{e}_o \end{bmatrix}, \qquad w_r = 0.35
   $$

   Koreksi sendi $\Delta\mathbf{q}$ dihitung dengan dua metode pembanding:
   - **Jacobian Murni (Moore-Penrose Pseudo-Inverse):** $\Delta\mathbf{q} = J_w^+ \mathbf{e}_w$ (`rcond = 1e-4`).
   - **Damped Least Squares (DLS Adaptif):** $\Delta\mathbf{q} = J_w^T (J_w J_w^T + \lambda^2 I_6)^{-1} \mathbf{e}_w$ dengan $\lambda = 0.04$ saat galat masih besar dan $\lambda = 0.01$ saat mendekati target.
   
   Keduanya dilengkapi pembatasan langkah (`max_dq ≤ 0.22 rad`), *backtracking line search* (`gain ∈ {1, 0.5, 0.25, 0.125, 0.0625}`), dan pencarian *multi-seed* untuk memilih solusi dengan perpindahan sendi minimum.

### 2.4 Mekanisme Grip & Geometri Serah-Terima Bebas Tabrakan / Bebas Jatuh
1. **Pick di Plane 1 (`NED_1`):** Gripper menghadap ke bawah (`z_tcp = [0, 0, -1]`) dan mencengkeram **`1.5 cm` di bawah ujung atas tongkat** (`z_pick = 0.065 m`), sehingga `6.5 cm` badan tongkat menjulur keluar sepanjang sumbu $+z_{\text{tcp}}$.
2. **Pitch ke Estafet Horizontal (`z = 0.380 m`):** Saat Robot A memutar gripper ke arah horizontal **`+X`** (`R_world_posX`) di `HANDOFF_A_HOLD = (-0.025, 0.000, 0.380)`, tongkat sepanjang `8.0 cm` terbentang horizontal pada rentang **`X ∈ [-0.040, +0.040]`**:
   - Rahang Robot A menjepit ujung kiri pada `X ∈ [-0.035, -0.015]`.
   - Ujung kanan tongkat menjulur bebas menuju Robot B hingga `X = +0.040`.
3. **Penerimaan oleh Robot B (`NED_2`):** Robot B mengarahkan gripper horizontal ke **`-X`** (`R_world_negX`) di `HANDOFF_B_PRE = (+0.095, 0.000, 0.380)` (jarak aman `4.5 cm` dari ujung bebas tongkat), lalu maju lurus sepanjang `-X` ke `HANDOFF_B_GRIP = (+0.025, 0.000, 0.380)`:
   - Rahang Robot B menjepit ujung kanan pada `X ∈ [+0.015, +0.035]`.
   - **Celah bersih antar-ujung kedua rahang = `3.0 cm` (`X = -0.015` hingga `+0.015`)** → mustahil bertabrakan.
   - Kedua rahang sama-sama membuka secara horizontal sepanjang sumbu `±Y` (sejajar lingkaran penampang silinder).
4. **Serah-Terima Tanpa Jatuh Bebas:** Robot B menutup rahang penuh (`GENGGAM`) **sebelum** Robot A membuka rahang (`LEPAS`), sehingga tongkat **selalu tergenggam minimal oleh satu robot** (penurunan Z terukur **`0.0 mm`**).
5. **Place Vertikal di Plane 2 (`NED_2`):** Saat Robot B memutar kembali gripper ke bawah (`z_tcp = [0, 0, -1]`), ujung tongkat yang sebelumnya berada di bawah (Plane 1) kini menghadap ke atas, dan ujung atas sebelumnya menghadap ke bawah — karena silinder simetris atas-bawah, tongkat turun mulus dan berdiri tegak sempurna di pusat zona warna (`z_place = 0.212 m`).

### 2.5 Perencanaan Lintasan Kartesian & Catatan Batas Mekanis `joint_1`
- **Lintasan Lurus Kartesian (`plan_cartesian_line`):** Interpolasi linear posisi $\mathbf{p}(s)$ dan geodesik SLERP orientasi $R(s) = R_0 \exp(s \log(R_0^T R_1))$ untuk gerak presisi (`PICK`, `LIFT`, `PITCH_HO`, `HO_EXTEND`, `HO_APPROACH`, `HO_RETRACT`, `PLACE`, `RETRACT`).
- **Ayunan Busur Kartesian *Limit-Aware* (`plan_cartesian_arc`):** Mengayunkan lengan dalam koordinat silindris $(r, \theta, z)$ dengan kelengkungan angkat sinus (`arc_lift`) sehingga menjauhi sumbu singular pusat robot `(0, 0, z)` dan menjaga gripper selalu menghadap ke bawah selama membawa objek.
- **Catatan Batas Fisik `joint_1` di `Ned.proto`:** Motor `joint_1` pada `Ned.proto` memiliki batas mekanis keras `minPosition = -2.8`, `maxPosition = +2.8` rad (`±160.4°`, rentang total `320.8°`), yang menyisakan *dead-zone* selebar `39.2°` di sisi depan (`-Y` saat `yaw = 0°`). Karena tongkat Merah (`180°`) berseberangan lurus dengan titik estafet (`0°`), `plan_cartesian_arc` secara dinamis mengevaluasi kedua arah putar (CW & CCW): jika rute terpendek melintasi batas `±2.8 rad` (seperti tongkat Biru), planner otomatis mengalihkan ke jalur aman agar tidak menabrak *hard-stop* motor.

---

## 3. Perbedaan Utama: Pick & Place 1 Robot (`main`) vs Cobot 2 Robot (`cobot`)

| Aspek | Pick & Place 1 Robot (`main`) | Cobot 2 Robot (`cobot`) |
| :--- | :--- | :--- |
| **Lingkungan Webots** | 1 lantai datar `RectangleArena` (checkerboard), 1 robot `Ned` di `(0, 0, 0)` | 2 plane bertingkat (`z = 0.00 m` & `z = 0.14 m`) tanpa checkerboard, 2 robot sejajar di `(-0.30, 0, 0)` & `(+0.30, 0, 0.14)` |
| **Objek Kerja** | 3 kubus kecil `2 × 2 × 2 cm` (`SolidBox`, massa `0.001 kg`) | 3 tongkat silinder vertikal `d = 2.2 cm × h = 8.0 cm` (`Solid` + `Cylinder`, massa `0.005 kg` + `Damping`) |
| **Transformasi Frame** | Statis memakai konstanta `ROBOT_BASE_POS` & `ROBOT_BASE_YAW` | Dinamis via kelas `RobotFrameTransform` membaca pose aktual dari `Supervisor.getSelf()` |
| **Model DH & Tool** | Offset `beta5` digabung di Joint 5 (orientasi z-axis miring `9.2°` jika $q_6 \neq 0$) | Offset tool dipisah sebagai `p_tool_local` setelah Joint 6 sehingga orientasi 6-DOF eksak untuk semua $q_6$ |
| **Matriks Jacobian** | Hanya Jacobian posisi $J_v \in \mathbb{R}^{3 \times 6}$ dengan konstrain vertikal | **Hibrida:** $3 \times 6$ vertikal untuk *pick/place* + **Jacobian Geometris Utuh $6 \times 6$** ($[J_v; J_\omega]$) untuk fase *pitch* & estafet |
| **Galat & Orientasi IK** | Hanya galat posisi Euclidean $\|\mathbf{p}_{\text{tgt}} - \mathbf{p}\|$ | Galat posisi 3D + galat orientasi eksak $\log(R_{\text{tgt}} R^T)^\vee$, pemilihan yaw aman, & SLERP $SO(3)$ |
| **Perencanaan Lintasan** | *Point-to-point* sederhana lewat 1 titik `SAFE_WAYPOINT` | **Garis lurus Kartesian** (`plan_cartesian_line`) + **Ayunan busur Kartesian** (`plan_cartesian_arc`) multi-substep |
| **Arsitektur Controller** | 1 skrip FSM tunggal tanpa komunikasi antar-robot | 1 skrip generik dengan `controllerArgs` (`"A"` / `"B"`) + sinkronisasi real-time melalui `customData` Supervisor |
| **Verifikasi & Evaluasi** | Konsol: konvergensi, galat posisi, iterasi, manipulabilitas, cek angkat & XY | Konsol + **ekspor otomatis JSON & CSV**: pisah metrik 3-DOF vs 6-DOF, galat orientasi (`deg`), waktu solver (`ms`), *condition number* $\kappa(J)$, usaha sendi $\sum \|\Delta\mathbf{q}\|$, cek penurunan estafet (`drop_mm`), kemiringan tongkat (`tilt_deg`), serta utilisasi waktu paralel |

---

## 4. Perbedaan Eksekusi Bergantian/Sekuensial (`niryo_ned_pnp`) vs Paralel (`cobot_adv_par`)

### 4.1 Perbedaan dari Sisi Mekanisme Kerja

```text
MODE SEKUENSIAL (niryo_ned_pnp — Total ~93.8 s):
Robot A: [Pick 1 -> HO 1][Tunggu B][Retr -> HOME ........ IDLE ........][Pick 2 -> HO 2][Tunggu B][Retr -> HOME ... IDLE ...][Pick 3 -> HO 3] -> HOME
Robot B: [.... IDLE di HOME ....][HO_PRE -> Grasp 1 -> Place 1 -> HOME][.... IDLE di HOME ....][HO_PRE -> Grasp 2 -> Place 2 -> HOME]...

MODE PARALEL / PIPELINED (cobot_adv_par — Total ~72.9 s, hemat 22.3%):
Robot A: [Pick 1 -> HO 1][Grasp][Retr][Langsung Pick 2 -> HO 2][Grasp][Retr][Langsung Pick 3 -> HO 3][Grasp][Retr -> HOME]
Robot B: [HO_PRE (Siaga!).....][Grasp][Take -> Place 1 -> Langsung HO_PRE!][Grasp][Take -> Place 2 -> Langsung HO_PRE!][Grasp][Take -> Place 3 -> HOME]
```

Ringkasan perbedaan mekanismenya:
1. **Pra-Siaga di Awal (`t = 0`):** Pada mode sekuensial, Robot B diam di `HOME` sampai Robot A tiba di titik estafet. Pada mode paralel, begitu simulasi mulai (`t = 0.06 s`), Robot B langsung bergerak siaga ke `HO_PRE` (`x = +0.095`, jarak aman `4.5 cm` dari ujung tongkat) bersamaan dengan Robot A yang mengambil tongkat 1.
2. **Menghilangkan Kembali ke `HOME` Antar-Iterasi:** Pada mode sekuensial, kedua robot selalu kembali ke `HOME` (`[0..0]`) dan saling menunggu setelah setiap tongkat. Pada mode paralel, setelah `LEPAS`, Robot A langsung mengayun dari `A_PRE` menuju tongkat berikutnya sementara Robot B membawa tongkat sebelumnya ke zona target; begitu `SELESAI` meletakkan, Robot B langsung mengayun kembali ke `HO_PRE` bersamaan dengan Robot A yang menuju titik estafet berikutnya.
3. **Menghindari Pengulangan Singularitas Pergelangan (`HOME`):** Karena pada `HOME` ($q_5 = 0$) sumbu `joint_4` dan `joint_6` kolinear ($\kappa(J) = 10000$), mode sekuensial memaksa Robot B melewati singularitas tersebut **3 kali** (setiap iterasi). Mode paralel hanya memulai dari `HOME` **1 kali** (iterasi pertama), sehingga rata-rata *condition number* 6-DOF Robot B turun drastis lebih dari **2.4×** (dari `924.2` menjadi `376.3`).

### 4.2 Perbedaan dari Sisi Kode Program

| Elemen Kode | Sekuensial ([niryo_ned_pnp.py](file:///c:/Users/Lenovo/Documents/Projects/ppr-pick-n-place/controllers/niryo_ned_pnp/niryo_ned_pnp.py)) | Paralel ([cobot_adv_par.py](file:///c:/Users/Lenovo/Documents/Projects/ppr-pick-n-place/controllers/cobot_adv_par/cobot_adv_par.py)) |
| :--- | :--- | :--- |
| **Status Protokol `customData`** | 4 state per iterasi: `SIAP`, `GENGGAM`, `LEPAS`, `SELESAI` | 6 state per iterasi: **`TUNGGU`**, `SIAP`, `GENGGAM`, `LEPAS`, **`BAWA`**, `SELESAI` |
| **Gerbang Eksklusi Mutual** | Robot A menunggu penuh `<i>:SELESAI` dari Robot B sebelum memulai tugas `i+1` | Robot A tidak menunggu `SELESAI`; cukup gerbang aman `peer_msg != "{i-1}:GENGGAM"` tepat sebelum masuk `A_HOLD` (memastikan Robot B sudah mengirim `BAWA` dan meninggalkan zona estafet) |
| **Fungsi Tunggu Partner** | `wait_for_peer(expected_msg)` (hanya mencocokkan string persis) | `wait_until(predicate, desc)` (mendukung kondisi predikat fleksibel sekaligus mengakumulasi `wait_time_s` untuk menghitung **Utilisasi Robot %**) |
| **Lintasan Kembali Antar-Tugas** | `move_to_joints(q_home)` lalu mulai ulang dari `HOME` | Robot A: `PITCH_RET` (6-DOF) + `ARC_RETURN` (3-DOF) langsung ke `PRE_PICK(i+1)`; Robot B: `ARC_RETURN` (3-DOF tinggi `arc_lift = 0.06 m`) + `PITCH_PRE` (6-DOF) langsung ke `HO_PRE` |
| **Jumlah Waypoint IK (3 Tongkat)** | `177` waypoint (`90` Robot A + `87` Robot B) | `217` waypoint (`110` Robot A + `107` Robot B) karena tambahan waypoint lintasan balik Kartesian yang mulus |
| **Output Evaluasi** | `controllers/niryo_ned_pnp/results/eval_*.json` & `waypoints_*.csv` | `controllers/cobot_adv_par/results/eval_par_*.json` & `waypoints_par_*.csv` (ditambah kolom `active_time_s`, `wait_time_s`, `utilization_pct`) |

---

## 5. Hasil Evaluasi & Analisis Performa (Jacobian Murni vs DLS, Sekuensial vs Paralel)

Seluruh pengujian dijalankan langsung di Webots R2025a dengan kecepatan motor identik (`0.75 rad/s`), toleransi posisi IK `0.5 mm`, dan toleransi orientasi 6-DOF `0.5°`.

### 5.1 Tabel Perbandingan Performa Lengkap (Semua Konfigurasi)

| Metrik Evaluasi | Sekuensial — **DLS** (A / B) | Sekuensial — **Jacobian** (A / B) | **Paralel — DLS** (A / B) | **Paralel — Jacobian** (A / B) |
| :--- | :---: | :---: | :---: | :---: |
| **Durasi Siklus Total 3 Tongkat** | **`93.89 s`** / `93.86 s` | `93.79 s` / `93.76 s` | **`61.54 s`** / **`72.90 s`** | **`61.54 s`** / **`72.86 s`** |
| **Penghematan Waktu vs Sekuensial** | Baseline (`1.00×`) | Baseline (`1.00×`) | **`-20.96 s` (`22.3%`, `1.29×`)** | **`-20.90 s` (`22.3%`, `1.29×`)** |
| **Utilisasi Aktif (Robot A / B)** | — | — | **`88.5%`** / **`75.4%`** | **`88.5%`** / **`75.3%`** |
| **Waktu Tunggu / Idle (A / B)** | — | — | `7.10 s` / `17.92 s` | `7.10 s` / `17.98 s` |
| **Konvergensi Waypoint** | `90/90` / `87/87` (`100%`) | `90/90` / `87/87` (`100%`) | `110/110` / `107/107` (`100%`) | `110/110` / `107/107` (`100%`) |
| **Galat Posisi Mean (mm)** | `0.061` / `0.098` | `0.058` / `0.049` | `0.062` / `0.097` | `0.062` / `0.051` |
| **Galat Posisi Max (mm)** | `0.334` / `0.424` | `0.430` / `0.350` | `0.338` / `0.491` | `0.458` / `0.404` |
| **Galat Orientasi 6-DOF Mean (deg)** | `0.0015` / `0.0145` | `0.0002` / `0.0003` | `0.0054` / `0.0072` | `0.0022` / `0.0001` |
| **Iterasi IK Mean / Max** | `3.78 / 7` & `4.00 / 11` | `3.70 / 15` & `4.34 / 17` | `4.01 / 7` & `3.91 / 11` | `3.95 / 10` & `4.08 / 17` |
| **Waktu Solver Mean (ms/wp)** | **`3.11`** / **`2.84`** | `3.58` / `3.84` | **`3.23`** / **`3.03`** | `3.79` / `3.67` |
| **Manipulabilitas Min 3-DOF** | **`0.01012`** / `0.00945` | `0.00493` / `0.00942` | **`0.01012`** / `0.00945` | `0.00927` / `0.00942` |
| **Condition Number Mean 6-DOF** | `127.0` / `924.2` | `141.7` / `934.7` | `129.4` / **`376.3`** | `150.4` / **`385.3`** |
| **Condition Number Max 6-DOF (A / B)** | **`346.2`** / `10000` | `364.1` / `10000` | **`346.2`** / `10000` | `364.1` / `10000` |
| **Total Usaha Sendi $\sum\|\Delta\mathbf{q}\|$ (rad)** | `26.66` / `27.30` | `26.66` / `27.30` | `32.99` / `32.76` | `32.99` / `32.75` |

### 5.2 Hasil Verifikasi Fisik Supervisor (3 Tongkat)

| Mode & Metode | Angkat `NED_1` (H / M / B) | Penurunan Z Estafet (H / M / B) | Galat XY Target (H / M / B) | Kemiringan Akhir (H / M / B) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sekuensial — DLS | `124.0 / 119.1 / 118.9 mm` | **`0.0 / 0.0 / 0.0 mm`** | `3.6 / 2.1 / 1.0 mm` | `2.9° / 1.2° / 0.4°` | 3/3 Lulus |
| Sekuensial — Jacobian | `124.0 / 119.0 / 118.9 mm` | **`0.0 / 0.0 / 0.0 mm`** | `1.7 / 2.9 / 1.6 mm` | `0.0° / 0.1° / 0.5°` | 3/3 Lulus |
| **Paralel — DLS** | `124.0 / 119.0 / 118.9 mm` | **`0.0 / 0.0 / 0.0 mm`** | `1.0 / 4.3 / 1.9 mm` | `0.7° / 2.0° / 0.7°` | **3/3 Lulus** |
| **Paralel — Jacobian** | `124.0 / 119.0 / 118.9 mm` | **`0.0 / 0.0 / 0.0 mm`** | `1.7 / 3.1 / 1.2 mm` | `0.1° / 0.4° / 0.0°` | **3/3 Lulus** |

### 5.3 Poin Analisis Kunci untuk Pembahasan Laporan
1. **Perbandingan DLS vs Jacobian Murni ($J^+$):**
   - **Keunggulan DLS pada stabilitas & singularitas:** Saat Robot B keluar dari singularitas pergelangan (`HOME`, $q_5 = 0$, $\kappa(J) = 10000$) menuju `HO_PRE`, **DLS hanya membutuhkan `11` iterasi** sedangkan **Jacobian murni membutuhkan `17` iterasi** (**35% lebih cepat konvergen**). Pada Robot A, iterasi maksimum DLS juga konsisten lebih rendah (`7` vs `15` pada sekuensial; `7` vs `10` pada paralel) dengan waktu komputasi rata-rata lebih cepat **`15–25%`** (`2.84–3.23 ms` vs `3.58–3.84 ms`) serta *condition number* maksimum lebih terjaga (`346.2` vs `364.1`).
   - **Karakteristik Jacobian Murni ($J^+$):** Ketika berada jauh dari singularitas, Jacobian murni menghasilkan galat akhir rata-rata sedikit lebih kecil (`0.049–0.062 mm` dan orientasi `≤ 0.002°`) karena tidak memiliki bias redaman $\lambda^2 I$ yang memperkecil langkah akhir, namun berisiko membutuhkan lebih banyak iterasi dan komputasi lebih lambat pada konfigurasi *ill-conditioned*.
2. **Perbandingan Sekuensial vs Paralel:**
   - **Efisiensi Waktu Nyata:** Dengan kecepatan motor yang persis sama, mekanisme paralel memangkas waktu siklus dari **`93.86 s` menjadi `72.90 s`** (**hemat `20.96 detik` atau `22.3%`**, percepatan **`1.29×`**), dengan utilisasi kerja aktif mencapai **`88.5%`** (Robot A) dan **`75.4%`** (Robot B).
   - **Kualitas Kinematika Lebih Baik:** Menghilangkan kepulangan berulang ke `HOME` antar-iterasi menurunkan rata-rata *condition number* 6-DOF Robot B dari **`924.2` menjadi `376.3`** (turun `59.3%`), sekaligus mempertahankan akurasi fisik yang sama tingginya (penurunan estafet `0.0 mm`, galat peletakan `≤ 4.3 mm`, kemiringan `≤ 2.0°`).
   - **Trade-off:** Mode paralel menghasilkan jumlah waypoint IK (`217` vs `177`) dan total usaha sendi $\sum\|\Delta\mathbf{q}\|$ sedikit lebih tinggi (`~32.8 rad` vs `~27.0 rad`) karena pergerakan balik eksplisit berbasis busur Kartesian (`ARC_RETURN` + `PITCH_RET`/`PITCH_PRE`), namun memberikan lintasan yang jauh lebih terprediksi, mulus, dan bebas tabrakan saat kedua robot bergerak bersamaan.

---

## 6. Struktur Berkas & Cara Menjalankan

```text
worlds/
  niryo-ned-pnp.wbt                  World 2-level cobot — mode SEKUENSIAL (controller: niryo_ned_pnp)
  niryo-ned-cobot-par.wbt            World 2-level cobot — mode PARALEL    (controller: cobot_adv_par)
controllers/
  niryo_ned_pnp/
    ik_solver.py                     Solver FK, Jacobian 3x6 & 6x6 (DLS/Jacobian), Line & Arc Planner
    niryo_ned_pnp.py                 Controller dual-robot mode sekuensial + ekspor evaluasi
    results/                         Data JSON & CSV benchmark mode sekuensial (DLS & Jacobian)
  cobot_adv_par/
    ik_solver_par.py                 Solver mandiri untuk paket controller paralel
    cobot_adv_par.py                 Controller dual-robot mode paralel (pipelined) + metrik utilisasi
    results/                         Data JSON & CSV benchmark mode paralel (DLS & Jacobian)
laporan.md                           Rangkuman lengkap mekanisme, perbandingan, & hasil evaluasi
```

- **Menjalankan Mode Sekuensial:** Buka `worlds/niryo-ned-pnp.wbt` di Webots R2025a lalu klik **Play**.
- **Menjalankan Mode Paralel:** Buka `worlds/niryo-ned-cobot-par.wbt` di Webots R2025a lalu klik **Play**.
- **Mengganti Metode IK (`dls` ↔ `jacobian`):** Ubah variabel `METHOD` di awal skrip controller atau atur variabel lingkungan `IK_METHOD=jacobian` / `IK_METHOD=dls`.
