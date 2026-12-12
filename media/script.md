Ran check workspace file changes
Analyzed niryo-ned-pnp.wbt:L1-120
Analyzed ik_solver.py:L1-299
Analyzed niryo_ned_pnp.py:L1-327

Berikut adalah draf bagian **Deskripsi Kode Program** yang disusun dengan gaya penulisan laporan proyek/praktikum, disesuaikan dengan kondisi terbaru dari ketiga berkas utama pada proyek ini.

---

## Deskripsi Kode Program

Sistem simulasi *Pick and Place* pada robot manipulator 6-DOF Niryo Ned terdiri atas tiga berkas utama yang saling terintegrasi, yaitu berkas lingkungan simulasi Webots ([niryo-ned-pnp.wbt](file:///d:/Projects/ppr-pick-n-place/worlds/niryo-ned-pnp.wbt)), modul pemodelan kinematika dan *solver* *Inverse Kinematics* ([ik_solver.py](file:///d:/Projects/ppr-pick-n-place/controllers/niryo_ned_pnp/ik_solver.py)), serta *controller* utama berbasis *Finite State Machine* ([niryo_ned_pnp.py](file:///d:/Projects/ppr-pick-n-place/controllers/niryo_ned_pnp/niryo_ned_pnp.py)).

---

### 1. Berkas Dunia Simulasi (`worlds/niryo-ned-pnp.wbt`)

Berkas [niryo-ned-pnp.wbt](file:///d:/Projects/ppr-pick-n-place/worlds/niryo-ned-pnp.wbt) merupakan definisi lingkungan simulasi dalam format `#VRML_SIM R2025a utf8` untuk simulator Webots R2025a. Berkas ini memuat lima prototipe eksternal (`EXTERNPROTO`), yaitu `TexturedBackground`, `TexturedBackgroundLight`, `RectangleArena`, `Ned`, dan `SolidBox`. Secara garis besar, komponen di dalam berkas ini terbagi menjadi tiga bagian:

1. **Pengaturan Lingkungan dan Kamera**: Mencakup `WorldInfo`, `Viewpoint` untuk sudut pandang kamera utama, `TexturedBackground` beserta pencahayaannya (`TexturedBackgroundLight`), serta lantai arena datar (`RectangleArena`).
2. **Konfigurasi Robot (`Ned`)**: Node robot Niryo Ned ditempatkan pada titik asal koordinat dunia `(0, 0, 0)` dengan `controller "niryo_ned_pnp"` dan properti `supervisor TRUE`. Pengaktifan mode `supervisor` memungkinkan *controller* membaca posisi aktual setiap kotak di dunia simulasi secara langsung untuk keperluan verifikasi keberhasilan angkat dan peletakan.
3. **Objek Kerja (Kotak dan Area Target)**: Terdiri atas tiga kotak berwarna (objek dinamis dengan properti `Physics` bermassa `0,001 kg`) di sisi $+X$ sebagai zona ambil (*pick*) dan tiga pelat area target statis (tanpa `Physics`) di sisi $-X$ sebagai zona letak (*place*), dengan rincian sebagai berikut:

| DEF Node | Nama Objek | Posisi `(X, Y, Z)` (m) | Dimensi `(p × l × t)` (m) | Keterangan |
| :--- | :--- | :---: | :---: | :--- |
| `GREEN_BOX` | `green_box` | `(0,24; 0,10; 0,01)` | `0,02 × 0,02 × 0,02` | Kotak hijau, massa `0,001 kg` |
| `RED_BOX` | `red_box` | `(0,24; 0,00; 0,01)` | `0,02 × 0,02 × 0,02` | Kotak merah, massa `0,001 kg` |
| `BLUE_BOX` | `blue_box` | `(0,24; -0,10; 0,01)` | `0,02 × 0,02 × 0,02` | Kotak biru, massa `0,001 kg` |
| `GREEN_AREA` | `green_area` | `(-0,24; 0,14; 0,0025)` | `0,10 × 0,10 × 0,005` | Area target hijau (statis) |
| `RED_AREA` | `red_area` | `(-0,24; 0,00; 0,0025)` | `0,10 × 0,10 × 0,005` | Area target merah (statis) |
| `BLUE_AREA` | `blue_area` | `(-0,24; -0,14; 0,0025)` | `0,10 × 0,10 × 0,005` | Area target biru (statis) |

---

### 2. Modul Kinematika dan Solver IK (`controllers/niryo_ned_pnp/ik_solver.py`)

Berkas [ik_solver.py](file:///d:/Projects/ppr-pick-n-place/controllers/niryo_ned_pnp/ik_solver.py) mengimplementasikan kelas `NiryoNedIK` berbasis pustaka `numpy` sebagai modul kinematika mandiri untuk manipulator 6-DOF Niryo Ned. Kelas ini disusun ke dalam enam bagian fungsional utama:

1. **Inisialisasi Parameter DH dan Batas Sendi (`__init__`)**
   Mendefinisikan tabel *Standard Denavit-Hartenberg* (`self.dh_params`) sebanyak 6 baris dengan format `[a, alpha, d, theta_offset, theta_sign]` yang telah dikalibrasi terhadap geometri fisik `Ned.proto` hingga titik tengah celah rahang gripper (*Tool Center Point* / TCP). Offset link yang menyiku pada lengan atas (`0,221 m` dan `0,012 m`) serta pergelangan menuju TCP (`0,1042 m` dan `0,0168 m`) dikonversi menggunakan `np.hypot` dan `np.arctan2` (`len_l2`, `beta2`, `len_l5`, `beta5`) dilengkapi kalibrasi halus `a_6 = -0,0007 m`. Bagian ini juga menyimpan batas sudut tiap sendi (`self.joint_limits`) dalam radian serta `limit_margin = 1e-5` rad agar sudut hasil IK tidak membentur batas mekanis motor.
2. **Forward Kinematics (`dh_matrix`, `forward_kinematics`)**
   Fungsi `dh_matrix` membentuk matriks transformasi homogen $4 \times 4$ untuk tiap sendi, sedangkan `forward_kinematics(q)` menghitung sudut DH efektif $\theta_i = s_i q_i + \theta_{\text{offset},i}$ dan mengalikan keenam matriks secara berurutan ($T_0^1 \cdots T_0^6$) untuk menghasilkan posisi 3D TCP `(x, y, z)` terhadap frame dasar robot beserta daftar transformasi kumulatif tiap frame.
3. **Matriks Jacobian dan Manipulabilitas (`compute_position_jacobian`, `compute_manipulability`)**
   `compute_position_jacobian(q)` membentuk *Geometric Position Jacobian* berukuran $3 \times 6$ untuk enam sendi revolute melalui hasil kali silang $J_{v,i} = (s_i\,\mathbf{z}_{i-1}) \times (\mathbf{p}_{\text{end}} - \mathbf{p}_{i-1})$. Fungsi `compute_manipulability(J)` menghitung indeks manipulabilitas Yoshikawa $w = \sqrt{\det(J J^T)}$ sebagai indikator kedekatan konfigurasi robot terhadap singularitas.
4. **Utilitas Batas Sendi, Konstrain Vertikal, dan Workspace (`clamp_joints`, `apply_vertical_constraint`, `is_within_rough_workspace`)**
   * `clamp_joints` membatasi vektor sudut sendi agar selalu berada di dalam rentang aman motor.
   * `apply_vertical_constraint` menjaga orientasi gripper selalu tegak lurus menghadap ke bawah dengan mengunci $q_4 = 0$, $q_6 = 0$, dan $q_5 = (q_2 + q_3) - \pi/2$.
   * `is_within_rough_workspace` melakukan penyaringan awal target yang berada di luar batas kasar ruang kerja ($r_{xy} \le 0{,}65\text{ m}$ dan $-0{,}15 \le z \le 0{,}70\text{ m}$).
5. **Iterasi Numerik IK Single-Seed dan Backtracking Line Search (`_effective_jacobian`, `_run_iteration`)**
   * `_effective_jacobian` menyesuaikan kolom Jacobian menggunakan aturan rantai (*chain rule*) ketika mode `keep_vertical=True` aktif, yakni menambahkan kolom `J[:, 4]` ke kolom `J[:, 1]` dan `J[:, 2]` serta mengenolkan kolom sendi 4–6.
   * `_run_iteration` menjalankan iterasi numerik dari satu tebakan awal (`q_seed`) hingga galat posisi memenuhi toleransi (`err_norm <= tol`) atau mencapai `max_iter`. Koreksi sudut $\Delta\mathbf{q}$ dihitung dengan dua pilihan metode:
     * `"jacobian"`: *Moore-Penrose Pseudo-Inverse* ($\Delta\mathbf{q} = J^+\mathbf{e}$ menggunakan `np.linalg.pinv` dengan `rcond=1e-4`).
     * `"dls"`: *Damped Least Squares* ($\Delta\mathbf{q} = J^T(JJ^T + \lambda^2 I)^{-1}\mathbf{e}$) dengan faktor redaman adaptif $\lambda = 0{,}045$ saat galat $> 15\text{ mm}$ dan $\lambda = 0{,}020$ saat galat $\le 15\text{ mm}$.
   * Untuk menjaga kestabilan linearisasi, langkah perubahan sudut dibatasi maksimal `0,2 rad` per iterasi, kemudian divalidasi dengan *backtracking line search* (`gain` berturut-turut `1.0`, `0.5`, `0.25`, `0.125`, `0.0625`) sehingga pembaruan sudut hanya diterima apabila benar-benar menurunkan galat posisi.
6. **Solver Utama Multi-Seed (`_wrap_angle`, `_generate_seeds`, `solve_ik`)**
   Untuk menghindari jebakan lokal minimum atau batas sendi, `_generate_seeds` membangkitkan sekumpulan tebakan awal yang mencakup konfigurasi sendi saat ini (`q_current`), pose *home*, serta beberapa kombinasi sudut bahu-siku yang diarahkan ke azimut target (`q1_front` dan `q1_back`). Fungsi `solve_ik` menjalankan `_run_iteration` pada kandidat *seed* tersebut dan memilih solusi konvergen dengan perpindahan sudut total paling kecil ($\min \sum (q_{\text{sol}} - q_{\text{curr}})^2$) agar gerakan lengan tetap mulus.

---

### 3. Controller Utama Pick and Place (`controllers/niryo_ned_pnp/niryo_ned_pnp.py`)

Berkas [niryo_ned_pnp.py](file:///d:/Projects/ppr-pick-n-place/controllers/niryo_ned_pnp/niryo_ned_pnp.py) bertindak sebagai pengendali utama yang menghubungkan simulator Webots (melalui kelas `Supervisor`) dengan modul kinematika `NiryoNedIK` untuk menjalankan proses *Pick and Place* tiga kotak warna secara otomatis. Struktur programnya terdiri dari empat bagian utama:

1. **Konfigurasi Sistem dan Daftar Tugas**
   Mendefinisikan metode IK bawaan (`METHOD = "jacobian"`, dapat diganti melalui variabel lingkungan `IK_METHOD`), posisi serta orientasi dasar robot (`ROBOT_BASE_POS`, `ROBOT_BASE_YAW`), tinggi angkat aman (`Z_OFFSET = 0,10 m`), titik transit aman di depan robot (`SAFE_WAYPOINT = [0.0, 0.22, 0.15]`), serta daftar tugas `TASKS` berisi koordinat global `pick` ($z = 0{,}019\text{ m}$ agar rahang mencengkeram kotak tanpa menyentuh lantai) dan `place` ($z = 0{,}024\text{ m}$ agar kotak diletakkan tepat di atas area setebal `5 mm`). Parameter gerak turut diatur, antara lain kecepatan sendi (`MOTOR_VELOCITY = 0,5 rad/s`), kecepatan gripper (`GRIPPER_SPEED = 0,01 m/s`), posisi buka/tutup rahang (`0,01 m` / `-0,01 m`), jeda cengkeram dan lepas (`80` dan `25` *step*), ambang tiba (`REACH_THRESHOLD = 0,008 rad`), batas waktu per gerakan (`MAX_WAIT_STEPS = 300`), serta toleransi konvergensi IK (`IK_TOLERANCE = 5e-4 m` atau `0,5 mm`).
2. **Transformasi Koordinat Global ke Lokal (`world_to_dh_frame`)**
   Mengonversi setiap koordinat target dari frame global (*World*) Webots ke frame lokal dasar robot melalui translasi terhadap `ROBOT_BASE_POS`, rotasi sumbu Z sebesar `-ROBOT_BASE_YAW`, serta penambahan kompensasi opsional `GRIPPER_Z_OFFSET`.
3. **Inisialisasi Perangkat dan Fungsi Pendukung (`main`)**
   Mengaktifkan enam aktuator sendi (`joint_1` hingga `joint_6`) beserta enam sensor posisinya (`joint_1_sensor` hingga `joint_6_sensor`) dan dua aktuator rahang gripper (`gripper::left` dan `gripper::right`). Fungsi bantu yang disediakan meliputi:
   * `command_move(target_dh, label)`: menghitung solusi sudut melalui `ik.solve_ik(..., keep_vertical=True)`, mencatat metrik performa (status konvergensi, galat posisi dalam mm, jumlah iterasi, dan manipulabilitas minimum) ke konsol serta `metrics_log`, lalu mengirimkan perintah sudut ke motor.
   * `arrived()`: memeriksa apakah norma selisih sudut aktual terhadap target sudah di bawah `REACH_THRESHOLD` atau melewati batas `MAX_WAIT_STEPS`.
   * `get_box_world_pos(def_name)`: membaca posisi fisik kotak secara *real-time* melalui API `Supervisor`.
   * `print_summary()`: menampilkan rekapitulasi performa IK (jumlah *waypoint* konvergen, rata-rata galat posisi, rata-rata iterasi, dan manipulabilitas minimum) di akhir simulasi.
4. **Loop Utama Berbasis Finite State Machine (FSM)**
   Seluruh siklus pemindahan setiap kotak dikendalikan secara berurutan melalui transisi *state* berikut:
   * `INIT`: memeriksa antrean tugas `TASKS`; mencatat ketinggian awal kotak dan memerintahkan gerak ke posisi aman di atas kotak (`pick + Z_OFFSET`).
   * `PRE_PICK` $\rightarrow$ `PICK` $\rightarrow$ `GRASP`: menurunkan TCP tepat ke koordinat `pick`, menutup kedua rahang gripper, dan menunggu selama `GRASP_WAIT_STEPS` agar cengkeraman stabil.
   * `LIFT`: mengangkat kotak setinggi `Z_OFFSET`, kemudian memverifikasi melalui `Supervisor` (`[CEK ANGKAT]`) bahwa kotak benar-benar terangkat minimal `40 mm` dari posisi awalnya.
   * `TRANSIT` $\rightarrow$ `PRE_PLACE` $\rightarrow$ `PLACE` $\rightarrow$ `RELEASE`: memindahkan kotak melewati `SAFE_WAYPOINT` untuk mencegah tabrakan, menuju posisi di atas area tujuan, menurunkan kotak ke koordinat `place`, membuka rahang gripper, dan menunggu `RELEASE_WAIT_STEPS`.
   * `RETRACT`: menarik lengan kembali ke atas, lalu memverifikasi galat posisi XY aktual kotak terhadap target area (`[CEK TARUH]`) agar tidak melenceng melebihi `30 mm`, sebelum beralih ke kotak berikutnya.
   * `GO_HOME` $\rightarrow$ `DONE` (atau `ERROR` $\rightarrow$ `HALT`): setelah seluruh kotak selesai dipindahkan, robot kembali ke posisi nol (`[0, 0, 0, 0, 0, 0]`) dan mencetak ringkasan performa IK; apabila terjadi kegagalan IK atau verifikasi fisik, robot langsung berhenti aman pada posisi terakhir. Jika variabel lingkungan `WEBOTS_AUTO_QUIT=1` aktif, simulasi akan ditutup secara otomatis.