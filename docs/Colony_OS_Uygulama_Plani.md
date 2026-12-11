# COLONY-OS — Uygulama Planı (v2.1 — MARVEL × Colony-OSv2 + Faz 6–7)

Proje: Kraliçe-İşçi modeline dayalı çok robotlu görev yönetimi
Kaynak: "COLONY-OS: Master Mühendislik Şartnamesi ve AI Çalışma Planı" + Colony_OS_Project_Plan.docx
Durum: FAZ 6–7 ALTYAPISI TAMAMLANDI ✅ (Faz 1–5C ve Faz 6–7 `colony_logger` + deney/grafik otomasyonu hazır).
Tarih: 9 Aralık 2026 (Son Güncelleme)

## 0. Nasıl İlerleyeceğiz

- Her faz ayrı bir oturum/iş paketi olarak ele alınır. Faz bitince bu dokümandaki doğrulama komutları sunulur ve AI durur.
- Bir sonraki faza yalnızca kullanıcı "Onaylıyorum, sonraki adıma geç" dedikten sonra geçilir.
- Şartnamedeki paket isimleri, mesaj alanları, topic isimleri, namespace'ler, koordinatlar ve toleranslar DEĞİŞTİRİLMEZ.
- Şartnamede tanımlı olmayan boşluklar için alınan kararlar Bölüm 2'de "Onaylanmış Tasarım Kararları" olarak listelenmiştir (kullanıcı tarafından 18.10.2026'da onaylandı).
- Her faz sonunda bu doküman güncellenir (durum tablosu, Bölüm 12).

## 1. Sabit Çerçeve (Şartnameden — Değiştirilemez)

### 1.1 Teknoloji

| Bileşen | Seçim |
| --- | --- |
| İşletim sistemi | Ubuntu 22.04 LTS |
| ROS | ROS 2 Humble |
| Simülasyon | Gazebo Fortress (ros_gz_sim, ros_gz_bridge) — gazebo_ros YASAK |
| Navigasyon | Nav2 (Humble), hazır 2D harita, SLAM YOK |
| Dil | Python 3.10+ |
| Kapsam dışı | Kamera/görüntü işleme, MoveIt 2, canlı SLAM |

### 1.2 Paketler

| Paket | Derleme Tipi | İçerik |
| --- | --- | --- |
| colony_interfaces | ament_cmake | 5 adet .msg |
| colony_description | ament_cmake | warehouse.sdf, kutu modelleri, robot modeli, harita, box_spawner.py |
| colony_navigation | ament_cmake | Nav2 parametreleri, namespace'li Nav2 launch |
| colony_bringup | ament_cmake | Sistem launch dosyaları |
| colony_config | ament_python | config.py (tüm sabitler) |
| colony_queen | ament_python | queen_node.py, fcfs_allocator.py, auction_allocator.py, coalition_manager.py |
| colony_worker | ament_python | worker_node.py, explorer.py, box_detector.py |
| colony_logger | ament_python | logger_node.py, analyze_results.py |

### 1.3 Robotlar ve Geometri

| Öğe | Değer |
| --- | --- |
| Kraliçe | colony_queen (yazılım düğümü) |
| İşçiler | worker_1 (-5.0, 1.5), worker_2 (-5.0, 0.0), worker_3 (-5.0, -1.5) |
| Depo | X ∈ [-7.5, 7.5], Y ∈ [-5.0, 5.0], merkez (0, 0) |
| Teslimat noktası | (-6.0, 0.0) |
| Raflar (kalınlık 0.6 m) | X ∈ [-2.0, 4.0]; Y = 3.0, 1.0, -1.0, -3.0 |
| Güvenli koridorlar | Y = 4.0, 2.0, 0.0, -2.0, -4.0 |

### 1.4 Kutular

| Tip | Renk | Boyut | Kütle | Robot | Adet |
| --- | --- | --- | --- | --- | --- |
| Box-1 (box_light) | Yeşil | 0.3 m küp | 5 kg | 1 | 4 |
| Box-2 (box_medium) | Sarı | 0.4 m küp | 15 kg | 2 | 4 |
| Box-3 (box_heavy) | Kırmızı | 0.5 m küp | 30 kg | 3 | 2 |

Spawn kuralları: X ∈ [-1.5, 6.5]; Y = rastgele koridor + en fazla ±0.25 m sapma; kutular arası mesafe ≥ 1.5 m; raf, duvar veya robot üzerine kutu konmaz.

### 1.5 Sabit Toleranslar (config.py)

| Sabit | Değer |
| --- | --- |
| DETECTION_RADIUS | 1.5 m |
| ARRIVAL_TOLERANCE | 0.25 m |
| AUCTION_TIMEOUT | 1.0 s |
| Hedef ofseti | 1. robot (X, Y-0.6) · 2. robot (X+0.6, Y) · 3. robot (X-0.6, Y) |

## 2. Onaylanmış Tasarım Kararları (Şartname Boşlukları)

Şartnamede tanımlanmamış ama sistemin çalışması için gerekli olan noktalar. Kullanıcı 18.10.2026'da önerilen seçenekleri onayladı.

| # | Konu | Karar | Gerekçe |
| --- | --- | --- | --- |
| K1 | Robot modeli | TurtleBot3 Burger; Fortress eklentileriyle yazılmış kendi SDF modelimiz (diff-drive, gpu_lidar, odometri, joint state) | turtlebot3_gazebo paketi Gazebo Classic'e bağlı. Burger ~0.18 m, 1.4 m'lik koridorlarda daha güvenli. |
| K2 | Kilitlenme önleme | WAITING durumundaki robot geri çağrılabilir. Bıraktığı kutu bilinen koordinatıyla priority_queue'da kalır. **Öncelik kuralı:** az robot isteyen kutu önce ele alınır (Box-1 > Box-2 > Box-3); eşitlikte eski keşif zamanı kazanır. Böylece en az robot harcayan görev ilk biter ve serbest kalan robot(lar) sıradaki kutuya yönlendirilir. | 3 robotun hepsi aynı anda farklı kutular bulursa boşta robot kalmaz. Kraliçe en az robot isteyen kutuyu önce çözerek hızla robot serbest bırakır ve kilitlenmeyi kırar. |
| K3 | Keşfe dönüş | Teslimat hedefine varan işçi IDLE olur. IDLE_RESUME_DELAY = 1.0 s içinde yeni GATHER gelmezse kendiliğinden EXPLORING'e geçer. | TaskAssignment'ta yalnızca GATHER/DELIVER var; mesaj şemasını değiştirmeden çözüm. |
| K4 | Logger ölçümü | Logger yalnızca mevcut 5 topic'ten çıkarım yapar (ayrıntı Faz 6). | Yeni mesaj eklenmez. |
| K5 | Geçersiz ofset noktası | Ofset büyüklüğü (0.6 m) korunur. Nokta raf içine veya duvar dışına düşerse aynı büyüklükte, koridor yönünde (X ekseni) alternatif nokta kullanılır. | (X, Y-0.6) bazı durumlarda Raf 3 sınırına veya Y=-5 duvarının dışına düşüyor. |
| K6 | Tekrarlanabilirlik | RANDOM_SEED parametresi. i. FCFS koşusu ile i. Auction koşusu aynı seed'i (aynı kutu yerleşimini) kullanır. | Eşleştirilmiş karşılaştırma, istatistiksel olarak daha adil. |

### 2.1 Ek Teknik Varsayımlar (Faz İçinde Doğrulanacak)

- Ground truth konumlar: Gazebo /world/warehouse/pose/info (Pose_V) → ROS tf2_msgs/TFMessage olarak bridge edilir. box_detector kutu konumlarını buradan okur. Yeni topic tanımı gerekmez.
- Kutu kimlikleri: box_light_1..4, box_medium_1..4, box_heavy_1..2. box_type isimden türetilir (1/2/3).
- Kutu silme: /world/warehouse/remove@ros_gz_interfaces/srv/DeleteEntity bridge edilir. Humble binary sürümünde bu servis yoksa, yedek çözüm olarak `ign service ... /remove` çağrısı yapan bir sarmalayıcı kullanılır (Faz 2B'de test edilir).
- TF yapısı: Nav2 Humble kuralı geçerlidir; her robotun /worker_k/tf ve /worker_k/tf_static topic'leri ayrıdır.
- Varış kontrolü: Nav2 xy_goal_tolerance = 0.20 m seçilir; böylece Kraliçe'nin 0.25 m'lik ARRIVAL_TOLERANCE kontrolü AMCL gürültüsüne rağmen kesin geçer.
- Yalnızca EXPLORING durumundaki robotlar kutu algılar. Kraliçe box_id üzerinden tekilleştirme yapar (bir kutu iki kez görev olamaz).
- Koşu sonu: 10 kutu teslim edildiğinde ya da 10 dakika (sim time) dolduğunda koşu biter.

## 3. FAZ 1 — Temel Altyapı, Paketler ve Mesajlar

### Görevler

- Görev 1.1: Bölüm 1.2'deki 8 paketin iskeletini doğru derleme tipiyle oluştur (package.xml, CMakeLists.txt / setup.py, resource dosyaları).
- Görev 1.2: colony_interfaces içinde 5 mesaj, alanları şartnameyle birebir aynı olacak şekilde tanımlanır:
  - BoxDiscovery.msg: string box_id, uint8 box_type, float64 x, float64 y, string discovered_by
  - WorkerStatus.msg: string worker_id, string state, float64 current_x, float64 current_y
  - BidRequest.msg: string task_id, string box_id, float64 target_x, float64 target_y
  - BidResponse.msg: string task_id, string worker_id, float64 cost_distance
  - TaskAssignment.msg: string task_id, string box_id, uint8 box_type, string phase, string[] assigned_workers, float64[] target_x_list, float64[] target_y_list
- Görev 1.3: colony_config/config.py — Bölüm 1.3–1.5'teki tüm sabitler, waypoint listeleri, ofsetler, kutu tablosu, CSV sütunları, K3 (IDLE_RESUME_DELAY), K6 (RANDOM_SEED, ALGORITHM_MODE) ve koşu süresi.

### Teslim Edilecekler

- src/ altında 8 paket, colony_interfaces/msg/*.msg, colony_config/colony_config/config.py

### 🛑 CHECKPOINT 1 — Doğrulama Komutları [✅ ONAYLANDI - 18.10.2026]

```
cd ~/Colony-OSv2 && colcon build --symlink-install
source install/setup.bash
ros2 interface show colony_interfaces/msg/BoxDiscovery
ros2 interface show colony_interfaces/msg/WorkerStatus
ros2 interface show colony_interfaces/msg/BidRequest
ros2 interface show colony_interfaces/msg/BidResponse
ros2 interface show colony_interfaces/msg/TaskAssignment
python3 -c "from colony_config import config as c; print(c.DETECTION_RADIUS, c.ARRIVAL_TOLERANCE, c.AUCTION_TIMEOUT)"
```

Kabul kriteri: 8 paket hatasız derlenir; 5 mesajın alanları şartnameyle birebir aynıdır; config değerleri 1.5 / 0.25 / 1.0 çıkar.
**Doğrulama Sonucu:** ✅ Başarıyla doğrulandı ve onaylandı.

## 4. FAZ 2A — Depo Dünyası ve Güvenli Rastgele Kutu Spawner

### Görevler

- Görev 2.1: colony_description/worlds/warehouse.sdf
  - 15×10 m zemin, 4 çevre duvarı (iç yüzeyler depo sınırında)
  - 4 raf: 6.0 × 0.6 m, merkezleri (1.0, ±1.0) ve (1.0, ±3.0)
  - Teslimat bölgesi: (-6.0, 0.0) noktasında çarpışmasız, renkli zemin işareti
  - Fortress sistem eklentileri: Physics, UserCommands, SceneBroadcaster, Sensors (ogre2)
- Görev 2.2: Kutu modelleri box_light / box_medium / box_heavy (renk, boyut, kütle, statik) ve box_spawner.py
  - Algoritma: RANDOM_SEED ile başlatılmış RNG → her kutu için X ∈ [-1.5, 6.5], koridor ∈ {-4, -2, 0, 2, 4}, sapma ∈ [-0.25, 0.25]
  - Geçerlilik kontrolleri: kutular arası ≥ 1.5 m, raf/duvar kesişimi yok (kutu yarı boyutu dahil), robot başlangıç bölgesi (X < -2.0) dışında
  - Reddetme örneklemesi (rejection sampling) için deneme limiti var; limit aşılırsa açık hata mesajıyla durur (sessiz başarısızlık yok)
  - Spawn işlemi: ros_gz_sim create; üretilen yerleşim log'a yazılır (seed ile birlikte)
- Launch: colony_bringup/launch/gazebo.launch.py (dünya + spawner)
  - **Uygulama notu:** `headless:=true` launch parametresi eklenecek (Gazebo server-only, GUI yok). Görsel kontrollerde `false`, Faz 7 deney koşularında (`run_experiments.sh`) `true` kullanılarak deneyler ~3x hızlanır.

### 🛑 CHECKPOINT 2A — Doğrulama [✅ ONAYLANDI - 18.10.2026]

```
ros2 launch colony_bringup gazebo.launch.py random_seed:=1
ros2 launch colony_bringup gazebo.launch.py random_seed:=2
```

Kabul kriteri: Depo, 4 raf ve teslimat bölgesi doğru konumda görünür; 10 kutu (4 yeşil, 4 sarı, 2 kırmızı) koridorlarda, raflara ve duvarlara değmeden ve birbirinden ≥ 1.5 m uzakta durur; aynı seed aynı yerleşimi verir.
**Doğrulama Sonucu:** ✅ Başarıyla doğrulandı ve onaylandı. Warehouse dünyası ve güvenli box spawner çalışmaktadır.

## 5. FAZ 2B — 3 Robotun Spawn Edilmesi ve ros_gz_bridge

### Görevler

- Görev 2.3: TurtleBot3 Burger SDF (K1): diff-drive, 360° gpu_lidar, odometri publisher, joint state. worker_1/2/3 başlangıç koordinatlarına, model ve topic isimleri namespace'li olarak spawn edilir.
- Görev 2.4: ros_gz_bridge yapılandırması (YAML), her robot için:
  - /worker_k/cmd_vel (ROS→GZ), /worker_k/odom, /worker_k/scan, /worker_k/tf, /worker_k/joint_states (GZ→ROS)
  - Ortak: /clock, /world/warehouse/pose/info (ground truth), /world/warehouse/remove (DeleteEntity servisi)
  - Servis bridge edilemezse yedek sarmalayıcı devreye alınır (Bölüm 2.1)
- robot_state_publisher her robot için namespace'li çalışır.

### 🛑 CHECKPOINT 2B — Doğrulama [✅ ONAYLANDI - 18.10.2026]

```
ros2 launch colony_bringup gazebo.launch.py
ros2 topic list | grep worker_
ros2 topic pub --once /worker_1/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.2}}"
ros2 topic pub --once /worker_2/cmd_vel geometry_msgs/msg/Twist "{angular: {z: 0.5}}"
ros2 topic echo /worker_3/scan --once
ros2 service call /world/warehouse/remove ros_gz_interfaces/srv/DeleteEntity "{entity: {name: 'box_light_1', type: 2}}"
```

Kabul kriteri: 3 robot sahnede doğru konumdadır; her robot yalnızca kendi cmd_vel'ine tepki verir; odom/scan/tf akar; test kutusu silinir.
**Doğrulama Sonucu:** ✅ Başarıyla doğrulandı ve onaylandı. 3 Burger modeli, GPU LiDAR, odom, scan, tf köprüleri ve silme servisi sorunsuz çalışmaktadır.

## 6. FAZ 3 — Hazır Harita ve Multi-Robot Nav2

### Görevler

- Görev 3.1: generate_map.py ile config'teki geometriden map.pgm + map.yaml üretilir (çözünürlük 0.05 m, 300×200 px, origin [-7.5, -5.0, 0]). Harita, SDF ile aynı sabitlerden üretildiği için uyumsuzluk riski olmaz. Kutular haritada yer almaz (rastgele oldukları için LiDAR ile algılanırlar).
- Görev 3.2: colony_navigation
  - nav2_params.yaml: Burger footprint/robot_radius = 0.12 m, **inflation_radius = 0.25 m** (0.6 m ofset noktası her zaman inflation alanı dışında kalır), xy_goal_tolerance 0.20 m, planner (NavFn, tolerance 0.5)
  - Global/local costmap'te obstacle layer: diğer robotlar ve kutular LiDAR ile görülür
  - multi_nav2.launch.py: her robot için namespace'li AMCL + Nav2 stack, başlangıç pozları config'ten
  - RViz yapılandırması (3 robot)

### 🛑 CHECKPOINT 3 — Doğrulama [✅ ONAYLANDI - 20.10.2026]

```
ros2 launch colony_bringup navigation.launch.py
ros2 run colony_navigation send_fleet_goals.py
```

Kabul kriteri: 3 robot aynı anda farklı hedeflere raflara ve birbirine çarpmadan ulaşır; AMCL lokalizasyonu kararlıdır.
**Doğrulama Sonucu:** ✅ Başarıyla doğrulandı ve onaylandı. worker_1, worker_2 ve worker_3 eşzamanlı olarak Nav2 ile hedeflerine ulaştı (`Goal succeeded`). RViz2 Wayland/NVIDIA optimizasyonları ve başlatma zamanlaması tamamlandı.

## 7. FAZ 4 — Bölgesel Keşif ve Kutu Algılama (colony_worker)

### Görevler

- Görev 4.1: explorer.py — her robot kendi waypoint döngüsünü NavigateToPose ile sonsuz tekrarlar:
  - worker_1: (-1.5, 4.0) → (5.5, 4.0) → (5.5, 2.0) → (-1.5, 2.0)
  - worker_2: (-1.5, 0.0) → (6.0, 0.0) → (6.0, 2.0) → (6.0, -2.0)
  - worker_3: (-1.5, -2.0) → (5.5, -2.0) → (5.5, -4.0) → (-1.5, -4.0)
  - Goal iptali/yeniden başlatma, Nav2 abort durumunda tekrar deneme
- Görev 4.2: box_detector.py — robot pozu (AMCL) ile ground truth kutu konumları karşılaştırılır; mesafe ≤ 1.5 m ve kutu daha önce bildirilmemişse robot durur, WAITING olur ve /box_discovered yayınlanır.
- worker_node.py: durum makinesi (EXPLORING / WAITING / BUSY / IDLE), /worker_status periyodik yayını (ör. 2 Hz), TaskAssignment dinleyicisi (Faz 5'te doldurulacak), K3 IDLE zamanlayıcısı.

### 🛑 CHECKPOINT 4 — Doğrulama [✅ ONAYLANDI - 20.10.2026]

```
ros2 launch colony_bringup navigation.launch.py
ros2 launch colony_worker workers.launch.py
ros2 topic echo /worker_status
ros2 topic echo /box_discovered
```

Kabul kriteri: Robotlar kendi bölgelerinde devriye gezer; kutuya 1.5 m yaklaşınca durur ve doğru box_id / box_type / koordinat ile tek bir bildirim yayınlar.
**Doğrulama Sonucu:** ✅ Başarıyla doğrulandı ve onaylandı. `worker_1`, `worker_2` ve `worker_3` otonom koridor devriyelerini başarıyla yürüttü (`EXPLORING`). 1.5 m RFID menzilinde kutular (`box_medium_3` 1.46m, `box_medium_2` 1.45m, `box_light_3` 1.48m) algılandı, `/box_discovered` konusu üzerinden bildirim yapıldı, RViz2 3D kutu ve metin etiketleri (`/discovered_boxes_markers`) yayınlandı ve robotlar aktif devriye hedeflerini iptal ederek `WAITING` durumuna geçti.

## 8. FAZ 5A — Kraliçe: FCFS, Ofsetli Toplanma ve Öncelikli Sıra

### Görevler

- Görev 5.1: queen_node.py (ROS arayüzü), coalition_manager.py (görev durum makinesi, ROS bağımsız ve test edilebilir), fcfs_allocator.py (boş robot listesindeki ilk uygun robotlar).
- Görev 5.2 — Temel Akış:
  - Box-1: bulan robot doğrudan DELIVER
  - Box-2: bulan + 1 yardımcı (3. robot keşfe devam eder)
  - Box-3: bulan + 2 yardımcı (diğer robotların araması kesilir)
  - Ofsetler: 1. robot (X, Y-0.6), 2. robot (X+0.6, Y), 3. robot (X-0.6, Y); geçersiz noktalarda K5 kuralı. Aynı ofsetler teslimat noktası (-6.0, 0.0) için de kullanılır.
  - GATHER tamamlandı = tüm üyeler hedefe ≤ 0.25 m → DELIVER ataması
  - DELIVER tamamlandı = tüm üyeler IDLE + ≤ 0.25 m → kutu Gazebo'dan silinir, completed listesine eklenir
- Görev 5.3 — Kilitlenme Önleme Algoritması (K2 detay):
  - Kraliçe her /box_discovered geldiğinde şu adımları izler:
    - (a) Kutuyu pending_tasks listesine ekle (box_id, box_type, konum, keşif zamanı, bulan robot).
    - (b) Boş robot sayısı (IDLE + EXPLORING) yeterliyse: doğrudan koalisyon kur ve GATHER ata.
    - (c) Boş robot sayısı yetmiyorsa: kutuyu priority_queue'ya al. Bulan robot eğer hâlâ keşfe devam edebilecek durumda ise (Box-1 zaten kendi başına gider) WAITING kalsın; ancak başka bir görev için çağrılabilir.
    - (d) **Kilitlenme tespiti (her yeni keşifte ve her teslimat sonrasında çalışır):** Eğer boş robot sayısı = 0 VE en az 2 robot WAITING ise → kilitlenme. Çözüm: priority_queue'daki kutuları sırala (az robot isteyen önce, eşitlikte eski keşif). En az robot isteyen kutunun WAITING robotunu + diğer WAITING robotlardan gerekli kadarını o kutuya ata. Geriye kalan WAITING robotların kutuları sırada kalır.
    - (e) Teslimat biten her robot: önce priority_queue kontrol, boşsa K3 zamanlayıcısıyla EXPLORING'e geçiş.
  - Senaryo testi örneği: 3 robot aynı anda 3 farklı Box-2 bulur → Kraliçe en eski keşfedileni seçer, 2 WAITING robotu o kutuya atar, 3. robot kendi kutusunun başında bekler. İlk teslimat bitince serbest kalan 2 robot sıradaki kutuya gider.
- Birim testleri: coalition_manager için senaryo testleri (1/2/3 robot, sıra, K2 kilitlenme senaryoları: 3×Box-2, 2×Box-2+1×Box-3, 1×Box-3+1×Box-2) — pytest, ROS gerektirmez.

### 🛑 CHECKPOINT 5A — Doğrulama [✅ ONAYLANDI - 20.10.2026]

```
colcon test --packages-select colony_queen && colcon test-result --verbose
ros2 launch colony_bringup system.launch.py algorithm_mode:=FCFS random_seed:=1
ros2 topic echo /task_assignment
```

Kabul kriteri: Birim testleri geçer; 1/2/3 robotlu koalisyonlar kurulur; GATHER → DELIVER akışı çalışır; kutular silinir; öncelikli sıra ve geri çağırma çalışır; 10 kutu teslim edilir.
**Doğrulama Sonucu:** ✅ Başarıyla doğrulandı ve onaylandı. `colony_queen` birim testlerinin tümü (`test_box1_single_robot_dispatch`, `test_box2_two_robot_dispatch`, `test_box3_three_robot_dispatch`, `test_phase_transition_gather_to_deliver_and_complete`, `test_k2_deadlock_resolution`, `test_k5_safe_target_offsets`) 6/6 sıfır hata ile geçti. FCFS dağıtıcısı, K5 emniyetli ofsetleri, iki aşamalı (GATHER/DELIVER) durum yönetimi, K2 kilitlenme çözücüsü ve Gazebo silme istemcisi eksiksiz entegre edildi. Master başlatıcı `system.launch.py` oluşturuldu.

## 9. FAZ 5B — Kraliçe: Açık Artırma (Auction)

### Görevler

- Görev 5.3: auction_allocator.py
  - Kraliçe boş robotlara /bid_request gönderir (task_id, box_id, kutu merkezi)
  - İşçi, /worker_k/compute_path_to_pose ile gerçek yol uzunluğunu hesaplar (path noktaları arası toplam mesafe) ve /bid_response ile döner; plan başarısızsa teklif vermez
  - Kraliçe AUCTION_TIMEOUT (1.0 s) dolunca ya da beklenen tüm teklifler geldiğinde açık artırmayı kapatır ve en kısa yollu robot(lar)ı seçer
  - Hiç teklif gelmezse görev priority_queue'ya alınır ve robotlar boşaldığında yeniden açık artırma yapılır
- Mod seçimi config/launch parametresi ile yapılır: ALGORITHM_MODE ∈ {FCFS, AUCTION}.

### 🛑 CHECKPOINT 5B — Doğrulama [✅ DOĞRULANDI - 24.11.2026]

```
ros2 launch colony_bringup system.launch.py algorithm_mode:=AUCTION random_seed:=1
ros2 topic echo /bid_request
ros2 topic echo /bid_response
ros2 topic echo /task_assignment
```

Kabul kriteri: Her açık artırmada en düşük cost_distance değerine sahip robot(lar) seçilir; log'da teklifler ve kazanan görünür.
**Doğrulama Sonucu:** ✅ Başarıyla doğrulandı. `auction_allocator.py` (ROS-bağımsız), `coalition_manager.py` (`AUCTION` + K2 kilitlenme ihalesi + yeniden deneme bekleme süresi), `queen_node.py` (`/bid_request`, `/bid_response`) ve `worker_node.py` (`/worker_k/compute_path_to_pose` gerçek Nav2 yol uzunluğu teklifi) entegre edildi. `17/17` pytest birim testi (`0.34 sn`) geçti. Canlı `AUCTION` (`random_seed:=1`) simülasyonunda 5 çok-robotlu ihalenin tamamı (`17–61 ms`) en kısa yollu işçiyi seçerek erken kapandı (`box_medium_1`: `worker_2: 7.95 m` vs `worker_1: 11.67 m`; `box_medium_4`: `worker_2: 4.94 m` vs `worker_1: 6.40 m`) ve `sim-vision` ile RViz2 görsel kanıtı (`.agent_vision/sim_verify.png`) doğrulandı.

## 9.5 FAZ 5C — 36×24 m Labirent, 120° RGB-D Savaş Sisi, MARVEL 3D↔2D Keşif & Otonom Üsse Dönüş

### Mimari Yükseltmeler

- **36 m × 24 m 23 Duvarlı MARVEL Çıkmaz Sokak Labirenti (`config.py`, `generate_world.py`, `warehouse.sdf`, `map.pgm/yaml`):** `864 m²` arena (`X ∈ [-18, 18]`, `Y ∈ [-12, 12]`), tek koordinat merkezli `0.60 m` 23 duvar (`≥ 2.7 m` geçitler, `186` engelsiz `2.0 m` MARVEL düğümü), Batı teslimat üssü `(-16.0, 0.0)` (`4.5 m` spawn koruma bölgesi) ve başlangıç pozisyonları `(-14.0, +2.0 / 0.0 / -2.0)`.
- **120° RGB-D Kamera & AMCL'siz Canlı Savaş Sisi (`fog_of_war_mapper.py`, `camera_box_detector.py`):** 360° LiDAR ve AMCL yerine 3 robotun `120°` derinlik kameralarından beslenen merkezi `368×248` (`0.10 m/cell`) canlı `/map` yayını; `depthimage_to_laserscan` yerel engel sakınması; `DETECTION_RADIUS = 3.0 m` + `120°` görüş konisi + `/map` açık hücre kapılı kutu tespiti.
- **İnce 3D↔2D Dönüştürücü ile MARVEL (ICRA 2025) İşbirlikçi Keşif (`marvel_planner_node.py`, `graph_manager.py`, `marvel_explorer.py`):** `PolicyNet` (`marvel_finetuned.pth`, RTX 3060 ile ince ayarlı; `36×24 m` 23-duvar labirentte `43` adımda `%95` kaplama, `291.8 m` filo mesafesi vs ham model `52` adım / `387.0 m`). Mesafe orantılı kilit süresi `max(14.0, 6.0 + d/0.25)`, `8.0 sn` duraksama dedektörü, yalnız ziyaret edilen düğüm tabusu, `30 sn` dal kilidi ve aktif ekip arkadaşı fayda düşürmesi.
- **Duvar Sıyrığı Budaması & Kutu Sayısından Bağımsız Üsse Dönüş (`/exploration_complete`, `RETURN_HOME`):** `extract_frontiers_marvel()` duvar dibi 1–2 hücrelik mikro frontier sıyrıklarını temizler; `ExplorationCompletionTracker` (`TOTAL_BOX_COUNT` bilgisi olmadan) `4.0 sn` sıfır frontier veya `%85+` doygunlukta `/exploration_complete` yayınlar ve robotlar `ROBOT_START_POSITIONS` noktalarına dönüp `IDLE` olarak park eder.
- **Yerel Arayüz (`127.0.0.1`) İzolasyonu & Çok-Robot GATHER Dayanıklılığı:** FastDDS SHM/UDPv4 `127.0.0.1` whitelist + `ROS_LOCALHOST_ONLY=1` + `IGN_IP=127.0.0.1` + `GZ_IP=127.0.0.1`; `≥ 0.72 m` akıllı yaklaşma ofsetleri, `resolve_deadlock()` Box-3 ön-alımı (preemption) ve 4 geçişli dış cephe duvar-güvenli `SmoothBoxCarrier`.

### 🛑 CHECKPOINT 5C — Doğrulama Sonucu [✅ ONAYLANDI - 08.12.2026]

- `colcon build --symlink-install`: `8/8` paket hatasız derlendi.
- `ament_flake8`: `0` stil hatası.
- `pytest`: `61/61` birim testi + `45/45` statik kontrat E2E testi = `106/106` test geçti; başsız (headless) canlı Gazebo testlerinde `0` `Network is unreachable`, `0` Nav2 planlama hatası ve sorunsuz `/exploration_complete` tetiklemesi doğrulandı.

## 10. FAZ 6 ve 7 — Logger, Deney Matrisi ve Tez Analizi

### Görev 6.1 — `metrics_tracker.py` & `logger_node.py`

Mevcut ROS 2 mesaj şeması korunarak (`/box_discovered`, `/bid_request`, `/task_assignment`, `/box_completed`, `/worker_status`, `/worker_k/odom`, `/map`, `/exploration_complete`), her koşu için **13 sütunlu görev CSV'si** (`results/<run_id>.csv`) ve **MARVEL keşif / filo özet JSON'ı** (`results/<run_id>_summary.json`) üretilir.

CSV sütunları (`c.CSV_COLUMNS`, birebir bu sırada):
`run_id, algorithm_mode, task_id, box_id, box_type, assigned_workers, discovery_time_sec, gather_complete_time_sec, delivery_complete_time_sec, total_task_duration_sec, coalition_wait_time_sec, total_distance_traveled_m, decision_time_ms`

| Sütun | Kaynak / Tanım (K4) |
| --- | --- |
| discovery_time_sec | `/box_discovered` alındığı sim zamanı |
| decision_time_ms | **Saf algoritma karar süresi:** Kraliçe'nin kutuyu ele aldığı an (`FCFS`'de hemen `<= 2.0 s`, `Auction`'da `BidRequest` anı) ile `TaskAssignment` arası. Kuyruk beklemesi **DAHİL DEĞİLDİR** (`coalition_wait_time_sec` içinde ölçülür). |
| gather_complete_time_sec | `Box-2/3` için `phase=DELIVER` `TaskAssignment` zamanı (`Box-1` için `discovery_time_sec`) |
| delivery_complete_time_sec | `/box_completed` yayınlandığı teslimat tamamlanma zamanı |
| total_task_duration_sec | `delivery_complete_time_sec - discovery_time_sec` |
| coalition_wait_time_sec | `gather_complete_time_sec - discovery_time_sec` (`Box-1` için `0.0`) |
| total_distance_traveled_m | Atanan işçilerin görev boyunca `/worker_k/odom` toplam yolu (K2 preemption uyumlu) |
| assigned_workers | Noktalı virgülle ayrılmış liste (ör. `worker_1;worker_3`) |

Ek olarak `<run_id>_summary.json`; toplam görev süresi (`mission_makespan_sec`), filo mesafesi, `%50/75/85/90/95` Savaş Sisi (`/map`) kaplama eşik zamanları, `/exploration_complete` ve `ALL_PARKED_HOME` zamanları, işçi durum süre dağılımları (`EXPLORING / BUSY / WAITING / IDLE`) ve kesin Deadhead Ratio için kutu koordinatlarını kaydeder.

### Görev 7.1 — `run_experiments.sh` & `analyze_results.py`

- **`run_experiments.sh` (`scripts/run_experiments.py`):** Varsayılan **5 eşleştirilmiş seed (`1–5`) × 2 mod (`FCFS`, `AUCTION`) = 10 koşu**yu `enable_logger:=true` ile başsız çalıştırır ve bitince analizi otomatik tetikler.
- **Türetilmiş metrik — Faydasız Yol Oranı (Deadhead Ratio):** `(total_distance_traveled_m − kutu→teslimat_düz_çizgi × koalisyon_üyesi) / total_distance_traveled_m`.
- **İstatistik & Rapor (`thesis_report_summary.md`, `summary_metrics.csv`, `box_type_breakdown.csv`, `paired_seeds.csv`):** Ortalama ± std, medyan, `%` değişim, paired `t-test` ve `Wilcoxon` p-değerleri.
- **4 Tez Grafiği (300 DPI PNG):**
  - `fig1_task_metrics_comparison.png` (2×2: Görev Süresi, Koalisyon Bekleme, Mesafe, Karar Süresi)
  - `fig2_deadhead_ratio_by_box_type.png` (`Box-1/2/3` kırılımında Deadhead Ratio)
  - `fig3_paired_seed_comparison.png` (Eşleştirilmiş seed bazında Filo Mesafesi & Makespan)
  - `fig4_exploration_and_utilization.png` (MARVEL `/map` Kaplama Eğrisi & İşçi Durum Kullanımı)

### 🛑 CHECKPOINT 6–7 — Doğrulama [✅ ALTYAPI DOĞRULANDI - 09.12.2026]

```
./run_experiments.sh --seeds 1 2 3 4 5 --modes FCFS AUCTION
python3 src/colony_logger/colony_logger/analyze_results.py results/
```

Kabul kriteri: 10 adet 13-sütunlu CSV + `_summary.json` oluşur; `results/analysis/` altında `thesis_report_summary.md` ve 4 adet 300 DPI tez grafiği üretilir.

## 11. Riskler ve Önlemler

| Risk | Olasılık | Önlem |
| --- | --- | --- |
| DeleteEntity servisinin Humble binary'de bulunmaması | Orta | Faz 2B'de test; yedek ign service sarmalayıcısı |
| Ofset noktasının raf içine veya duvar dışına düşmesi | Yüksek | K5 alternatif nokta kuralı + costmap kontrolü |
| Koalisyon kilitlenmesi | Orta | K2 geri çağırma + FIFO priority_queue |
| AMCL gürültüsü nedeniyle varışın algılanmaması | Orta | Nav2 tolerance 0.20 < 0.25 |
| worker_2'nin (6, ±2) noktalarında komşu bölgeyle karşılaşması | Orta | Nav2 dinamik engelden kaçınma; gerekirse hız/bekleme ayarı |
| Bekleyen robotun / kutunun koridoru tıkaması | Orta | Robot 1.5 m'de durur; Burger küçük; inflation ayarı |
| gpu_lidar için GPU/ogre2 gereksinimi | Düşük-Orta | Faz 2B'de test; gerekirse render engine ayarı |
| Gazebo performansı (3 robot + Nav2 ×3) | Orta | real_time_factor takibi, headless deney koşusu |

## 12. Faz Durum Tablosu

| Faz | Kapsam | Durum |
| --- | --- | --- |
| Plan | Bu doküman | Tamamlandı (18.10.2026) |
| Faz 1 | Paketler, mesajlar, config | Tamamlandı & Onaylandı ✅ (18.10.2026) |
| Faz 2A | Depo dünyası, kutu spawner | Tamamlandı & Onaylandı ✅ (18.10.2026) |
| Faz 2B | Robotlar, bridge | Tamamlandı & Onaylandı ✅ (18.10.2026) |
| Faz 3 | Harita, multi-robot Nav2 | Tamamlandı & Onaylandı ✅ (20.10.2026) |
| Faz 4 | Keşif, kutu algılama | Tamamlandı & Onaylandı ✅ (20.10.2026) |
| Faz 5A | Kraliçe FCFS, koalisyon | Tamamlandı & Onaylandı ✅ (20.10.2026) |
| Faz 5B | Auction (Açık Artırma) | Tamamlandı & Doğrulandı ✅ (24.11.2026) |
| Faz 5C | 36×24m labirent, 120° RGB-D Savaş Sisi, MARVEL 3D↔2D, üsse dönüş & 127.0.0.1 | Tamamlandı & Doğrulandı ✅ (08.12.2026) |
| Faz 6–7 | Logger (`metrics_tracker`, `logger_node`), deney matrisi (`run_experiments.sh`) & tez analizi (`analyze_results.py`) | Altyapı Tamamlandı & Birim Testlerle Doğrulandı ✅ (09.12.2026) — Canlı 10-Koşuluk Tez Verisi Toplanmaya Hazır |

## 13. Akademik Sunum ve Rapor Notları (Kod Dışı)

Bu bölüm projenin kapsamını genişletmez; sadece mevcut verilerin raporda nasıl sunulacağına dair ipuçları içerir.

### 13.1 Analiz ve Metrikler

- **Ters Köşe Analizi:** Tartışma bölümüne "Auction Her Zaman Kazanmaz" başlığı ekle. Yalnızca Box-3 (3 robot) senaryosunda zaten tüm robotlar atanmak zorunda olduğundan Auction ile FCFS arasında robot seçimi farkı oluşmaz. Auction'ın asıl gücü Box-1 ve Box-2 görevlerinde ortaya çıkar.
- **Koalisyon Bekleme Süresi (Coalition Wait):** Literatürde çoğu çalışma yalnızca toplam süre ölçer. Bizim ayrı ölçtüğümüz coalition_wait_time_sec metriği, jüri için farklılaştırıcı bir değer.
- **Deadhead Ratio:** analyze_results.py'nin ürettiği bu türetilmiş metrik, Auction'ın "akıllı robot seçiminin" ne kadar mesafe tasarrufu sağladığını somut gösterir.
- **Eşleştirilmiş Çubuk Grafik (Paired Bar Chart):** K6 sayesinde Seed-1'de FCFS vs Auction, Seed-2'de FCFS vs Auction... şeklinde birebir eşleştirilmiş grafik sunulabilir. 5 tekrarlı deneyde bile istatistiksel kanıt gücünü maksimuma çıkarır.

### 13.2 Çerçeveleme ve Sunum

- **Görev Önceliği Gasbı (Task Preemption):** K2 kararını raporda şöyle çerçevele: "Klasik sistemlerde robot görev bulduğunda oraya çivilenir ve sistemi kilitler. COLONY-OS ise Task Preemption yaparak ağır kutunun başındaki robotu, daha hızlı çözülebilecek göreve geçici olarak yönlendirebiliyor."
- **RFID/UWB Analojisi:** Jüri "Neden kamera yok?" derse: "Endüstriyel depolarda kutularda RFID/UWB beacon kullanılır. box_detector.py modülümüz tam olarak bir endüstriyel RFID okuyucuyu simüle etmektedir; ground truth yakınlık tespiti bunun birebir karşılığıdır."
- **Simülasyonsuz Mantık Doğrulama:** coalition_manager.py'nin ROS 2'den bağımsız pytest ile test edilmesi, "Test-Driven Robotics" yaklaşımının kanıtıdır. Tez yazılım mühendisliği kalitesini gösterir.
- **Harita Üretimi Hikayesi:** "SLAM haritalarındaki 5 cm'lik kaymanın 3 robotlu dar koridorlarda yarattığı kaosu, haritayı doğrudan dünya geometrisinin matematiksel ikizi olarak üreterek nasıl sıfırladık" hikayesi.
- **Endüstriyel Geçiş Şeması (1 sayfa):** Kraliçe fiziksel robot olmadığı için, mevcut AGV filosuna donanım eklemeden sadece merkezi bir bilgisayarda colony_queen çalıştırarak sistemin entegre edilebileceği 1 sayfalık bir şema rapora eklenebilir.
- **Sunum Girişi:** "15×10 m depoda 30 kg kırmızı kutu — yanlış çağrılan tek robot tüm vardiyayı nasıl kilitledi" senaryosuyla somut başla, ardından Kraliçe-İşçi çözümüne geç.
