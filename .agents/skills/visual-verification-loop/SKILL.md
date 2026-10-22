---
name: visual-verification-loop
description: Rigorous 4-step engineering verification loop with screen recording, visual evidence analysis (Gazebo/RViz), and iterative feedback until functionality is fully proven.
when_to_use: "When working on complex multi-robot behaviors, visual simulations (Gazebo, RViz, web UI), navigation coordination, or when the user requires definitive visual proof of task success via screen recording and snapshot analysis. Triggers: screen record, visual test, gazebo verification, rviz freeze, engineering loop."
allowed-tools: [Read, Write, Edit, Grep, Glob, Bash, view_file]
version: 1.0.0
effort: high
---

# Visual Verification Loop — Mühendislik Geri Besleme Döngüsü

> "Görsel ve operasyonel kanıt olmadan bir sistemin çalıştığı iddia edilemez. Mühendis gibi planla, çözümü üret, ekran kaydıyla görerek doğrula; çalışmıyorsa ilk adıma dönerek yinele."

---

## 🎯 Temel Felsefe

Karmaşık çoklu robot sistemlerinde (ROS 2, Gazebo, Nav2, RViz) terminal çıktısı veya derleme başarısı yeterli değildir. Robotların birbirine çarpması, haritada sapması, senkronizasyon kayıpları veya GUI kilitlenmeleri yalnızca **canlı görsel gözlem ve ekran kayıtları** ile kesin olarak tespit edilebilir.

---

## 🔁 4 Aşamalı Mühendislik Protokolü

```mermaid
graph TD
    A["1. Mühendis Gibi Planla<br/>(Kök Neden & Mimari Hipotez)"] --> B["2. Plana Yönelik Çözüm Üret<br/>(Savunmacı Uygulama & Derleme)"]
    B --> C["3. Görsel Kontrol<br/>(Ekran Kaydı & Gazebo/RViz İnceleme)"]
    C --> D{"Çözüm Gerçekten<br/>İşe Yaradı mı?"}
    D -- "HAYIR (Sapma/Hata var)" --> A
    D -- "EVET (Kanıtlandı)" --> E["4. Onay & Tamamdır<br/>(Görsel Kanıt Raporu)"]
```

---

### ADIM 1: Mühendis Gibi Düşün ve Planla (Engineering Deconstruction)

1. **Görünür Belirti vs. Kök Neden:**
   - Sorunu yüzeysel değil, fiziksel ve mimari düzeyde ayrıştırın.
   - Örnek: "Robotlar duvara gidiyor" → Kök Neden: 1.4m dar koridorda robotun LiDAR'ı partnerini statik engel katmanına işliyor; global maliyet haritası koridoru bloke sayıp robotu yan koridora yönlendiriyor.
2. **Kısıtlar & Çoklu Ajan Dinamikleri:**
   - Robot boyutları, koridor genişliği, LiDAR tarama irtifası, ağ gecikmesi, GPU/Wayland arayüz çakışmaları.
3. **Net Başarı Kriterleri Belirle:**
   - Kutunun Gazebo ve RViz'de robotlar arasında havada taşınması.
   - 2 robotun birbirinden 1.1 metreden fazla ayrılmaması (konvoy/tandem intizamı).
   - RViz'in donmadan akıcı çalışması.

---

### ADIM 2: Plana Yönelik Çözüm Üret (Implementation)

1. **Mimariye Sadık Kalın:**
   - Adım 1'de belirlenen hipoteze tam uygun, yan etkisiz (blast radius kontrollü) kod yazın.
2. **Savunmacı Programlama (Defensive Programming):**
   - Tolerans sınırları, kopma önleme mekanizmaları (leash/tether), fallback zamanlayıcıları.
3. **Paketleri Derleyin ve Birim Testleri Çalıştırın:**
   ```bash
   colcon build --symlink-install
   source install/setup.bash && pytest <ilgili_testler>
   ```

---

### ADIM 3: Görsel ve Operasyonel Kontrol (Visual & Screen Recording)

1. **Canlı Ekran Kaydediciyi Başlatın:**
   - Simülasyonu başlatmadan önce arka planda ekran kaydediciyi devreye alın:
   ```bash
   python3 scripts/screen_recorder.py --duration 30 --fps 10
   ```
2. **Simülasyonu Çalıştırın:**
   ```bash
   ros2 launch colony_bringup system.launch.py
   ```
3. **Görsel Enstantaneleri (Snapshots) İnceleyin:**
   - Alınan ekran görüntülerini `view_file` ile inceleyin.
   - RViz dondu mu? Gazebo'da robotlar birlikte mi hareket ediyor? Kutu robotların arasında mı duruyor?

---

### ADIM 4: Karar ve Geri Besleme Döngüsü (Decision & Loop)

- **Eğer görsel inceleme başarısızsa:**
  - Asla varsayımlarla "olmuş olmalı" demeyin.
  - Görüntüdeki sapmayı tespit edin (örnek: "Robot 2 hala 0.5 saniye geç dönüyor").
  - **Derhal ADIM 1'e geri dönün**, planı güncelleyin ve döngüyü tekrar işletin.
- **Eğer görsel inceleme ve davranış tamamsa:**
  - Kullanıcıya başarıyı görsel kanıtlarıyla (enstantane detayları, metrikler) sunarak "Tamamdır" diyebilirsiniz.

---

## 🛠️ Yardımcı Araçlar

Skill bünyesinde yer alan `scripts/screen_recorder.py` aracı ile doğrudan X11/Wayland ekranı video ve periyodik kareler halinde kaydedilebilir.
