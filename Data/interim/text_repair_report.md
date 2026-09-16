# Text Truncation & UI Repair Report - Task 02

Generated at: `2026-09-02 04:58:56`  
Source: `Data/interim/audit.csv`  
Output: `Data/interim/text_repaired.csv`  

---

## 1. Summary

* **Total rows:** 8,648
* **Candidate rows (`has_truncation=True`):** 402
* **Completed:** 402
* **Failed:** 0
* **Unchanged:** 8,246
* **Processing time:** 1.92 seconds
* **Number of batches:** 21

---

## 2. Batch Statistics

| Batch | Rows | Status |
| :--- | :--- | :--- |
| Batch 001 | 20 | `completed (cached)` |
| Batch 002 | 20 | `completed (cached)` |
| Batch 003 | 20 | `completed (cached)` |
| Batch 004 | 20 | `completed (cached)` |
| Batch 005 | 20 | `completed (cached)` |
| Batch 006 | 20 | `completed (cached)` |
| Batch 007 | 20 | `completed (cached)` |
| Batch 008 | 20 | `completed (cached)` |
| Batch 009 | 20 | `completed (cached)` |
| Batch 010 | 20 | `completed (cached)` |
| Batch 011 | 20 | `completed (cached)` |
| Batch 012 | 20 | `completed (cached)` |
| Batch 013 | 20 | `completed (cached)` |
| Batch 014 | 20 | `completed (cached)` |
| Batch 015 | 20 | `completed (cached)` |
| Batch 016 | 20 | `completed (cached)` |
| Batch 017 | 20 | `completed (cached)` |
| Batch 018 | 20 | `completed (cached)` |
| Batch 019 | 20 | `completed (cached)` |
| Batch 020 | 20 | `completed (cached)` |
| Batch 021 | 2 | `completed (cached)` |

---

## 3. Before / After Examples

### Example 1

Before

Konsistensi Toba Pulp Lestari menerapkan prinsip keberlanjutan dalam operasi usahanya pantas diapresiasi dan didukung, industri lestari seperti TPL adalah masa depan, bencana Sumatera 2025 harus jd pengingat bagi kita semua.. Pakar Unpad: Penguatan Pengelolaan DAS Mendesak untuk Tekan Dampak Banjir di Sumatra - Tribunnews... 42

After

Konsistensi Toba Pulp Lestari menerapkan prinsip keberlanjutan dalam operasi usahanya pantas diapresiasi dan didukung, industri lestari seperti TPL adalah masa depan, bencana Sumatera 2025 harus jd pengingat bagi kita semua.. Pakar Unpad: Penguatan Pengelolaan DAS Mendesak untuk Tekan Dampak Banjir di Sumatra.

### Example 2

Before

Hari Ibu 2025, Meutya Hafid Ajak Jajaran Kemkomdigi Tunjukkan Empati bagi Korban Banjir di Sumatra #bahlillahadalia #kuningkeren #golkarindonesia #partaigolkar #golkarpedia Berita Golkar - Hari Ibu 2025, Meutya Hafid Ajak Jajaran Kemkomdigi Tunjukkan Empati bagi Korban... 1 1 64

After

Hari Ibu 2025, Meutya Hafid Ajak Jajaran Kemkomdigi Tunjukkan Empati bagi Korban Banjir di Sumatra #bahlillahadalia #kuningkeren #golkarindonesia #partaigolkar #golkarpedia Berita Golkar - Hari Ibu 2025, Meutya Hafid Ajak Jajaran Kemkomdigi Tunjukkan Empati bagi Korban Banjir di Sumatra.

### Example 3

Before

Deforestasi, Banjir, dan Kegagalan Politik Hukum Pengelolaan Hutan Banjir besar yang kembali melanda wilayah Aceh dan Sumatra bagian tengah pada awal tahun 2025 tidak dapat dipandang semata-mata sebagai akibat cuaca ekstrem atau perubahan iklim global. view a thread 1 41

After

Deforestasi, Banjir, dan Kegagalan Politik Hukum Pengelolaan Hutan Banjir besar yang kembali melanda wilayah Aceh dan Sumatra bagian tengah pada awal tahun 2025 tidak dapat dipandang semata-mata sebagai akibat cuaca ekstrem atau perubahan iklim global.

### Example 4

Before

Hingga akhir Desember 2025, tercatat sebanyak 47.149 unit rumah mengalami rusak berat akibat banjir dan tanah longsor di Aceh, dan Sumatra #Ekonomi #AdadiKompas app.komp.as Kompas. Kompas - Amanat Hati Nurani Rakyat. Mengulas fenomena dari berbagai sudut, dengan metode jurnalistik dan penelitian yang profesional. Sejak 1965, Kompas dipercaya Indonesia mengabarkan berita seputar... 75

After

Hingga akhir Desember 2025, tercatat sebanyak 47.149 unit rumah mengalami rusak berat akibat banjir dan tanah longsor di Aceh, dan Sumatra #Ekonomi #AdadiKompas. Kompas - Amanat Hati Nurani Rakyat. Mengulas fenomena dari berbagai sudut, dengan metode jurnalistik dan penelitian yang profesional. Sejak 1965, Kompas dipercaya Indonesia mengabarkan berita seputar bencana dan kemanusiaan.

### Example 5

Before

@iPopBase Ah baru banjir biasa, Belum bandang ke Sumatra... 6

After

@iPopBase Ah baru banjir biasa, Belum bandang ke Sumatra.

---

## 4. Integrity Verification

* **Row count identical to input:** Yes (8,648 rows).
* **Labels and sentiments unchanged:** Yes.
* **Unchanged rows preserved:** Yes (8,246 rows).
* **No regex cleaning or slang normalization applied:** Yes (Reserved for downstream tasks).
