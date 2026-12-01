# Reference tables (small, committed)

`btk_province_2025.csv` – BTK, *Elektronik Haberleşme Sektörüne İlişkin İl Bazında Yıllık İstatistik
Bülteni (2020–2025)*, year 2025: fixed-broadband, fibre and mobile-broadband subscriptions for all
81 provinces. Province names are as printed by BTK (Mersin appears as İÇEL).
The 81 rows sum exactly to BTK's national fibre and mobile totals; fixed broadband sums to
20,976,324 (0.11% below the national 20,999,895 – a small number of subscriptions are not
assigned to a province).
Source: https://www.btk.gov.tr/s3/web-btk-site/7708c26c-5161-4919-8b3d-daa31d4ac8fb/2026/05/643ef9c5-2f45-413c-8f32-234877fa38d3.pdf

`tuik_province_2025.csv` – TÜİK *Adrese Dayalı Nüfus Kayıt Sistemi (ADNKS) Sonuçları, 2025*:
registered population of all 81 provinces. The 81 rows sum exactly to the official national total
86,092,168. Used only by `scripts/validate_provinces.py` (WorldPop vs register check).
**Secondary source:** the official TÜİK portal (veriportali.tuik.gov.tr) renders its tables with
JavaScript and could not be downloaded (Dec 2026), so the numbers were copied from
https://www.nufusu.com/ (unofficial site, states it uses TÜİK ADNKS). Checks: sum = official
total; Bursa 3,263,011, Bayburt 82,836, Tunceli 85,083, Ardahan 90,392 agree with news reports
of the TÜİK release. Replace with the TÜİK table when it can be downloaded.
