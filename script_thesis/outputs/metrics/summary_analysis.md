# Ringkasan Eksekutif Hasil Komparasi Lengkap (Data V2)
- **Rekor Tertinggi Keseluruhan**: IndoBERTweet-LoRA + TAPT (Akurasi 80.06%, Macro F1 74.61%).
- **P1 Sweep Optimal**: IndoBERTweet-LoRA Sweep t10 (Akurasi 77.98%, Macro F1 73.9%).
- **Ketahanan pada 8:1:1**: IndoBERTweet-LoRA mempertahankan Macro F1 di atas 70% (Bebas Collapse).
- **Penyelamat LSTM pada 8:1:1**: Random Oversampling (ROS) mempertahankan F1 59.31% dan Recall Netral 36.42%.
- **Signifikansi Statistik**: Uji McNemar lengkap $\binom{11}{2} = 55$ pasangan ($n = 1.730$, 47/55 signifikan pada $\alpha = 0,05$); TAPT vs LSTM Baseline $\chi^2 = 51{,}3856$ ($p = 7{,}59 \times 10^{-13}$), TAPT vs IndoBERT Vanilla $\chi^2 = 8{,}1667$ ($p = 0{,}0043$).
