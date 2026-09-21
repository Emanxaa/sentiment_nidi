@echo off
echo ====================================================
echo PULLING KAGGLE OUTPUTS - THESIS INDOBERTWEET-LORA
echo ====================================================

echo [*] Pulling output emanuelembuaijdak/thesis-07-indobert-baseline -> kaggle_outputs/07_indobert_baseline...
mkdir kaggle_outputs/07_indobert_baseline 2>nul
kaggle kernels output emanuelembuaijdak/thesis-07-indobert-baseline -p kaggle_outputs/07_indobert_baseline

echo [*] Pulling output emanuelembuaijdak/thesis-08-indobert-class-weight -> kaggle_outputs/08_indobert_class_weight...
mkdir kaggle_outputs/08_indobert_class_weight 2>nul
kaggle kernels output emanuelembuaijdak/thesis-08-indobert-class-weight -p kaggle_outputs/08_indobert_class_weight

echo [*] Pulling output emanuelembuaijdak/thesis-09-indobert-oversampling -> kaggle_outputs/09_indobert_oversampling...
mkdir kaggle_outputs/09_indobert_oversampling 2>nul
kaggle kernels output emanuelembuaijdak/thesis-09-indobert-oversampling -p kaggle_outputs/09_indobert_oversampling

echo [*] Pulling output emanuelembuaijdak/thesis-10-indobert-undersampling -> kaggle_outputs/10_indobert_undersampling...
mkdir kaggle_outputs/10_indobert_undersampling 2>nul
kaggle kernels output emanuelembuaijdak/thesis-10-indobert-undersampling -p kaggle_outputs/10_indobert_undersampling

echo [*] Pulling output emanuelembuaijdak/thesis-11-indobert-smote -> kaggle_outputs/11_indobert_smote...
mkdir kaggle_outputs/11_indobert_smote 2>nul
kaggle kernels output emanuelembuaijdak/thesis-11-indobert-smote -p kaggle_outputs/11_indobert_smote

echo [*] Pulling output emanuelembuaijdak/thesis-12-indobert-tapt -> kaggle_outputs/12_indobert_tapt...
mkdir kaggle_outputs/12_indobert_tapt 2>nul
kaggle kernels output emanuelembuaijdak/thesis-12-indobert-tapt -p kaggle_outputs/12_indobert_tapt

echo [*] Pulling output emanuelembuaijdak/thesis-indobert-v2 -> kaggle_outputs/simulasi_indobert_v2_suite...
mkdir kaggle_outputs/simulasi_indobert_v2_suite 2>nul
kaggle kernels output emanuelembuaijdak/thesis-indobert-v2 -p kaggle_outputs/simulasi_indobert_v2_suite
