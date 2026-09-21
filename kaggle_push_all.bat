@echo off
echo ====================================================
echo PUSHING KAGGLE KERNELS - THESIS INDOBERTWEET-LORA
echo ====================================================

echo [*] Pushing 07_indobert_baseline (emanuelembuaijdak/thesis-07-indobert-baseline)...
kaggle kernels push -p kaggle_deploy/07_indobert_baseline
if %errorlevel% neq 0 (echo [ERROR] Gagal push {item['folder']}! & pause)

echo [*] Pushing 08_indobert_class_weight (emanuelembuaijdak/thesis-08-indobert-class-weight)...
kaggle kernels push -p kaggle_deploy/08_indobert_class_weight
if %errorlevel% neq 0 (echo [ERROR] Gagal push {item['folder']}! & pause)

echo [*] Pushing 09_indobert_oversampling (emanuelembuaijdak/thesis-09-indobert-oversampling)...
kaggle kernels push -p kaggle_deploy/09_indobert_oversampling
if %errorlevel% neq 0 (echo [ERROR] Gagal push {item['folder']}! & pause)

echo [*] Pushing 10_indobert_undersampling (emanuelembuaijdak/thesis-10-indobert-undersampling)...
kaggle kernels push -p kaggle_deploy/10_indobert_undersampling
if %errorlevel% neq 0 (echo [ERROR] Gagal push {item['folder']}! & pause)

echo [*] Pushing 11_indobert_smote (emanuelembuaijdak/thesis-11-indobert-smote)...
kaggle kernels push -p kaggle_deploy/11_indobert_smote
if %errorlevel% neq 0 (echo [ERROR] Gagal push {item['folder']}! & pause)

echo [*] Pushing 12_indobert_tapt (emanuelembuaijdak/thesis-12-indobert-tapt)...
kaggle kernels push -p kaggle_deploy/12_indobert_tapt
if %errorlevel% neq 0 (echo [ERROR] Gagal push {item['folder']}! & pause)

echo [*] Pushing simulasi_indobert_v2_suite (emanuelembuaijdak/thesis-indobert-v2)...
kaggle kernels push -p kaggle_deploy/simulasi_indobert_v2_suite
if %errorlevel% neq 0 (echo [ERROR] Gagal push {item['folder']}! & pause)
