Write-Host '====================================================' -ForegroundColor Cyan
Write-Host 'PUSHING KAGGLE KERNELS - THESIS INDOBERTWEET-LORA' -ForegroundColor Cyan
Write-Host '====================================================' -ForegroundColor Cyan

Write-Host '[*] Pushing 07_indobert_baseline (emanuelembuaijdak/thesis-07-indobert-baseline)...' -ForegroundColor Yellow
kaggle kernels push -p kaggle_deploy/07_indobert_baseline

Write-Host '[*] Pushing 08_indobert_class_weight (emanuelembuaijdak/thesis-08-indobert-class-weight)...' -ForegroundColor Yellow
kaggle kernels push -p kaggle_deploy/08_indobert_class_weight

Write-Host '[*] Pushing 09_indobert_oversampling (emanuelembuaijdak/thesis-09-indobert-oversampling)...' -ForegroundColor Yellow
kaggle kernels push -p kaggle_deploy/09_indobert_oversampling

Write-Host '[*] Pushing 10_indobert_undersampling (emanuelembuaijdak/thesis-10-indobert-undersampling)...' -ForegroundColor Yellow
kaggle kernels push -p kaggle_deploy/10_indobert_undersampling

Write-Host '[*] Pushing 11_indobert_smote (emanuelembuaijdak/thesis-11-indobert-smote)...' -ForegroundColor Yellow
kaggle kernels push -p kaggle_deploy/11_indobert_smote

Write-Host '[*] Pushing 12_indobert_tapt (emanuelembuaijdak/thesis-12-indobert-tapt)...' -ForegroundColor Yellow
kaggle kernels push -p kaggle_deploy/12_indobert_tapt

Write-Host '[*] Pushing simulasi_indobert_v2_suite (emanuelembuaijdak/thesis-indobert-v2)...' -ForegroundColor Yellow
kaggle kernels push -p kaggle_deploy/simulasi_indobert_v2_suite
