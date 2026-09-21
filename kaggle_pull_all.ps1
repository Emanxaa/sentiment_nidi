Write-Host '====================================================' -ForegroundColor Cyan
Write-Host 'PULLING KAGGLE OUTPUTS - THESIS INDOBERTWEET-LORA' -ForegroundColor Cyan
Write-Host '====================================================' -ForegroundColor Cyan

Write-Host '[*] Pulling output emanuelembuaijdak/thesis-07-indobert-baseline -> kaggle_outputs/07_indobert_baseline...' -ForegroundColor Green
New-Item -ItemType Directory -Force -Path 'kaggle_outputs/07_indobert_baseline' | Out-Null
kaggle kernels output emanuelembuaijdak/thesis-07-indobert-baseline -p 'kaggle_outputs/07_indobert_baseline'

Write-Host '[*] Pulling output emanuelembuaijdak/thesis-08-indobert-class-weight -> kaggle_outputs/08_indobert_class_weight...' -ForegroundColor Green
New-Item -ItemType Directory -Force -Path 'kaggle_outputs/08_indobert_class_weight' | Out-Null
kaggle kernels output emanuelembuaijdak/thesis-08-indobert-class-weight -p 'kaggle_outputs/08_indobert_class_weight'

Write-Host '[*] Pulling output emanuelembuaijdak/thesis-09-indobert-oversampling -> kaggle_outputs/09_indobert_oversampling...' -ForegroundColor Green
New-Item -ItemType Directory -Force -Path 'kaggle_outputs/09_indobert_oversampling' | Out-Null
kaggle kernels output emanuelembuaijdak/thesis-09-indobert-oversampling -p 'kaggle_outputs/09_indobert_oversampling'

Write-Host '[*] Pulling output emanuelembuaijdak/thesis-10-indobert-undersampling -> kaggle_outputs/10_indobert_undersampling...' -ForegroundColor Green
New-Item -ItemType Directory -Force -Path 'kaggle_outputs/10_indobert_undersampling' | Out-Null
kaggle kernels output emanuelembuaijdak/thesis-10-indobert-undersampling -p 'kaggle_outputs/10_indobert_undersampling'

Write-Host '[*] Pulling output emanuelembuaijdak/thesis-11-indobert-smote -> kaggle_outputs/11_indobert_smote...' -ForegroundColor Green
New-Item -ItemType Directory -Force -Path 'kaggle_outputs/11_indobert_smote' | Out-Null
kaggle kernels output emanuelembuaijdak/thesis-11-indobert-smote -p 'kaggle_outputs/11_indobert_smote'

Write-Host '[*] Pulling output emanuelembuaijdak/thesis-12-indobert-tapt -> kaggle_outputs/12_indobert_tapt...' -ForegroundColor Green
New-Item -ItemType Directory -Force -Path 'kaggle_outputs/12_indobert_tapt' | Out-Null
kaggle kernels output emanuelembuaijdak/thesis-12-indobert-tapt -p 'kaggle_outputs/12_indobert_tapt'

Write-Host '[*] Pulling output emanuelembuaijdak/thesis-indobert-v2 -> kaggle_outputs/simulasi_indobert_v2_suite...' -ForegroundColor Green
New-Item -ItemType Directory -Force -Path 'kaggle_outputs/simulasi_indobert_v2_suite' | Out-Null
kaggle kernels output emanuelembuaijdak/thesis-indobert-v2 -p 'kaggle_outputs/simulasi_indobert_v2_suite'
