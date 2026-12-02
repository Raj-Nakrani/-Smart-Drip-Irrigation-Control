<#
.SYNOPSIS
    Displays complete evaluation metrics (Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix)
    for all evaluated Jamun Disease Detection models and the Smart Irrigation simulation.
#>

$metricsDir = "D:\DAU\Minor_Project\Project\results\metrics"
$irrigDir   = "D:\DAU\Minor_Project\Project\results\irrigation\metrics"

Write-Host "`n======================================================================" -ForegroundColor Cyan
Write-Host " 1. IMAGE MODEL EVALUATION MATRIX (HF MobileNetV2 - 3 Jamun Classes)" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

$hfPath = Join-Path $metricsDir "hf_mobilenetv2_metrics.json"
if (Test-Path $hfPath) {
    $hf = Get-Content $hfPath -Raw | ConvertFrom-Json
    [PSCustomObject]@{
        Model             = "HF_MobileNetV2 (Jamun)"
        Accuracy          = "{0:P2}" -f $hf.accuracy
        Precision_Macro   = [math]::Round($hf.precision_macro, 4)
        Recall_Macro      = [math]::Round($hf.recall_macro, 4)
        F1_Macro          = [math]::Round($hf.f1_macro, 4)
        F1_Weighted       = [math]::Round($hf.f1_weighted, 4)
        ROC_AUC_Macro_OvR = [math]::Round($hf.roc_auc_macro_ovr, 4)
    } | Format-Table -AutoSize

    Write-Host "--- Per-Class Classification Report (Test Support = 839) ---" -ForegroundColor Yellow
    $classes = @("leaf_spot", "anthracnose", "healthy")
    $perClass = foreach ($c in $classes) {
        $row = $hf.classification_report.$c
        [PSCustomObject]@{
            Class     = $c
            Precision = [math]::Round($row.precision, 4)
            Recall    = [math]::Round($row.recall, 4)
            F1_Score  = [math]::Round($row."f1-score", 4)
            ROC_AUC   = [math]::Round($hf.roc_auc_per_class.$c, 4)
            Support   = [int]$row.support
        }
    }
    $perClass | Format-Table -AutoSize

    Write-Host "--- Confusion Matrix (Rows = Actual, Cols = Predicted: leaf_spot | anthracnose | healthy) ---" -ForegroundColor Yellow
    $cm = $hf.confusion_matrix
    $cmRows = for ($i = 0; $i -lt $classes.Count; $i++) {
        [PSCustomObject]@{
            Actual_Class = $classes[$i]
            leaf_spot    = $cm[$i][0]
            anthracnose  = $cm[$i][1]
            healthy      = $cm[$i][2]
        }
    }
    $cmRows | Format-Table -AutoSize
}

Write-Host "`n======================================================================" -ForegroundColor Cyan
Write-Host " 2. SENSOR BASELINES EVALUATION MATRIX (Test Support = 1,405)" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

$sensorPath = Join-Path $metricsDir "sensor_baselines_metrics.json"
if (Test-Path $sensorPath) {
    $sens = Get-Content $sensorPath -Raw | ConvertFrom-Json
    $sensorRows = foreach ($prop in $sens.PSObject.Properties) {
        $m = $prop.Value
        [PSCustomObject]@{
            Model           = $prop.Name
            Accuracy        = "{0:P2}" -f $m.accuracy
            Precision_Macro = [math]::Round($m.precision_macro, 4)
            Recall_Macro    = [math]::Round($m.recall_macro, 4)
            F1_Macro        = [math]::Round($m.f1_macro, 4)
            F1_Weighted     = [math]::Round($m.f1_weighted, 4)
            ROC_AUC         = [math]::Round($m.roc_auc_macro_ovr, 4)
            Train_Sec       = $m.train_time_sec
        }
    }
    $sensorRows | Format-Table -AutoSize
}

Write-Host "`n======================================================================" -ForegroundColor Cyan
Write-Host " 3. MEAN-TO-MAX SMART IRRIGATION SIMULATION SUMMARY" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

$irrigPath = Join-Path $irrigDir "simulation_summary.json"
if (Test-Path $irrigPath) {
    $ir = Get-Content $irrigPath -Raw | ConvertFrom-Json
    $ir | Format-List
}
