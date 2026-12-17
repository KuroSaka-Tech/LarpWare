param(
    [ValidateSet("setup", "download", "train", "upload")]
    [string]$Mode = "setup",
    [string]$PeilwangReal = "",
    [string]$PeilwangFake = "",
    [string]$FacesReal = "",
    [string]$FacesFake = "",
    [string]$CifakeReal = "",
    [string]$CifakeFake = "",
    [int]$PeilwangTrain = 4500,
    [int]$PeilwangVal = 900,
    [int]$FacesTrain = 3500,
    [int]$FacesVal = 700,
    [int]$CifakeTrain = 1500,
    [int]$CifakeVal = 400,
    [int]$Epochs = 6,
    [int]$BatchSize = 32,
    [int]$NumWorkers = 2,
    [switch]$SkipCifake,
    [switch]$ForceDownload,
    [switch]$UploadHF,
    [string]$HfRepo = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Push-Location $RepoRoot

function Invoke-Checked {
    param([scriptblock]$Command, [string]$ErrorMessage)
    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "$ErrorMessage (exit code $LASTEXITCODE)"
    }
}

try {
    $VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"

    if ($Mode -eq "setup") {
        if (-not (Test-Path $VenvPy)) {
            Write-Host "[SETUP] Creating .venv ..."
            if (Get-Command py -ErrorAction SilentlyContinue) {
                Invoke-Checked { py -3 -m venv .venv } "Failed to create venv with py -3"
            } else {
                Invoke-Checked { python -m venv .venv } "Failed to create venv with python"
            }
        }

        Invoke-Checked { & $VenvPy -m pip install --upgrade pip } "pip upgrade failed"
        Invoke-Checked {
            & $VenvPy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
        } "PyTorch CUDA install failed"
        Invoke-Checked { & $VenvPy -m pip install -r requirements.txt } "requirements.txt install failed"
        Invoke-Checked { & $VenvPy -m pip install --upgrade kaggle huggingface_hub } "kaggle/huggingface_hub install failed"

        if (-not (Test-Path ".env") -and (Test-Path ".env.example")) {
            Copy-Item ".env.example" ".env"
            Write-Host "[SETUP] Created .env from .env.example — fill in HF_REPO_ID and HF_TOKEN before uploading."
        }

        Invoke-Checked {
            & $VenvPy -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
        } "CUDA check failed"
        return
    }

    if (-not (Test-Path $VenvPy)) {
        throw ".venv not found. Run with -Mode setup first."
    }

    if ($Mode -eq "download") {
        $dlArgs = @("training/download_vision.py")
        if ($SkipCifake) { $dlArgs += "--skip-cifake" }
        if ($ForceDownload) { $dlArgs += "--force" }
        Invoke-Checked { & $VenvPy @dlArgs } "Dataset download/inspect failed"
        return
    }

    if ($Mode -eq "train") {
        $required = @{
            PeilwangReal = $PeilwangReal
            PeilwangFake = $PeilwangFake
            FacesReal    = $FacesReal
            FacesFake    = $FacesFake
        }
        if (-not $SkipCifake) {
            $required["CifakeReal"] = $CifakeReal
            $required["CifakeFake"] = $CifakeFake
        }

        foreach ($item in $required.GetEnumerator()) {
            if ([string]::IsNullOrWhiteSpace($item.Value)) {
                throw "Missing -$($item.Key). Check raw_data\inspect_report.txt first."
            }
            if (-not (Test-Path $item.Value)) {
                throw "Path not found for -$($item.Key): $($item.Value)"
            }
        }

        $prepArgs = @(
            "training/prepare_vision.py", "--clean",
            "--source", "peilwang,$PeilwangReal,$PeilwangFake,$PeilwangTrain,$PeilwangVal",
            "--source", "faces140k,$FacesReal,$FacesFake,$FacesTrain,$FacesVal"
        )
        if (-not $SkipCifake) {
            $prepArgs += @("--source", "cifake,$CifakeReal,$CifakeFake,$CifakeTrain,$CifakeVal")
        }

        Invoke-Checked { & $VenvPy @prepArgs } "prepare_vision.py failed"
        Invoke-Checked {
            & $VenvPy training/train_vision.py --epochs $Epochs --batch-size $BatchSize --num-workers $NumWorkers
        } "train_vision.py failed"

        if ($UploadHF) {
            $upArgs = @("training/sync_hf.py", "upload-vision")
            if (-not [string]::IsNullOrWhiteSpace($HfRepo)) { $upArgs += @("--repo-id", $HfRepo) }
            Invoke-Checked { & $VenvPy @upArgs } "Hugging Face upload failed"
        }
        return
    }

    if ($Mode -eq "upload") {
        $upArgs = @("training/sync_hf.py", "upload-vision")
        if (-not [string]::IsNullOrWhiteSpace($HfRepo)) { $upArgs += @("--repo-id", $HfRepo) }
        Invoke-Checked { & $VenvPy @upArgs } "Hugging Face upload failed"
        return
    }
}
finally {
    Pop-Location
}
