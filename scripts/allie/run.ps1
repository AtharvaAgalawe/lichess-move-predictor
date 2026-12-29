param(
  [string]$Model = "yimingzhang/allie-2.3",
  [int]$Threads = 8,
  [int]$Limit = 0,
  [string]$EngineTag = "sf19_mpv8_n60k",
  [switch]$Force
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$cacheDir = Join-Path $projectRoot "tools\hf-cache"
New-Item -ItemType Directory -Force -Path $cacheDir | Out-Null

$dockerArgs = @(
  "run", "--rm",
  "-v", "${projectRoot}:/work",
  "-v", "${cacheDir}:/cache",
  "-e", "HF_HOME=/cache/huggingface",
  "-e", "HF_HUB_DISABLE_TELEMETRY=1",
  "-e", "PYTHONPATH=/work/src",
  "allie-eval:latest",
  "python", "-m", "move_predictor.allie_eval",
  "--model", $Model,
  "--threads", "$Threads",
  "--engine-tag", $EngineTag
)
if ($Force) { $dockerArgs += "--force" }
if ($Limit -gt 0) { $dockerArgs += @("--limit", "$Limit") }

& docker @dockerArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
