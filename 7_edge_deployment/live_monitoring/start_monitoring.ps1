# Starts Prometheus, Grafana and the live detector. Run from the repository root:
#   powershell -ExecutionPolicy Bypass -File 7_edge_deployment/live_monitoring/start_monitoring.ps1 [-Dataset ton|bot] [-Interval 2]
# Then open http://localhost:3000/d/gnn-ids   (no login needed). Ctrl+C stops everything.
#
# Prometheus and Grafana are portable zips in tools/ (not in Git). If they are missing, this script
# downloads them: Prometheus 3.17.0 and Grafana OSS 13.4.0 for Windows.
param(
    [ValidateSet("ton", "bot")] [string]$Dataset = "ton",
    [double]$Interval = 2,
    [string]$Python = "python"
)
$ErrorActionPreference = "Stop"
$root = (Get-Location).Path
$tools = Join-Path $root "tools"
$here = Join-Path $root "7_edge_deployment\live_monitoring"
New-Item -ItemType Directory -Force $tools, (Join-Path $tools "logs"), (Join-Path $tools "grafana-data"), (Join-Path $tools "prometheus-data") | Out-Null

$prom = Join-Path $tools "prometheus-3.17.0.windows-amd64"
$graf = Join-Path $tools "grafana-13.4.0"
if (-not (Test-Path $prom)) {
    Write-Host "Downloading Prometheus..."
    curl.exe -sL -o (Join-Path $tools "prometheus.zip") "https://github.com/prometheus/prometheus/releases/download/v3.17.0/prometheus-3.17.0.windows-amd64.zip"
    Expand-Archive -Force (Join-Path $tools "prometheus.zip") $tools
}
if (-not (Test-Path $graf)) {
    Write-Host "Downloading Grafana..."
    curl.exe -sL -o (Join-Path $tools "grafana.zip") "https://dl.grafana.com/oss/release/grafana-13.4.0.windows-amd64.zip"
    Expand-Archive -Force (Join-Path $tools "grafana.zip") $tools
}

# Grafana settings through environment variables: no login, our provisioning, our dashboard as home page
$env:GF_PATHS_PROVISIONING = Join-Path $here "grafana\provisioning"
$env:GF_PATHS_DATA = Join-Path $tools "grafana-data"
$env:GF_PATHS_LOGS = Join-Path $tools "logs"
$env:GNN_DASHBOARDS = Join-Path $here "grafana\dashboards"
$env:GF_AUTH_ANONYMOUS_ENABLED = "true"
$env:GF_AUTH_ANONYMOUS_ORG_ROLE = "Admin"
$env:GF_AUTH_DISABLE_LOGIN_FORM = "true"
$env:GF_SERVER_HTTP_PORT = "3000"
$env:GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH = Join-Path $here "grafana\dashboards\gnn_ids.json"
$env:GF_ANALYTICS_REPORTING_ENABLED = "false"
$env:GF_ANALYTICS_CHECK_FOR_UPDATES = "false"

$p = Start-Process -PassThru -WindowStyle Hidden -FilePath (Join-Path $prom "prometheus.exe") `
    -ArgumentList "--config.file=`"$(Join-Path $here 'prometheus.yml')`"", "--storage.tsdb.path=`"$(Join-Path $tools 'prometheus-data')`"", "--web.listen-address=:9090" `
    -RedirectStandardError (Join-Path $tools "logs\prometheus.log")
$g = Start-Process -PassThru -WindowStyle Hidden -FilePath (Join-Path $graf "bin\grafana.exe") `
    -ArgumentList "server", "--homepath", "`"$graf`"" -WorkingDirectory $graf `
    -RedirectStandardOutput (Join-Path $tools "logs\grafana.out.log") -RedirectStandardError (Join-Path $tools "logs\grafana.err.log")
Write-Host "Prometheus: http://localhost:9090   Grafana: http://localhost:3000/d/gnn-ids"
try {
    & $Python (Join-Path $here "live_detector.py") --dataset $Dataset --interval $Interval --loop
} finally {
    Stop-Process -Id $p.Id, $g.Id -ErrorAction SilentlyContinue
    Write-Host "Stopped Prometheus and Grafana."
}
