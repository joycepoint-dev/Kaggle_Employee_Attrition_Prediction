param(
    [ValidateSet('standard', 'full')][string]$Search = 'standard',
    [int]$FromStep = 1,
    [int]$ToStep = 13,
    [int]$Jobs = 4
)
$projectPython = Join-Path $PSScriptRoot '00_运行配置\.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
if (-not (Test-Path -LiteralPath $projectPython)) {
    throw '未找到项目环境，请按 README.md 安装依赖，或用已经安装依赖的 Python 运行 run_all.py。'
}
& $projectPython (Join-Path $PSScriptRoot 'run_all.py') --search $Search --from-step $FromStep --to-step $ToStep --jobs $Jobs
exit $LASTEXITCODE
