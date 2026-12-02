# Run the chatbot locally on Windows.
#   .\run_local.ps1                 # web UI at http://127.0.0.1:7860
#   .\run_local.ps1 cli ingest      # any rag_chatbot.cli command
#
# Downloaded models are cached in .cache\ next to this script (git-ignored) instead of
# C:\Users\<you>\.cache, so they don't fill up the system drive. Set HF_HOME to override.

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
if (-not $env:HF_HOME) { $env:HF_HOME = Join-Path $root ".cache\huggingface" }
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "No .venv found. See 'Run locally on an NVIDIA GPU' in README.md." }

Set-Location $root
if ($args.Count -gt 0 -and $args[0] -eq "cli") {
    & $python -m rag_chatbot.cli @($args | Select-Object -Skip 1)
} else {
    & $python app.py
}
