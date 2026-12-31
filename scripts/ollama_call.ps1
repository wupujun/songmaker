# 从 WSL 调用 Windows 上的 llama-server（WSL 是 NAT 网络，连不到 Windows 的 127.0.0.1，所以经 PowerShell 转发）。
# 用法: ollama_call.ps1 -Path /v1/chat/completions -In req.json -Out resp.json   （-In 省略时用 GET）
param([string]$Path = '/v1/models', [string]$In = '', [string]$Out, [int]$Timeout = 600, [int]$Port = 18085)
$ErrorActionPreference = 'Stop'
$uri = "http://127.0.0.1:$Port$Path"
if ($In) {
  $body = [System.IO.File]::ReadAllBytes($In)
  $r = Invoke-WebRequest -UseBasicParsing -Uri $uri -Method Post -Body $body -ContentType 'application/json; charset=utf-8' -TimeoutSec $Timeout
} else {
  $r = Invoke-WebRequest -UseBasicParsing -Uri $uri -TimeoutSec $Timeout
}
[System.IO.File]::WriteAllBytes($Out, $r.RawContentStream.ToArray())
