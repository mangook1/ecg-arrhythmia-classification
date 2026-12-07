# 一键推送本地仓库到 GitHub / Gitee
# 用法：.\push.ps1 https://github.com/你的用户名/ecg-arrhythmia-classification.git
param(
    [Parameter(Mandatory = $true)][string]$RepoUrl
)

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

Write-Host "==> 目标仓库: $RepoUrl" -ForegroundColor Cyan

# 清理旧的 origin（如果存在）
$existing = git remote 2>$null
if ($existing -contains 'origin') {
    git remote remove origin 2>$null | Out-Null
    Write-Host "    已移除旧的 origin"
}

git remote add origin $RepoUrl
git branch -M main

Write-Host "==> 开始推送（首次会弹出 GitHub / Gitee 登录窗口，请点授权）..." -ForegroundColor Yellow
git push -u origin main

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "==> 推送成功。源码地址：" -ForegroundColor Green
    Write-Host ("    " + ($RepoUrl -replace '\.git$', '')) -ForegroundColor Green
} else {
    Write-Host "==> 推送失败，请检查网络或仓库地址/权限" -ForegroundColor Red
}
