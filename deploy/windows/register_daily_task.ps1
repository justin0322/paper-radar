<#
.SYNOPSIS
  在 Windows 工作排程器註冊（或移除）paper-radar 每日排程（抓取、索引、新論文摘要）。

.DESCRIPTION
  WSL 閒置時會自動關機，Linux 端 cron 不可靠，所以由 Windows 排程每天叫醒 WSL 執行
  scripts/daily.sh。只在使用者登入時執行（不需要儲存密碼、不需要系統管理員權限）；
  錯過時間（例如關機）會在下次開機登入後補跑。

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File register_daily_task.ps1
  powershell -ExecutionPolicy Bypass -File register_daily_task.ps1 -Time 10:30
  powershell -ExecutionPolicy Bypass -File register_daily_task.ps1 -Unregister
#>
param(
    [string]$Time = "09:00",
    [string]$Distro = "Ubuntu-24.04",
    [string]$RepoPath = "~/projects/paper-radar",
    [string]$TaskName = "paper-radar fetch-daily",
    [switch]$Unregister
)

$ErrorActionPreference = "Stop"

if ($Unregister) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Output "已移除排程：$TaskName"
    return
}

$wslArgs = "-d $Distro -- bash -lc `"$RepoPath/scripts/daily.sh`""
$action = New-ScheduledTaskAction -Execute "wsl.exe" -Argument $wslArgs
$trigger = New-ScheduledTaskTrigger -Daily -At $Time
$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 1) `
    -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal `
    -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger `
    -Settings $settings -Principal $principal `
    -Description "paper-radar：每天抓 arXiv 增量、更新索引、產生新論文摘要，log 在 $RepoPath/data/logs/" `
    -Force | Out-Null

$task = Get-ScheduledTask -TaskName $TaskName
$info = Get-ScheduledTaskInfo -TaskName $TaskName
Write-Output "已註冊排程：$TaskName"
Write-Output "  動作：wsl.exe $wslArgs"
Write-Output "  狀態：$($task.State)，下次執行：$($info.NextRunTime)"
