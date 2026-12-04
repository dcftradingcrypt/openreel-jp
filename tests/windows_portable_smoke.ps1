param([string]$Bundle = 'dist\OpenReelJP')

$ErrorActionPreference = 'Stop'
$Repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$LogRoot = Join-Path $Repo 'ci-logs\portable'
New-Item -ItemType Directory -Force $LogRoot | Out-Null
$DataRoot = Join-Path $LogRoot '日本語の保存先 (data)'
$RunRoot = Join-Path $LogRoot '日本語のアプリ (portable)'
Copy-Item (Join-Path $Repo $Bundle) $RunRoot -Recurse -Force
$Exe = Join-Path $RunRoot 'OpenReelJP.exe'
$env:OPENREEL_JP_STARTUP_LOG = Join-Path $LogRoot 'startup-error.log'
if (!(Test-Path $Exe)) { throw 'Portable executable is missing' }
$Deno = Join-Path $RunRoot '_internal\tools\deno\deno.exe'
if (!(Test-Path $Deno)) { throw 'Bundled YouTube JavaScript runtime is missing' }
$DenoVersion = & $Deno --version
if ($LASTEXITCODE -ne 0 -or ($DenoVersion -join "`n") -notmatch '^deno 2\.9\.8') {
    throw 'Bundled Deno runtime failed its version check'
}
foreach ($notice in @('LICENSE.md', 'V8-LICENSE.txt', 'RUSTY-V8-LICENSE.txt', 'MANIFEST.json')) {
    if (!(Test-Path (Join-Path (Split-Path $Deno) $notice))) { throw "Deno $notice is missing" }
}

function Start-App {
    $info = [System.Diagnostics.ProcessStartInfo]::new()
    $info.FileName = $Exe
    $info.WorkingDirectory = $RunRoot
    $info.UseShellExecute = $false
    # No Python or external FFmpeg is available to the application process.
    $info.Environment['PATH'] = "$env:SystemRoot\System32;$env:SystemRoot"
    $info.Environment.Remove('GEMINI_API_KEY') | Out-Null
    $info.Environment.Remove('GOOGLE_API_KEY') | Out-Null
    foreach ($item in @('--no-browser', '--data-dir', $DataRoot)) { $info.ArgumentList.Add($item) }
    return [System.Diagnostics.Process]::Start($info)
}

function Wait-App {
    param($Process)
    $deadline = (Get-Date).AddSeconds(60)
    do {
        if ($Process.HasExited) { throw "App exited during startup: $($Process.ExitCode)" }
        $instance = Join-Path $DataRoot 'instance.json'
        if (Test-Path $instance) {
            try {
                $port = (Get-Content $instance -Raw -Encoding utf8 | ConvertFrom-Json).port
                $url = "http://127.0.0.1:$port"
                $state = Invoke-RestMethod "$url/api/system" -TimeoutSec 3
                if ($state.name -eq 'OpenReel JP') { return $url }
            } catch { }
        }
        Start-Sleep -Milliseconds 250
    } while ((Get-Date) -lt $deadline)
    throw 'App did not become ready'
}

function Wait-Job {
    param([string]$Url, [string]$Id)
    $deadline = (Get-Date).AddMinutes(3)
    do {
        $job = Invoke-RestMethod "$Url/api/jobs/$Id"
        if ($job.status -in @('ready', 'completed')) { return $job }
        if ($job.status -in @('failed', 'cancelled', 'interrupted')) { throw ($job | ConvertTo-Json -Depth 12) }
        Start-Sleep -Milliseconds 250
    } while ((Get-Date) -lt $deadline)
    throw 'Job timed out'
}

$Process = $null
try {
    $runtime = Start-Process -FilePath $Exe -ArgumentList '--runtime-check' -PassThru
    if (!$runtime.WaitForExit(60000)) { $runtime.Kill($true); throw 'Frozen runtime check timed out' }
    if ($runtime.ExitCode -ne 0) { throw 'Frozen cryptography or YouTube challenge resources are unavailable' }
    $worker = Start-Process -FilePath $Exe -ArgumentList '--download-worker','--version' -PassThru
    if (!$worker.WaitForExit(60000)) { $worker.Kill($true); throw 'Frozen yt-dlp worker check timed out' }
    if ($worker.ExitCode -ne 0) { throw 'Frozen yt-dlp worker did not start' }
    $Process = Start-App
    $Url = Wait-App $Process
    $state = Invoke-RestMethod "$Url/api/system"
    if ($state.ffmpeg -or $state.ffprobe) { throw 'Fresh portable test unexpectedly found external FFmpeg' }
    if (!$state.can_shutdown -or !$state.providers.manual.available) { throw 'Portable setup metadata is incomplete' }
    if ($state.providers.chatgpt.configured -or $state.providers.gemini.configured) { throw 'No AI account should be needed' }
    $page = Invoke-WebRequest $Url
    if ($page.StatusCode -ne 200 -or !$page.Content.Contains('OpenReel JP')) { throw 'Bundled frontend was not served' }

    # Exercise preparation through the real packaged application, not a test double.
    Invoke-RestMethod "$Url/api/setup/media" -Method Post | Out-Null
    $deadline = (Get-Date).AddMinutes(8)
    do {
        $state = Invoke-RestMethod "$Url/api/system"
        if ($state.media_setup.status -eq 'failed') { throw $state.media_setup.error }
        if ($state.media_setup.status -eq 'ready') { break }
        Start-Sleep -Seconds 1
    } while ((Get-Date) -lt $deadline)
    if (!$state.ffmpeg -or !$state.ffprobe) { throw 'FFmpeg preparation timed out' }
    $FFmpeg = Join-Path $DataRoot 'tools\ffmpeg\bin\ffmpeg.exe'
    if (!(Test-Path $FFmpeg)) { throw 'Prepared FFmpeg is not in the application data folder' }
    $Video = Join-Path $LogRoot '無音の動き.mp4'
    & $FFmpeg -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=160x90:rate=8:duration=3' -an -c:v libx264 -threads 1 -pix_fmt yuv420p $Video
    if ($LASTEXITCODE -ne 0) { throw 'Fixture video generation failed' }
    $uploaded = Invoke-RestMethod "$Url/api/uploads" -Method Post -Form @{file = Get-Item $Video}
    $body = @{
        source_id = $uploaded.source_id
        settings = @{provider='manual'; review_export=$false; min_seconds=0.5; max_seconds=3}
        manual_segments = @(@{start=0.25; end=2.5})
    } | ConvertTo-Json -Depth 6
    $created = Invoke-RestMethod "$Url/api/jobs" -Method Post -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($body))
    $job = Wait-Job $Url $created.id
    if ($job.report.model_calls -ne 0) { throw 'Manual editing must not use AI' }
    $render = @{candidate_ids=@('manual-1')} | ConvertTo-Json
    Invoke-RestMethod "$Url/api/jobs/$($job.id)/render" -Method Post -ContentType 'application/json' -Body $render | Out-Null
    $job = Wait-Job $Url $job.id
    if ($job.status -ne 'completed') { throw 'Manual export did not complete' }
    $output = Join-Path $LogRoot 'completed.mp4'
    Invoke-WebRequest "$Url/api/jobs/$($job.id)/clips/manual-1?download=true" -OutFile $output
    if ((Get-Item $output).Length -lt 1000) { throw 'Export is empty' }
    if ($job.exports.'manual-1'.review.status -ne 'not_run') { throw 'Manual export must not claim AI review' }
    Invoke-RestMethod "$Url/api/shutdown" -Method Post | Out-Null
    if (!$Process.WaitForExit(30000) -or $Process.ExitCode -ne 0) { throw 'Graceful shutdown failed' }

    $Process = Start-App
    $Url = Wait-App $Process
    $state = Invoke-RestMethod "$Url/api/system"
    if (!$state.ffmpeg -or !$state.ffprobe) { throw 'Local tools were not restored on restart' }
    $restored = Invoke-RestMethod "$Url/api/jobs/$($job.id)"
    if ($restored.status -ne 'completed') { throw 'Saved work was not restored' }
    $second = Start-App
    if (!$second.WaitForExit(15000) -or $second.ExitCode -ne 0) { throw 'Second launch did not reuse the existing app' }
    if ($Process.HasExited) { throw 'Second launch stopped the original app' }
    Invoke-RestMethod "$Url/api/shutdown" -Method Post | Out-Null
    if (!$Process.WaitForExit(30000) -or $Process.ExitCode -ne 0) { throw 'Second graceful shutdown failed' }
    @{
        platform = [System.Environment]::OSVersion.VersionString
        version = $state.version
        python_available_to_app = $false
        bundled_frontend = 'passed'
        bundled_youtube_runtime = 'Deno 2.9.8 / SHA256 verified / frozen yt-dlp worker started'
        ffmpeg_preparation = 'passed (real download, SHA256, executable check)'
        no_ai_manual_upload_export = 'passed'
        restart_and_existing_instance = 'passed'
        live_ai_login_and_inference = 'not tested'
    } | ConvertTo-Json | Set-Content (Join-Path $LogRoot 'result.json') -Encoding utf8
    # Subsequent Python tests use the same verified FFmpeg installation.
    (Split-Path $FFmpeg) | Out-File -FilePath $env:GITHUB_PATH -Encoding utf8 -Append
} finally {
    if ($null -ne $Process -and !$Process.HasExited) { $Process.Kill($true) }
}
