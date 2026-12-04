# Run in a disposable Windows checkout with Python 3.12 available.
# This tests the public .cmd entry point, not a separate pip-install shortcut.
# It never supplies an API key, creates an analysis job, or sends a video.
[CmdletBinding()]
param(
    [switch] $PrepareFFmpeg,
    [ValidateRange(30, 600)]
    [int] $SetupTimeoutSeconds = 480
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

if (-not $IsWindows) {
    throw 'This smoke test must run on Windows with PowerShell 7.'
}

$projectRoot = Split-Path -Parent $PSScriptRoot
$setupPath = Join-Path $projectRoot 'setup-windows.cmd'
$venvPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
$logDirectory = Join-Path $projectRoot 'ci-logs'
$temporaryRoot = Join-Path ([IO.Path]::GetTempPath()) ('openreel-setup-ci-' + [Guid]::NewGuid().ToString('N'))
[void] (New-Item -ItemType Directory -Path $logDirectory -Force)
[void] (New-Item -ItemType Directory -Path $temporaryRoot)

function Invoke-CapturedProcess {
    param(
        [Parameter(Mandatory)] [string] $Executable,
        [string[]] $Arguments = @(),
        [string] $CommandLine,
        [Parameter(Mandatory)] [string] $LogName,
        [int] $TimeoutSeconds = 120
    )
    $start = [Diagnostics.ProcessStartInfo]::new()
    $start.FileName = $Executable
    $start.WorkingDirectory = $projectRoot
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardInput = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $start.StandardOutputEncoding = [Text.UTF8Encoding]::new($false)
    $start.StandardErrorEncoding = [Text.UTF8Encoding]::new($false)
    if ($CommandLine) {
        # cmd.exe /s /c has its own outer-quote rules. Keep the quoted .cmd
        # filename intact even when the checkout path includes parentheses.
        $start.Arguments = $CommandLine
    }
    else {
        foreach ($argument in $Arguments) {
            $start.ArgumentList.Add($argument)
        }
    }
    $process = [Diagnostics.Process]::new()
    $process.StartInfo = $start
    $stdoutTask = $null
    $stderrTask = $null
    $started = $false
    $timedOut = $false
    $exitCode = -1
    try {
        $started = $process.Start()
        $process.StandardInput.Close()
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        if (-not $process.WaitForExit($TimeoutSeconds * 1000)) {
            $timedOut = $true
            $process.Kill($true)
            $process.WaitForExit()
        }
        $exitCode = $process.ExitCode
    }
    finally {
        if ($started -and -not $process.HasExited) {
            $process.Kill($true)
            $process.WaitForExit()
        }
        $stdout = if ($null -ne $stdoutTask) { $stdoutTask.GetAwaiter().GetResult() } else { '' }
        $stderr = if ($null -ne $stderrTask) { $stderrTask.GetAwaiter().GetResult() } else { '' }
        $output = $stdout + [Environment]::NewLine + $stderr
        [IO.File]::WriteAllText((Join-Path $logDirectory $LogName), $output, [Text.UTF8Encoding]::new($false))
        if ($stdout) { Write-Host $stdout }
        if ($stderr) { Write-Host $stderr }
        $process.Dispose()
    }
    if ($timedOut) {
        throw "$LogName timed out after $TimeoutSeconds seconds; the process tree was stopped."
    }
    if ($exitCode -ne 0) {
        throw "$LogName failed with exit code $exitCode. See ci-logs and setup.log."
    }
}

function Invoke-Setup {
    param([Parameter(Mandatory)] [string] $Label)
    Write-Host "::group::Windows setup: $Label"
    try {
        Invoke-CapturedProcess -Executable $env:ComSpec `
            -CommandLine ('/d /s /c ""{0}" --non-interactive"' -f $setupPath) `
            -LogName "setup-$Label-console.log" -TimeoutSeconds $SetupTimeoutSeconds
        if (-not (Test-Path -LiteralPath (Join-Path $projectRoot 'setup.log') -PathType Leaf)) {
            throw 'setup-windows.cmd did not leave setup.log.'
        }
    }
    finally {
        $setupLog = Join-Path $projectRoot 'setup.log'
        if (Test-Path -LiteralPath $setupLog -PathType Leaf) {
            Copy-Item -LiteralPath $setupLog -Destination (Join-Path $logDirectory "setup-$Label.log") -Force
        }
        Write-Host '::endgroup::'
    }
}

function Ensure-FFmpeg {
    $ffmpeg = Get-Command ffmpeg -CommandType Application -ErrorAction SilentlyContinue
    $ffprobe = Get-Command ffprobe -CommandType Application -ErrorAction SilentlyContinue
    if (-not $ffmpeg -or -not $ffprobe) {
        if (-not $PrepareFFmpeg) {
            throw 'FFmpeg and ffprobe are required. In a disposable CI runner, use -PrepareFFmpeg.'
        }
        # ffmpeg.org/download.html links to Gyan's Windows builds. The ZIP and
        # provider SHA-256 come from the same documented release endpoint.
        # This extracts tools to the CI temp directory; no installer, machine
        # setting, or automatic license-acceptance flag is involved.
        $downloadUrl = 'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip'
        $archive = Join-Path $temporaryRoot 'ffmpeg-essentials.zip'
        $checksumPath = Join-Path $temporaryRoot 'ffmpeg-essentials.zip.sha256'
        $destination = Join-Path $temporaryRoot 'ffmpeg'
        Write-Host 'Preparing FFmpeg from the Windows builds linked by ffmpeg.org.'
        Invoke-WebRequest -Uri $downloadUrl -OutFile $archive -TimeoutSec 180
        Invoke-WebRequest -Uri ($downloadUrl + '.sha256') -OutFile $checksumPath -TimeoutSec 30
        $checksumText = [IO.File]::ReadAllText($checksumPath)
        $checksum = [regex]::Match($checksumText, '(?i)\b[0-9a-f]{64}\b').Value
        if (-not $checksum) { throw 'The FFmpeg provider did not return a SHA-256 checksum.' }
        $actual = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash
        if ($actual -ine $checksum) { throw 'The downloaded FFmpeg ZIP does not match its SHA-256 checksum.' }
        Expand-Archive -LiteralPath $archive -DestinationPath $destination
        $binary = Get-ChildItem -LiteralPath $destination -Filter 'ffmpeg.exe' -File -Recurse |
            Where-Object { Test-Path -LiteralPath (Join-Path $_.Directory.FullName 'ffprobe.exe') -PathType Leaf } |
            Select-Object -First 1
        if (-not $binary) { throw 'The FFmpeg archive did not contain both ffmpeg.exe and ffprobe.exe.' }
        $env:PATH = $binary.Directory.FullName + [IO.Path]::PathSeparator + $env:PATH
    }
    $ffmpeg = (Get-Command ffmpeg -CommandType Application -ErrorAction Stop).Source
    $ffprobe = (Get-Command ffprobe -CommandType Application -ErrorAction Stop).Source
    Invoke-CapturedProcess -Executable $ffmpeg -Arguments @('-hide_banner', '-version') -LogName 'ffmpeg.log' -TimeoutSeconds 30
    Invoke-CapturedProcess -Executable $ffprobe -Arguments @('-hide_banner', '-version') -LogName 'ffprobe.log' -TimeoutSeconds 30
}

function Assert-LocalStartup {
    # An ephemeral local port avoids colliding with an unrelated application.
    $listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0)
    $listener.Start()
    $port = $listener.LocalEndpoint.Port
    $listener.Stop()
    $origin = "http://127.0.0.1:$port"
    $start = [Diagnostics.ProcessStartInfo]::new()
    $start.FileName = $venvPython
    $start.WorkingDirectory = $projectRoot
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $start.StandardOutputEncoding = [Text.UTF8Encoding]::new($false)
    $start.StandardErrorEncoding = [Text.UTF8Encoding]::new($false)
    foreach ($argument in @('-u', '-m', 'openreel.studio.cli', 'serve', '--no-browser', '--port', [string] $port, '--data-dir', (Join-Path $temporaryRoot 'http-data'))) {
        $start.ArgumentList.Add($argument)
    }
    # These are deliberately empty, even if the script was invoked from a
    # developer's shell. No key is needed for local startup and HTTP checks.
    $start.Environment['GEMINI_API_KEY'] = ''
    $start.Environment['GOOGLE_API_KEY'] = ''
    $process = [Diagnostics.Process]::new()
    $process.StartInfo = $start
    $stdoutTask = $null
    $stderrTask = $null
    $started = $false
    try {
        $started = $process.Start()
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        $ready = $false
        $deadline = [DateTime]::UtcNow.AddSeconds(60)
        while ([DateTime]::UtcNow -lt $deadline) {
            if ($process.HasExited) { throw "The local server exited with code $($process.ExitCode)." }
            try {
                $response = Invoke-WebRequest -Uri $origin -NoProxy -TimeoutSec 2
                if ($response.StatusCode -eq 200) { $ready = $true; break }
            }
            catch { }
            Start-Sleep -Milliseconds 500
        }
        if (-not $ready) { throw 'The local app did not return HTTP 200 within 60 seconds.' }
        if ($response.Content -notmatch 'OpenReel') { throw 'HTTP 200 did not contain the OpenReel application.' }
        $system = Invoke-RestMethod -Uri "$origin/api/system" -NoProxy -TimeoutSec 5
        if (-not $system.ffmpeg -or -not $system.ffprobe) { throw 'The running app cannot find FFmpeg and ffprobe.' }
        if ($system.api_key_configured) { throw 'The no-key startup test unexpectedly has an API key configured.' }
        $jobs = Invoke-RestMethod -Uri "$origin/api/jobs" -NoProxy -TimeoutSec 5
        if (@($jobs.jobs).Count -ne 0) { throw 'The isolated startup directory should contain no jobs.' }
        Write-Host 'Local UI, /api/system and /api/jobs returned HTTP 200 without an API key.'
    }
    finally {
        if ($started -and -not $process.HasExited) {
            $process.Kill($true)
            $process.WaitForExit()
        }
        $stdout = if ($null -ne $stdoutTask) { $stdoutTask.GetAwaiter().GetResult() } else { '' }
        $stderr = if ($null -ne $stderrTask) { $stderrTask.GetAwaiter().GetResult() } else { '' }
        [IO.File]::WriteAllText((Join-Path $logDirectory 'startup.log'), ($stdout + [Environment]::NewLine + $stderr), [Text.UTF8Encoding]::new($false))
        if ($stdout) { Write-Host $stdout }
        if ($stderr) { Write-Host $stderr }
        $process.Dispose()
    }
}

$createdMarkers = [Collections.Generic.List[string]]::new()
$createdEnv = $false
$envPath = Join-Path $projectRoot '.env'
$envHash = $null
Start-Transcript -Path (Join-Path $logDirectory 'windows-smoke.log') -Force | Out-Null
try {
    if (-not (Test-Path -LiteralPath $setupPath -PathType Leaf)) { throw 'setup-windows.cmd is missing.' }
    if ([IO.File]::ReadAllBytes($setupPath) | Where-Object { $_ -gt 127 } | Select-Object -First 1) {
        throw 'The Windows bootstrap must be ASCII so cmd.exe does not depend on the system code page.'
    }
    Ensure-FFmpeg
    Invoke-Setup -Label 'first'
    if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) { throw 'Setup did not create .venv\Scripts\python.exe.' }
    $importCheck = @'
import struct, sys
import google.genai
import openreel.studio.app
import openreel.studio.analysis
import openreel.studio.media
assert sys.version_info[:2] == (3, 12), sys.version
assert struct.calcsize('P') == 8, 'Expected 64-bit Python'
print('Python 3.12 x64 and application imports: OK')
'@
    Invoke-CapturedProcess -Executable $venvPython -Arguments @('-c', $importCheck) -LogName 'imports.log'
    Invoke-CapturedProcess -Executable $venvPython -Arguments @('-m', 'pip', 'check') -LogName 'pip-check-first.log'
    Invoke-CapturedProcess -Executable $venvPython -Arguments @('-m', 'openreel.studio.cli', 'doctor') -LogName 'doctor-first.log'

    # Rerunning setup must preserve a valid venv, saved work and user settings.
    $markerName = 'ci-preserve-' + [Guid]::NewGuid().ToString('N') + '.txt'
    $preserved = @{}
    foreach ($directory in @((Join-Path $projectRoot '.venv'), (Join-Path $projectRoot 'openreel_jp_data'))) {
        [void] (New-Item -ItemType Directory -Path $directory -Force)
        $marker = Join-Path $directory $markerName
        [IO.File]::WriteAllText($marker, 'Keep this exact content across setup reruns.', [Text.UTF8Encoding]::new($false))
        $createdMarkers.Add($marker)
        $preserved[$marker] = (Get-FileHash -LiteralPath $marker -Algorithm SHA256).Hash
    }
    if (-not (Test-Path -LiteralPath $envPath)) {
        [IO.File]::WriteAllText($envPath, "OPENREEL_JP_CI_SENTINEL=keep-this-setting`n", [Text.UTF8Encoding]::new($false))
        $createdEnv = $true
    }
    $envHash = (Get-FileHash -LiteralPath $envPath -Algorithm SHA256).Hash
    $preserved[$envPath] = $envHash
    Invoke-Setup -Label 'rerun'
    foreach ($entry in $preserved.GetEnumerator()) {
        if (-not (Test-Path -LiteralPath $entry.Key -PathType Leaf)) { throw "Setup removed a preserved file: $($entry.Key)" }
        if ((Get-FileHash -LiteralPath $entry.Key -Algorithm SHA256).Hash -ne $entry.Value) {
            throw "Setup modified a preserved file: $($entry.Key)"
        }
    }
    Invoke-CapturedProcess -Executable $venvPython -Arguments @('-m', 'pip', 'check') -LogName 'pip-check-rerun.log'
    Invoke-CapturedProcess -Executable $venvPython -Arguments @('-m', 'openreel.studio.cli', 'doctor') -LogName 'doctor-rerun.log'
    Assert-LocalStartup
    Write-Host 'PASS: first setup, repeat setup, preserved data, dependencies, imports, doctor and local HTTP startup.'
}
finally {
    foreach ($marker in $createdMarkers) {
        if (Test-Path -LiteralPath $marker -PathType Leaf) { Remove-Item -LiteralPath $marker }
    }
    if ($createdEnv -and (Test-Path -LiteralPath $envPath -PathType Leaf)) {
        if ((Get-FileHash -LiteralPath $envPath -Algorithm SHA256).Hash -eq $envHash) {
            Remove-Item -LiteralPath $envPath
        }
    }
    Stop-Transcript | Out-Null
}
