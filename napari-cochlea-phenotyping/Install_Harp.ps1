# Install_Harp.ps1: downloads Harp from GitHub and installs it.
#
# Double-click Install_Harp.bat (or run: powershell -ExecutionPolicy Bypass -File .\Install_Harp.ps1).
# 1. Downloads the latest Harp (plugin, measurement scripts and trained models) from GitHub.
#    If the repository is private, you are asked once for a GitHub access token (see the note below).
# 2. Unzips it to Documents\Harp. An earlier copy there is renamed Harp_previous_<date>, not deleted.
# 3. Runs the installer that comes with it: Miniforge if needed, a Python environment with napari and the
#    measurement packages (PyTorch with graphics card support when an NVIDIA card is found), and the Desktop
#    shortcuts "Harp" and "Harp prompt".
# Options: -Dest <folder> to install somewhere other than Documents\Harp; -DownloadOnly to download and unzip only.
# No administrator rights are needed. Everything is written to Documents\Install_Harp_log.txt.
#
# Access token (only if the repository is made private again): on GitHub, open Settings > Developer settings > Personal access tokens >
# Fine-grained tokens > Generate new token, choose the napari-cochlea-phenotyping repository with Contents: Read-only,
# and paste the token when asked. It is used for this download only and is not saved.

param([string]$Dest = "", [switch]$DownloadOnly)
$ErrorActionPreference = "Stop"
$Repo = "jenkinsshawn/napari-cochlea-phenotyping"
$Branch = "main"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Log = Join-Path ([Environment]::GetFolderPath("MyDocuments")) "Install_Harp_log.txt"   # Documents, so it works from a read-only lab drive
if (-not $Dest) { $Dest = Join-Path ([Environment]::GetFolderPath("MyDocuments")) "Harp" }
Start-Transcript -Path $Log -Force | Out-Null

function Step($msg) { Write-Host ""; Write-Host ("== " + (Get-Date -Format "HH:mm") + "  " + $msg) -ForegroundColor Cyan }

try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $ProgressPreference = "SilentlyContinue"            # much faster downloads in Windows PowerShell
    $Zip = Join-Path $env:TEMP "harp_download.zip"

    Step "Downloading Harp from GitHub"
    $ok = $false
    try {
        Invoke-WebRequest -UseBasicParsing -Uri "https://codeload.github.com/$Repo/zip/refs/heads/$Branch" -OutFile $Zip
        $ok = $true
    } catch {
        Write-Host "The repository is private, so the download needs a GitHub access token (see the top of this file)."
    }
    if (-not $ok) {
        $tok = $env:HARP_GITHUB_TOKEN
        if (-not $tok) {
            $sec = Read-Host "Paste your GitHub access token and press Enter" -AsSecureString
            $tok = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec))
        }
        $headers = @{ Authorization = "Bearer $tok"; Accept = "application/vnd.github+json" }
        Invoke-WebRequest -UseBasicParsing -Uri "https://api.github.com/repos/$Repo/zipball/$Branch" -Headers $headers -OutFile $Zip
        $tok = $null
    }
    Write-Host ("Downloaded {0:N0} MB" -f ((Get-Item $Zip).Length / 1MB))

    Step "Unzipping to $Dest"
    if (Test-Path $Dest) {
        $old = "$Dest" + "_previous_" + (Get-Date -Format "yyyy-MM-dd_HHmm")
        Rename-Item $Dest $old
        Write-Host "The earlier copy was renamed $old"
    }
    $Tmp = Join-Path $env:TEMP ("harp_unzip_" + [guid]::NewGuid().ToString("N"))
    Expand-Archive -Path $Zip -DestinationPath $Tmp -Force
    $top = Get-ChildItem $Tmp -Directory | Select-Object -First 1     # GitHub puts everything in one top folder
    Move-Item $top.FullName $Dest
    Remove-Item $Tmp -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item $Zip -Force -ErrorAction SilentlyContinue

    $Installer = Join-Path $Dest "install_cochlea_phenotyping.ps1"
    if (-not (Test-Path $Installer)) { throw "The download has no install_cochlea_phenotyping.ps1; it may be incomplete. Run this file again." }

    if ($DownloadOnly) { Step "Downloaded to $Dest (installer not run)"; return }

    Step "Installing (this takes 10 to 30 minutes the first time)"
    Stop-Transcript | Out-Null
    & powershell -NoProfile -ExecutionPolicy Bypass -File $Installer
    $code = $LASTEXITCODE
    Start-Transcript -Path $Log -Append | Out-Null
    if ($code -ne 0) { throw "The installer stopped with an error. Its record is in $Dest\install_log.txt." }

    Step "Done"
    Write-Host "Harp is installed in $Dest. Open it from the Harp shortcut on your Desktop."
    Write-Host "The guide is $Dest\napari-cochlea-phenotyping\Harp_user_guide.docx."
}
catch {
    Write-Host ""
    Write-Host ("Installation stopped: " + $_.Exception.Message) -ForegroundColor Red
    Write-Host "The full record is in $Log; sending that file is the quickest way to get help."
}
finally {
    try { Stop-Transcript | Out-Null } catch { }
}
