# Aumory installer for Windows.
#   irm https://aumory.com/install.ps1 | iex
# Optional: $env:AUMORY_VERSION = "v0.1.0" to pin a release (default: latest).

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Repo = "aumory/aumory"
$InstallDir = Join-Path $HOME ".aumory\bin"

function Install-Aumory {
    $arch = $env:PROCESSOR_ARCHITECTURE
    if ($arch -ne "AMD64") {
        throw "Unsupported architecture: $arch. Aumory currently ships for 64-bit x86 Windows."
    }
    $target = "x86_64-pc-windows-msvc"
    $asset = "aumory-$target.zip"

    $version = $env:AUMORY_VERSION
    if ($version) {
        $base = "https://github.com/$Repo/releases/download/$version"
    } else {
        $base = "https://github.com/$Repo/releases/latest/download"
    }

    $tmp = Join-Path ([IO.Path]::GetTempPath()) ("aumory-" + [Guid]::NewGuid())
    New-Item -ItemType Directory -Path $tmp | Out-Null
    try {
        Write-Host "Downloading $asset..."
        $zip = Join-Path $tmp $asset
        Invoke-WebRequest "$base/$asset" -OutFile $zip -UseBasicParsing
        $sums = (Invoke-WebRequest "$base/SHA256SUMS" -UseBasicParsing).Content
        if ($sums -is [byte[]]) { $sums = [Text.Encoding]::UTF8.GetString($sums) }

        $line = ($sums -split "`n") | Where-Object { $_ -match "\s\*?$([regex]::Escape($asset))\s*$" } | Select-Object -First 1
        if (-not $line) { throw "No checksum found for $asset." }
        $expected = ($line -split "\s+")[0].ToLower()
        $actual = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
        if ($expected -ne $actual) { throw "Checksum mismatch for $asset." }

        Expand-Archive $zip -DestinationPath $tmp -Force
        New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
        Copy-Item (Join-Path $tmp "aumory.exe") (Join-Path $InstallDir "aumory.exe") -Force
    } finally {
        Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }

    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $parts = @($userPath -split ";" | Where-Object { $_ })
    if ($parts -notcontains $InstallDir) {
        [Environment]::SetEnvironmentVariable("Path", (($parts + $InstallDir) -join ";"), "User")
    }
    if (($env:Path -split ";") -notcontains $InstallDir) {
        $env:Path = "$env:Path;$InstallDir"
    }

    Write-Host ""
    Write-Host "Aumory installed to $InstallDir\aumory.exe" -ForegroundColor Green
    Write-Host "Run 'aumory' in any project folder to start."
    Write-Host "If the command is not found, open a new terminal."
}

Install-Aumory
