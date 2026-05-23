<#
.SYNOPSIS
    Test the Malarky LLM -> TTS pipeline from PowerShell.

.EXAMPLE
    .\test_speak.ps1
    .\test_speak.ps1 -Prompt "Tell me a joke" -Voice bm_george -Model llama2
#>
param(
    [string]$Prompt    = "In two sentences, what is the speed of light and why does it matter?",
    [string]$Model     = "llama2",
    [string]$Voice     = "af_heart",
    [string]$RouterUrl = "http://localhost:8000",
    [string]$TtsUrl    = "http://localhost:8080"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# ── helpers ───────────────────────────────────────────────────────────────────

function New-WavBytes {
    param([byte[]]$Pcm, [int]$SampleRate = 24000)
    $channels = 1; $bps = 16
    $ms = [System.IO.MemoryStream]::new()
    $bw = [System.IO.BinaryWriter]::new($ms)
    $enc = [System.Text.Encoding]::ASCII
    $bw.Write($enc.GetBytes("RIFF"))
    $bw.Write([int32]($Pcm.Length + 36))
    $bw.Write($enc.GetBytes("WAVEfmt "))
    $bw.Write([int32]16)                                         # fmt chunk size
    $bw.Write([int16]1)                                          # PCM
    $bw.Write([int16]$channels)
    $bw.Write([int32]$SampleRate)
    $bw.Write([int32]($SampleRate * $channels * $bps / 8))       # byte rate
    $bw.Write([int16]($channels * $bps / 8))                     # block align
    $bw.Write([int16]$bps)
    $bw.Write($enc.GetBytes("data"))
    $bw.Write([int32]$Pcm.Length)
    $bw.Write($Pcm)
    $bw.Flush()
    return $ms.ToArray()
}

function Write-Step([string]$Msg) {
    Write-Host "  $Msg" -ForegroundColor Cyan
}

# ── health check ──────────────────────────────────────────────────────────────

Write-Host "`nChecking services..." -ForegroundColor Yellow

try {
    $tts = Invoke-RestMethod -Uri "$TtsUrl/health" -TimeoutSec 5
    $loaded = if ($tts.model_loaded) { "model loaded" } else { "model NOT loaded" }
    Write-Step "TTS    : $($tts.status)  ($loaded, $($tts.sample_rate) Hz)"
} catch {
    Write-Error "TTS service unreachable at $TtsUrl — is the container running?"
    exit 1
}

try {
    $router = Invoke-RestMethod -Uri "$RouterUrl/health" -TimeoutSec 5
    Write-Step "Router : $($router.status)"
} catch {
    Write-Error "Router unreachable at $RouterUrl"
    exit 1
}

if (-not $tts.model_loaded) {
    Write-Error "Kokoro model not loaded yet — check TTS container logs."
    exit 1
}

# ── call /v1/chat/speak ───────────────────────────────────────────────────────

Write-Host "`nCalling /v1/chat/speak..." -ForegroundColor Yellow
Write-Step "prompt : $Prompt"
Write-Step "model  : $Model"
Write-Step "voice  : $Voice"

$body = @{
    model    = $Model
    messages = @(@{ role = "user"; content = $Prompt })
} | ConvertTo-Json -Depth 3

$sw = [System.Diagnostics.Stopwatch]::StartNew()

$resp = Invoke-WebRequest `
    -Uri "$RouterUrl/v1/chat/speak?voice=$Voice" `
    -Method POST `
    -ContentType "application/json" `
    -Body $body `
    -TimeoutSec 120

$sw.Stop()

# Kokoro always outputs 24 kHz mono 16-bit PCM
$pcm = $resp.Content      # byte[]
$sampleRate = 24000
$durationSec = [math]::Round($pcm.Length / ($sampleRate * 2), 2)
$kb = [math]::Round($pcm.Length / 1024, 1)

Write-Host ""
Write-Step "round-trip : $($sw.ElapsedMilliseconds) ms"
Write-Step "audio      : $durationSec s  ($kb KB PCM)"

# ── wrap PCM in a WAV header and play ────────────────────────────────────────

$wavBytes = New-WavBytes -Pcm $pcm -SampleRate $sampleRate
$tmp = [System.IO.Path]::Combine(
    $env:TEMP, "malarky_$(Get-Date -Format 'yyyyMMddHHmmss').wav"
)
[System.IO.File]::WriteAllBytes($tmp, $wavBytes)

Write-Host "`nPlaying audio..." -ForegroundColor Yellow
$player = [System.Media.SoundPlayer]::new($tmp)
$player.PlaySync()

Remove-Item $tmp -ErrorAction SilentlyContinue
Write-Host "Done.`n" -ForegroundColor Green
