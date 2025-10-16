# ===== CONFIG =====
$epsilon    = 0.03
$minSamples = 10

$datasets        = @(20000, 40000, 80000, 120000)
$serialThreads   = @(1)          # serial: solo 1
$parallelThreads = @(1, 6, 24)   # P1/P2
$iters           = 10

$exeSerial = ".\dbscan_serial.exe"
# P1 historically named either 'paralell12.exe' or 'parallel12.exe' in this repo; try both
$exeP1_try1 = ".\paralell12.exe"
$exeP1_try2 = ".\parallel12.exe"
$exeP2     = ".\dbscan_parallel2.exe"

# Resolve P1 executable to the first existing file
if (Test-Path $exeP1_try1) {
    $exeP1 = $exeP1_try1
} elseif (Test-Path $exeP1_try2) {
    $exeP1 = $exeP1_try2
} else {
    # Favor try1 name for messages when neither exists
    $exeP1 = $exeP1_try1
}

$outCsv = "bench_results.csv"
# Header: required columns (status intentionally removed to match requested output)
"version,iter,N,threads,epsilon,min_samples,tiempo_s,cores_detectados" | Out-File -Encoding ASCII $outCsv

function Invoke-AppendRow {
    param(
        [string]$version, [string]$exe, [int]$N, [double]$eps, [int]$minS, [int]$thr, [int]$iter
    )

    $procArgs = @($N, $eps, $minS, $thr)

    # Verifica que el ejecutable exista antes de intentar ejecutar
    if (-not (Test-Path $exe)) {
        Write-Warning "Executable not found: $exe -- writing empty row (status=1)"
        # Escribe fila vacía con status 1 (no ejecutado)
        "$version,$iter,$N,$thr,$eps,$minS,," | Out-File -Append -Encoding ASCII $outCsv
        return
    }

    # Ejecuta y captura TODA la salida como string (evita nulos)
    $out = (& $exe @procArgs 2>&1) | Out-String

    # Inicializa campos vacíos por si no hay match
    $tiempo   = ""
    $coresDet = ""

    # Extrae tiempo (puede venir como 'Tiempo_total_s: <n>' o 'Tiempo_total_s: <n>')
    if ($out -match 'Tiempo_total_s:\s*([0-9]+(?:\.[0-9]+)?)') {
        $tiempo = $Matches[1]
    }

    # Algunos ejecutables imprimen 'Cores_detectados:' y otros 'Cores:'
    if ($out -match 'Cores_detectados:\s*([0-9]+)') {
        $coresDet = $Matches[1]
    } elseif ($out -match '\bCores:\s*([0-9]+)') {
        $coresDet = $Matches[1]
    }

    # Escribe fila (sin status, 7 columnas solicitadas)
    "$version,$iter,$N,$thr,$eps,$minS,$tiempo,$coresDet" | Out-File -Append -Encoding ASCII $outCsv
}

# Pre-run summary of which executables will be used (and warn if missing)
Write-Host "Executables to be used:"
Write-Host "  Serial: $exeSerial" -ForegroundColor Cyan
Write-Host "  P1:     $exeP1" -ForegroundColor Cyan
Write-Host "  P2:     $exeP2" -ForegroundColor Cyan

if (-not (Test-Path $exeSerial)) { Write-Warning "Serial executable not found: $exeSerial" }
if (-not (Test-Path $exeP1))      { Write-Warning "P1 executable not found (expected either $exeP1_try1 or $exeP1_try2)." }
if (-not (Test-Path $exeP2))      { Write-Warning "P2 executable not found: $exeP2" }

# ===== CORRIDAS =====
foreach ($N in $datasets) {
    # Serial: solo 1 hilo
    foreach ($t in $serialThreads) {
        1..$iters | ForEach-Object {
            Invoke-AppendRow -version "serial" -exe $exeSerial -N $N -eps $epsilon -minS $minSamples -thr $t -iter $_
        }
    }
    # P1
    foreach ($t in $parallelThreads) {
        1..$iters | ForEach-Object {
            Invoke-AppendRow -version "p1" -exe $exeP1 -N $N -eps $epsilon -minS $minSamples -thr $t -iter $_
        }
    }
    # P2
    foreach ($t in $parallelThreads) {
        1..$iters | ForEach-Object {
            Invoke-AppendRow -version "p2" -exe $exeP2 -N $N -eps $epsilon -minS $minSamples -thr $t -iter $_
        }
    }
}

# Pre-run summary of which executables will be used (and warn if missing)
Write-Host "Executables to be used:"
Write-Host "  Serial: $exeSerial" -ForegroundColor Cyan
Write-Host "  P1:     $exeP1" -ForegroundColor Cyan
Write-Host "  P2:     $exeP2" -ForegroundColor Cyan

if (-not (Test-Path $exeSerial)) { Write-Warning "Serial executable not found: $exeSerial" }
if (-not (Test-Path $exeP1))      { Write-Warning "P1 executable not found (expected either $exeP1_try1 or $exeP1_try2)." }
if (-not (Test-Path $exeP2))      { Write-Warning "P2 executable not found: $exeP2" }

Write-Host "`nListo. Resultados en $outCsv"
