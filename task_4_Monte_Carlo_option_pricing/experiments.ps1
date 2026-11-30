# Initialize output file
"N;num_threads;generator;C_cap;C;E_N;time_parallel;time_total" |
    Set-Content output.csv

# Experiment 1: accuracy

foreach ($k in 8..24) {
    $N = [int][math]::Pow(2, $k)

    foreach ($gen in @(0, 1)) {
        Write-Host "Accuracy: N=$N, generator=$gen"

        .\task_4.exe $N 1 $gen

        if ($LASTEXITCODE -ne 0) {
            throw "Experiment failed"
        }
    }
}

# Experiment 2: parallel performance

$sizes = @(65536, 1048576, 16777216)
$threads = @(1, 2, 4, 8, 12)
$repeats = 5

foreach ($N in $sizes) {
    foreach ($gen in @(0, 1)) {
        foreach ($p in $threads) {
            foreach ($rep in 1..$repeats) {
                Write-Host "Performance: N=$N, threads=$p, generator=$gen, run=$rep"

                .\task_4.exe $N $p $gen

                if ($LASTEXITCODE -ne 0) {
                    throw "Experiment failed"
                }
            }
        }
    }
}

Write-Host "All experiments completed"