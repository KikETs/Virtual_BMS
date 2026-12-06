# Re-test 2 chain (supplement 34): wait for test packs -> check -> truth (parallel with tuning) -> select/extend -> gate -> test -> long -> verdict
$py = "D:\VirtualBMS\.venv\Scripts\python.exe"
$R = "D:\VirtualBMS\results"
$gate = "C:\Users\yyy25\AppData\Local\Temp\claude\aa2a981dc4438ea4\75edef89-07f8-4bc5-8aa6-b11b5bfbd442\scratchpad\gate_truth.py"
Set-Location D:\VirtualBMS\py
New-Item -ItemType Directory -Force "$R\eval_v4" | Out-Null
while (-not (Select-String -Path "$R\packs_v4_test.log" -Pattern "^done" -Quiet)) { Start-Sleep 60 }
& $py check_packs.py "$R\packs_v4\test\test_*_p?.npz" *> "$R\check_packs_v4_test.log"
$env:NWORK = "12"
$tj = Start-Job { param($py) Set-Location D:\VirtualBMS\py; $env:NWORK = "12"; & $py batch_truth_dec.py "D:\VirtualBMS\results\packs_v4\test\test_*_p?.npz" *> "D:\VirtualBMS\results\truth_dec_v4_test.log" } -ArgumentList $py
& $py eval_v4.py tune *> "$R\eval_v4_tune.log"
Wait-Job $tj | Out-Null
$env:NWORK = "22"
& $py eval_v4.py select selected.json *> "$R\eval_v4\extend.log"
& $py eval_v4.py extend 1 *>> "$R\eval_v4\extend.log"
& $py eval_v4.py select selected_r1.json *>> "$R\eval_v4\extend.log"
& $py eval_v4.py extend 2 *>> "$R\eval_v4\extend.log"
& $py eval_v4.py select selected_r2.json *>> "$R\eval_v4\extend.log"
& $py $gate "$R\packs_v4\test\test_*_p?.npz" *> "$R\eval_v4\gate.log"
if ($LASTEXITCODE -ne 0) { "GATE FAILED" | Out-File -Append "$R\eval_v4\gate.log"; exit 1 }
& $py eval_v4.py test *> "$R\eval_v4_test.log"
& $py eval_v4.py long *> "$R\eval_v4_long.log"
& $py verdict_v4.py *> "$R\eval_v4\verdict.log"
"chain done"
