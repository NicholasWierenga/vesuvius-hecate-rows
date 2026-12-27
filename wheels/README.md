# Windows wheels for the native launcher

**Proposed online setup.** We created an empty environment and printed the dry plan in block 1 on Windows x64 using CPython 3.12.16 and PowerShell 7.7. We checked package metadata and rehearsed dependency resolution with generated packages. We have not installed these 20 wheels. The [real preflight](../native/RESULTS.md#what-the-public-commands-reproduce) used an existing set of libraries.

Use one fresh **Windows x64 CPython 3.12** environment for the launcher and worker. The [demo setup](../USAGE.md#check-your-environment) covers NumPy 2.5.5, Zarr 3.5.0, numcodecs 0.18.0 and Pillow 13.0.0. This recipe adds Torch 2.9.1+cu128 and psutil 7.2.2 to match the [six measured versions](../REPRODUCE.md#prepare-the-gpu-comparison). The 14 indirect pins in [the lock](win312-cu128.txt) are a separate selection based on published wheel metadata.

## 1. Check before downloading packages

Start PowerShell at the root of the trusted checkout with LF line endings. Edit the first two paths. Use a standard 64-bit Windows CPython 3.12 installation with working `venv` and `ensurepip`. Select the actual `python.exe` in the installation root and an unused folder under an existing private parent outside the checkout. Use absolute local drive paths without trailing backslashes. If a path contains an apostrophe, double it in a single-quoted PowerShell string. Keep the same shell at the checkout root for both blocks. No activation or execution-policy change is needed.

```powershell
$BasePython = 'C:\Python312\python.exe'
$NewVenv = 'C:\Private Work\field312'
$PythonExe = $null
$FieldBootstrap = $null
$FieldBootstrap = & {
    $ErrorActionPreference = 'Stop'
    if ($BasePython -isnot [string] -or $BasePython -notmatch '^[A-Za-z]:\\' -or
        $NewVenv -isnot [string] -or $NewVenv -notmatch '^[A-Za-z]:\\') { throw 'Use absolute local paths.' }
    $base = Get-Item -LiteralPath $BasePython
    if ($base -isnot [IO.FileInfo] -or $base.Name -ine 'python.exe' -or
        ($base.Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw 'Choose a regular base python.exe.' }
    $exe = $base.FullName
    function Invoke-FieldPython {
        & $exe -I -B @args | Out-Host
        if ($LASTEXITCODE -ne 0) { throw 'Python failed. Stop here.' }
    }
    Invoke-FieldPython -c "import os,sys,sysconfig; sys.implementation.name=='cpython' and sys.version_info[:2]==(3,12) and sys.version_info.releaselevel=='final' and sysconfig.get_platform()=='win-amd64' and sys.prefix==sys.base_prefix and os.path.samefile(sys.executable,sys.argv[2]) or sys.exit('Need the selected Windows x64 CPython 3.12 base'); os.mkdir(sys.argv[1])" $NewVenv $exe
    Invoke-FieldPython -m venv $NewVenv
    $exe = Join-Path $NewVenv 'Scripts\python.exe'
    $probe = "import sys,sysconfig,importlib.util as u; from pathlib import Path; " +
        "d=Path(sys.argv[1]).resolve(strict=True); b=Path(sys.argv[2]).resolve(strict=True); p=u.find_spec('pip'); " +
        "sys.implementation.name=='cpython' and sys.version_info[:2]==(3,12) and sys.version_info.releaselevel=='final' and " +
        "sysconfig.get_platform()=='win-amd64' and sys.prefix!=sys.base_prefix and Path(sys.prefix).resolve()==d and " +
        "Path(sys.executable).resolve()==d/'Scripts'/'python.exe' and Path(sys.base_prefix).resolve()==b.parent and Path(sys._base_executable).resolve()==b and " +
        "p and p.origin and Path(p.origin).resolve()==d/'Lib'/'site-packages'/'pip'/'__init__.py' or " +
        "sys.exit('Wrong interpreter, environment or pip'); print(sys.executable,sys.version)"
    Invoke-FieldPython -c $probe $NewVenv $BasePython
    Invoke-FieldPython native/run.py
    $exe
}
```

Expect the new interpreter path, Python version and standard-library plan. Leave the new environment and the two path variables unchanged. The plan needs no model, surface, provider or GPU. It does not verify packages.

## 2. Install and verify

This block **downloads wheels**, including the large CUDA build. Allow space for downloads, temporary files and the environment. The lock uses exact HTTPS files from [PyTorch's CUDA 12.8 index](https://download.pytorch.org/whl/cu128/torch/) and [PyPI](https://pypi.org/). The `--no-index` option disables package searches. Direct URLs still use the network. Pip checks each SHA-256 and resolves dependencies from the listed files. Use the supplied lock unchanged. It contains one explicit `--hash` per wheel and no URL fragments. The version display alone cannot verify an environment.

```powershell
$PythonExe = $null
& {
    $ErrorActionPreference = 'Stop'
    if (!$FieldBootstrap) { throw 'Complete block 1 first.' }
    $exe = $FieldBootstrap
    Set-Variable -Scope 1 -Name FieldBootstrap -Value $null
    if ($exe -isnot [string] -or $exe -cne (Join-Path $NewVenv 'Scripts\python.exe')) { throw 'Wrong environment.' }
    $lock = '.\wheels\win312-cu128.txt'
    if ((Get-FileHash -LiteralPath $lock -Algorithm SHA256).Hash -ne '7418db45b244ffc6379051be62720ea468233e915e1ee24a7d4d3ef99fbecefb') { throw 'Check the lock and LF line endings.' }
    $probe = "import sys,sysconfig,importlib.util as u; from pathlib import Path; " +
        "d=Path(sys.argv[1]).resolve(strict=True); b=Path(sys.argv[2]).resolve(strict=True); p=u.find_spec('pip'); " +
        "sys.implementation.name=='cpython' and sys.version_info[:2]==(3,12) and sys.version_info.releaselevel=='final' and " +
        "sysconfig.get_platform()=='win-amd64' and sys.prefix!=sys.base_prefix and Path(sys.prefix).resolve()==d and " +
        "Path(sys.executable).resolve()==d/'Scripts'/'python.exe' and Path(sys.base_prefix).resolve()==b.parent and Path(sys._base_executable).resolve()==b and " +
        "p and p.origin and Path(p.origin).resolve()==d/'Lib'/'site-packages'/'pip'/'__init__.py' or " +
        "sys.exit('Wrong interpreter, environment or pip'); print(sys.executable,sys.version)"
    & $exe -I -B -c $probe $NewVenv $BasePython
    if ($LASTEXITCODE -ne 0) { throw 'Environment changed. Stop here.' }
    function Invoke-FieldPip {
        $entry = "import os,runpy; [os.environ.pop(k) for k in list(os.environ) if k.startswith('PIP_')]; os.environ['PIP_CONFIG_FILE']=os.devnull; runpy.run_module('pip',run_name='__main__',alter_sys=True)"
        & $exe -I -B -c $entry --isolated --require-virtualenv --disable-pip-version-check --no-input --no-cache-dir @args
        if ($LASTEXITCODE -ne 0) { throw 'Pip failed. Stop here.' }
    }
    Invoke-FieldPip --version
    Invoke-FieldPip install --no-index --only-binary=:all: --require-hashes -r $lock
    Invoke-FieldPip check
    $verify = "from importlib.metadata import version; from urllib.parse import unquote; from pathlib import Path; import sys; rows=[r.split() for r in Path(sys.argv[1]).read_text(encoding='ascii').splitlines()]; bad=[n for n,_,url,_ in rows if version(n)!=unquote(url.split('/')[-1]).split('-')[1]]; bad and sys.exit(str(bad))"
    & $exe -I -B -c "$verify; import numpy,zarr,numcodecs,PIL,psutil,torch; print('Packages OK',torch.__version__)" $lock
    if ($LASTEXITCODE -ne 0) { throw 'Package verification failed.' }
    Set-Variable -Scope 1 -Name PythonExe -Value $exe
}
```

After `pip check` succeeds and you see `Packages OK 2.9.1+cu128`, keep this shell open and [continue with the memory plan](../native/README.md#read-the-memory-and-disk-plan). Skip the existing-environment block. This recipe leaves PATH unchanged. Use `& $PythonExe` for any remaining bare `python` command in PowerShell. The second block consumes the first block’s path and sets `$PythonExe` only on success. Even an unsuccessful lock check consumes the saved path. If either block fails after the folder is created, fix the cause, choose a new unused folder and run both blocks again. Never add a fallback index or remove hashes to get past a failure.

Windows CPython 3.12.16 and pip 26.3.1 resolved renamed, metadata-only local test wheels in dry-run mode. The test used a separately supplied pip module in an empty environment. A new venv may bundle a different pip version. That resolver test did not download or install any listed package, validate imports or run the launcher. Windows PowerShell 5.1 and GPU execution remain untested. A CUDA wheel identifies a software build. It does not establish driver compatibility, device availability, BF16 support or model readiness. The native `--check` action also needs authorized assets, the complete verified input and adequate resources.

See [PyTorch 2.9.1 on Windows](https://pytorch.org/get-started/previous-versions/), [Python virtual environments](https://docs.python.org/3.12/library/venv.html), [pip configuration](https://pip.pypa.io/en/stable/topics/configuration/#pip-config-file) and [pip hash checks](https://pip.pypa.io/en/stable/topics/secure-installs/#hash-checking-mode). The wrapper ignores configured package sources in its pip process. Trust the checkout, Python and network separately. Hashes verify agreement with the reviewed lock. They do not certify the publisher or restrict HTTP redirects.
