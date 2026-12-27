# Did the whole export arrive?

A missing Zarr tile can read as zero. Verify the file tree before using a copied bundle. Start with a complete, independently verified, stationary original. Choose the folder containing `image.png` for a single pair or `index.json` for the whole region set.

These PowerShell commands use Windows `tar.exe` (tested with bsdtar 3.8.9) and `fc.exe`. Use the same tool and format at both ends. Work in a private directory outside the export. Use ordinary files and directories without links.

Start with a complete, independently verified export. Use fresh private working directories outside the trees, one writer, and ordinary local paths without links. Keep both trees stationary. Paste each block as a unit. At the source, set `ORIGINAL` to the export directory.

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $root = 'ORIGINAL'
    if (-not (Test-Path -LiteralPath $root -PathType Container)) { throw 'Choose an existing source folder.' }
    if (Test-Path -LiteralPath 'origin.mtree') { throw 'Choose a fresh manifest name.' }
    tar.exe -cf origin.mtree --format=mtree --options '!all,type,size,sha256' -C "$root" .
    if ($LASTEXITCODE) { throw 'Source inventory failed.' }
}
```

Copy the entire export into a new location, including dotfiles, hidden files and empty directories. Bring the trusted `origin.mtree` separately into the destination working directory. Set `RECEIVED` to the copied export directory.

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $root = 'RECEIVED'
    if (-not (Test-Path -LiteralPath $root -PathType Container)) { throw 'Choose an existing destination folder.' }
    if (-not (Test-Path -LiteralPath 'origin.mtree' -PathType Leaf)) { throw 'Bring the trusted manifest first.' }
    if (Test-Path -LiteralPath 'received.mtree') { throw 'Choose a fresh inventory name.' }
    tar.exe -cf received.mtree --format=mtree --options '!all,type,size,sha256' -C "$root" .
    if ($LASTEXITCODE) { throw 'Destination inventory failed.' }
    fc.exe /b origin.mtree received.mtree > $null
    if ($LASTEXITCODE) { throw 'Copy mismatch or comparison failed.' }
    'Copy matches.'
}
```

Any failure leaves the copy unverified. A failed scan may leave a partial manifest. Use a fresh working directory for a retry and retain the trusted source manifest from the successful scan. Matching manifests establish tree consistency. An incomplete original can also match its copy.

This reads every stored file once per inventory and records relative names, types, sizes and SHA-256. The root name and timestamps can change. Extra files cause a mismatch. Keep both manifests private.

For a [generated rehearsal](roi/EXAMPLE.md), copy the rosettes set and query its first pair from the checkout.

```powershell
python -I -B profiles/profiles.py 'RECEIVED/region-0001' --xy 160 160
```

Expect map byte 204, native Z 3 byte 51 and Z 18 byte 227. Losing one stored tile left the map at 204 and changed Z 3 to zero. The third region intentionally has no stored volume tiles.
