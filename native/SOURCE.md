# Verify the native PHerc0009B input

Use Python 3.12 on a trusted, fully local snapshot that stays unchanged through verification and downstream use. This check is read-only and offline. It requires an independent expected digest. Deriving that digest from the candidate directory itself cannot establish source identity.

For PowerShell, stay at the trusted checkout root in the same session. Keep the [selected interpreter](README.md#choose-one-windows-interpreter) in `$PythonExe`. In portable examples, use `& $PythonExe` in PowerShell wherever the command is `python`. For standalone source verification, an absolute path to a trusted CPython 3.12 interpreter also works.

Already have an authorized offline snapshot? Go directly to the [trusted inventory example](#example-with-a-trusted-inventory) if your separate records establish the render, acquisition metadata, complete key list and SHA-256 of the exact header and each stored body. A catalog entry, object sizes or ETags alone cannot establish this identity.

If you already have an independent addressed digest, keep it in the private PowerShell variable `$expected` and set `$inputRoot` to the bare directory. From the checkout root run `& $PythonExe -I -B native/verify_source.py "$inputRoot" --expect-sha256 "$expected"` and require exit zero. Keep command lines private. There is no need to reconstruct the CSV in this case.

For an existing multiscale store with the exact bare layout, use the level-zero subdirectory directly. Leave the outer group metadata and sibling levels in place. Check the outer attributes separately. Extra files inside the selected array, including its own `.zattrs`, cause rejection. Never edit the verified source to make it pass.

## Establish the expected value

This project includes no download client or historical inventory. Obtain permission and review the [data conditions](https://scrollprize.org/data#licenses) first. If acquiring a new copy, use your own authorized retrieval workflow to prepare the private record in the same pass.

1. Confirm attribution and the [official catalog](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json). Check segment 20250510172804, T2 target 20250820154339, the [render attributes](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/segments/20250510172804/surface-volumes/2.401um-0.35m-77keV-volume-20250820154339-t2.zarr/.zattrs), sibling `.zgroup` and [L0 descriptor](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/segments/20250510172804/surface-volumes/2.401um-0.35m-77keV-volume-20250820154339-t2.zarr/0/.zarray). Confirm original ZYX order, unit slice step, 109 slices, 2.401 µm spacing on all axes and zero translation. A bare array cannot establish these facts.
2. For authorized current-source verification use anonymous HTTPS with certificate checks. Enumerate the complete render prefix ending in `/0/` via S3 ListObjectsV2, following all continuation tokens. Require unique keys, sizes and quoted ETags. For each listed object issue a conditional GET with that ETag in `If-Match`. Require HTTP 200, matching ETag, expected content and received lengths, and verify any independently supplied checksum. An ETag is an opaque validator. Do not assume it is MD5.
3. Record SHA-256 of each verified body during acquisition. Repeat the listing and metadata checks. Stop on changed validators, unavailable objects, incomplete listings or any disagreement. Keep these records separately. This does not prove an atomic snapshot or a match to historical benchmark bytes.

## Preserve the layout

Use ordinary, fully local, single-link files. Hard-linked copies and placeholders can fail verification even if their lengths look correct. The bare directory holds only `.zarray` and present `0/Y/X` files. Remove the level prefix from remote `0/.zarray` and `0/0/Y/X`. Keep decimal indices canonical, with no leading zeroes. Preserve listed all-zero chunks. Never create placeholders for gaps.

| Quantity | Required |
| --- | --- |
| Parent Z,Y,X | 109 × 14,682 × 21,231 |
| C-order Zarr v2 chunks | 109 × 128 × 128, `\|u1`, slash keys, integer fill 0, null compressor and filters |
| Stored bodies | 18,092 × 1,785,856 B = 32,309,706,752 B |
| Including the bare header | 32,309,706,960 B original or 32,309,706,919 B rebuilt |
| Grid | 115 × 166 positions, 998 absent |

The last row has 90 logical pixels and the last column has 111. All 280 positions on row 114 or column 165 are absent. Each full row has stored data. The expected digest binds the 718 specific interior gaps.

Only the **original 208-byte** level-0 `.zarray`, copied unchanged as binary, can reproduce the historical input identity. Text redirection or a JSON round trip can change its bytes. A deliberate rebuild with the **167-byte replay encoding** uses the same strict schema but has a distinct physical identity. Keep it in a separate tree with its own expected digest. Never switch encodings to bypass a mismatch. Derive the latter separately from the independently verified descriptor with `(json.dumps(descriptor, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")`. Use the SHA-256 of the chosen bytes in your independent inventory. The verifier hashes the header as found and never substitutes another encoding.

## Move a verified copy

Copy the whole bare directory in binary form, including `.zarray`. Wildcards can omit that dotfile. Store transfer archives and trusted records outside the array. After transfer, give the verifier the restored directory directly containing `.zarray` and `0`. Check against the original independent digest. ZIP integrity checks can pass even when the archive never contained the complete inventory.

## Example with a trusted inventory

Start PowerShell at the checkout root and adjust both paths below. Use a separately verified UTF-8 CSV with columns `key,sha256` and bare names as above. Preserve lowercase headings and forward slashes even on Windows, for example `0/2/10`. In Windows PowerShell use `Export-Csv -Encoding UTF8 -NoTypeInformation` for the inventory and convert uppercase hash strings with `.ToLowerInvariant()` before export. Include the chosen header once and each stored tile once. Omit gaps. The example reads only the CSV to derive the expectation. It sorts the header first, then Y and X numerically. Each ASCII record contains the relative key, LF, lowercase file digest and LF.

Paste the entire block into the same PowerShell session you will use for the launcher. Keep the leading dot and the braces. Use single quotes around literal paths and double any apostrophe within them. Omit trailing slashes on input and output folder names. Windows PowerShell 5.1 can merge a quoted path ending in a backslash with the next argument.

```powershell
. {
    $expected = $null
    $ErrorActionPreference = 'Stop'
    $inventory = '../verified-inventory.csv'
    $inputRoot = '../native-L0.zarr'
    if ([string]::IsNullOrWhiteSpace($inputRoot) -or $inputRoot -match '[\\/]\z') {
        throw 'Use an input folder path without a trailing slash.'
    }
    $candidate = @'
import csv, hashlib, re, sys
records = {}
with open(sys.argv[1], encoding="utf-8-sig", newline="") as f:
    rows = csv.reader(f, strict=True)
    if next(rows) != ["key", "sha256"]:
        raise ValueError("CSV header")
    for key, digest in rows:
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("file digest")
        y, x = (-1,-1) if key == ".zarray" else map(int, key.split("/")[1:])
        if key != ".zarray" and not (key == f"0/{y}/{x}" and 0 <= y < 114 and 0 <= x < 165):
            raise ValueError("tile address")
        if (y,x) in records:
            raise ValueError("duplicate key")
        records[y,x] = f"{key}\n{digest}\n".encode("ascii")
if len(records) != 18093 or (-1,-1) not in records:
    raise ValueError("incomplete inventory")
if {y for y, x in records if y >= 0} != set(range(114)):
    raise ValueError("expected stored chunks in each row from 0 through 113")
print(hashlib.sha256(b"".join(records[k] for k in sorted(records))).hexdigest())
'@ | & $PythonExe -I -B - $inventory
    if ($LASTEXITCODE -ne 0 -or $candidate -isnot [string] -or $candidate -cnotmatch '\A[0-9a-f]{64}\z') {
        throw 'Invalid independent inventory'
    }
    $reply = & $PythonExe -I -B native/verify_source.py "$inputRoot" --expect-sha256 "$candidate"
    if ($LASTEXITCODE -ne 0 -or $reply -isnot [string] -or [string]::IsNullOrWhiteSpace($reply)) {
        throw 'Native input rejected'
    }
    $verified = ($reply | ConvertFrom-Json).verified
    if ($verified -isnot [bool] -or -not $verified) { throw 'Native input rejected' }
    $expected = $candidate
    $reply
}
```

The CSV checks cannot authenticate which interior positions are missing. Require both a trusted inventory and a successful local verification. Keep `$inputRoot` and `$expected` in the same PowerShell session for the [launcher check](README.md#check-without-starting-a-worker).

Success reports shape, counts and body bytes. The imported function `verify_source.verify(root, expected)` also returns the private digest as `sha256`. Failures raise `ValueError` or `OSError`. Keep the expected value private.

Run generated tests with `python -I -B native/test_verify_source.py -v`. AI-assisted software under the project's MIT terms. Credit Vesuvius Challenge and ESRF Grenoble BM18 and follow the [data and citation conditions](https://scrollprize.org/data#how-to-cite).
