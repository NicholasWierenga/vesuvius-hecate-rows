# Inspect paired Hecate outputs at selected pixels

`profiles.py` returns one JSON document with the learned 2D value and the 3D profile for each requested pixel. It reads a trusted, complete local bundle containing `image.png`, `image.json` and `volume.zarr`. It needs no model, weights or network. Keep queries and replies private.

Use Python 3.12 with NumPy, Pillow, Zarr-Python 3 and numcodecs. The tested versions were 2.5.5, 13.0.0, 3.5.0 and 0.18.0 respectively.

[Explore the generated example in a browser](DESK.md) or try the command-line reader below.

## Try a generated example

In this directory, run the tests and make a new synthetic bundle. The last command prints only the requested synthetic points.

```sh
python -B -m unittest -v test_profiles
python -B -c "from test_profiles import make_demo; make_demo('generated-demo')"
python -B profiles.py generated-demo --xy 259 3 --xy 0 0 --reference-z 9
```

Coordinates are zero-based PNG **X then Y** (column, row). Supply `--xy X Y` once per point, or use `--points FILE` for a JSON list. Use `--points -` to read JSON from standard input and keep coordinates out of shell history. Here is an example for the synthetic bundle.

```json
[{"x":259,"y":3},{"x":1,"y":1,"supported":false}]
```

The reader preserves input order and repeats. It rejects out-of-bounds pixels and conflicting support flags before writing a response. Errors return a nonzero status. With no explicit points there is no query.

## Query a large local map

Pillow's usual image-size guard applies by default. If it refuses a large map, check the bundle's origin, completeness and dimensions independently. Confirm there is room for the full grayscale image, decoder buffers and query results. For a **trusted local bundle only**, pass the verified width times height as one integer to `--max-pixels`. For example, a 13,500 by 13,500 PNG has 182,250,000 pixels.

```sh
python -B profiles.py "PATH_TO_COMPLETE_BUNDLE" --points points.json --max-pixels 182250000
```

This option applies only to that query. It accepts a cap from 1 to 402,653,184 pixels (384 Mi pixels), with at most 131,072 pixels per axis. It checks the PNG dimensions against the sidecars and verifies the PNG before decoding. A smaller cap rejects the request. The option does not change Pillow's global limit or bound total process memory. Avoid it for unknown files. The equivalent Python keyword is `max_pixels=182250000`.

## Read the response

- `points[i].head2d_u8` is the PNG byte. `points[i].head3d_u8[j]` is the separate 3D head byte at `z_native[j]`. Divide a byte by `probability_divisor` (255) for the quantized model score. There is no normalization across depth.
- `evaluated_z_interval` is half-open. Only those planes appear in the reply. `z_native` gives increasing plane indices in the supplied render, including when inference used `reverse_z`. Do not flip the profile again. The synthetic example spans planes 2 through 17. Coarse indices refer to the supplied coarse render, which may already be pooled.
- `--reference-z N` sets `offset_planes[j] = z_native[j] - N`. Omit it to leave `reference_z` and `offset_planes` null. The reader makes no assumption about a surface plane.
- `column_support` defaults to `unknown`. Quantization and masking can both produce zero. If you have aligned source evidence, set `supported` to whether any input byte in the **central model window** at that pixel was nonzero. This window has 64 fine or 16 coarse planes before output margins. A supplied boolean applies to every occurrence of that pixel. An explicitly unsupported column must have both heads zero. Its raw PNG byte is preserved and its 3D profile is null. A supported column may still have an all-zero profile.

The output describes model scores. It cannot establish ink, sheet identity or physical depth. In the [atlas study](https://github.com/rodriguescarson/eligible-scroll-atlas/blob/0c0566ccd07652ef4bc9fa1926491983d520942f/findings/hecate-3d-result.md), non-ink pixels also showed concentration in depth.

## Scope and cost

This is a sparse query example. It uses a single Zarr `vindex` selection over the distinct requested pixels, letting Zarr group chunk reads. Pillow decodes the full grayscale PNG once, subject to its normal image-size limits unless you explicitly set a trusted cap. Coordinate and result memory grow with the number of requested pixels and planes. For dense masks, a tiled reduction can avoid producing a profile per pixel.

The reader checks the two sidecars, image layout, Zarr schema, spacing, direction and interval. These checks cannot prove that two same-shaped exports came from the same run. Zarr treats absent chunks as zero, including chunks lost during an interrupted copy. Verify the bundle independently and keep it stationary while reading.
