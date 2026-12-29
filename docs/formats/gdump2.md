# GDUMP2 validation dump format

GDUMP2 holds the SPH state of the gas particles in double precision. It goes with GDUMP1
(`docs/formats/gdump1.md`), which holds the gravity state of all the particles. The format is written by
jgadget. A patched Gadget-2, used in the development of jgadget to compare both codes and not part of this
repository, wrote the same format.

## When it is written

Only in runs with gas:

- `<OutputDir>gdump2_<step>.<task>`, next to the GDUMP1 file, right after the force computation
  (`compute_accelerations`) of the steps listed in the environment variable `JGADGET_DUMP_STEPS`.
- With `--dump-step0 <prefix>`, in the directory of the prefix: `gdump2_init.<task>`, the state at the end of the
  start-up (C `init()`: after the first smoothing lengths and the conversion from internal energy to entropy), and
  `gdump2_0.<task>`, after the forces of step 0.

Every task writes its own file, also a task without gas particles (its count is 0).

## Layout

Only the local gas particles are written, in the order in which the task holds them. Binary values are
little-endian.

```
ASCII line: "GDUMP2 <step> <time> 19 id density hsml entropy dtentropy pressure hax hay haz divvel curlvel dhsml numngb maxsigvel vpx vpy vpz left right\n"
int64       count
count records of:
    int64   id
    double  field[18]
```

The header is one line. `<time>` is printed with `%.17g`, `<step>` is -1 in `gdump2_init`, and the number of
fields, 19, includes `id`.

## Fields

They are the values of `SphP[i]` in Gadget-2, in this order:

| Name | Gadget-2 variable |
|---|---|
| `density` | `Density` |
| `hsml` | `Hsml` |
| `entropy` | `Entropy` |
| `dtentropy` | `DtEntropy` |
| `pressure` | `Pressure` |
| `hax hay haz` | `HydroAccel[3]` |
| `divvel` | `DivVel` |
| `curlvel` | `CurlVel` |
| `dhsml` | `DhsmlDensityFactor` |
| `numngb` | `NumNgb` |
| `maxsigvel` | `MaxSignalVel` |
| `vpx vpy vpz` | `VelPred[3]` |
| `left` | `Left` |
| `right` | `Right` |
