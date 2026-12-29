# GDUMP1 validation dump format

GDUMP1 holds per-particle state in double precision, for comparing jgadget
with the C Gadget-2 reference beyond the `float32` precision of Gadget snapshot
files. The format is written by jgadget. A patched Gadget-2, used in the development
of jgadget and not part of this repository, wrote the same format. The state of the
gas is in a second dump, `docs/formats/gdump2.md`.

## When it is written

Right after the force computation (`compute_accelerations`) of every step
whose number (`All.NumCurrentTiStep`, starting at 0) appears in the
comma-separated environment variable `JGADGET_DUMP_STEPS` (`GADGET2_DUMP_STEPS` in
the patched Gadget-2). Nothing is written when the variable is unset or empty.

The dump has to come after the forces. Gadget-2 writes snapshots in
`find_next_sync_point_and_drift`, before `compute_accelerations`, so the
`ACCE` block of a snapshot never holds the forces of that step.

At step 0 every particle is active. At later steps only active particles have
fresh accelerations; the others keep their last values (the same in both codes).

## Layout

One file per MPI task: `<OutputDir>gdump_<step>.<task>`. Binary values are
little-endian (native x86-64 order).

```
ASCII line: "GDUMP1 <step> <time> <nfields> <name_1> ... <name_nfields>\n"
int64       count
count records of:
    int64   id
    double  field[nfields]
```

`<time>` is printed with `%.17g`. Readers must use the field names in the
header line, never fixed positions: later versions may append fields.

## Fields

| Name | Meaning |
|---|---|
| `type` | particle type 0..5 (stored as a double) |
| `posx posy posz` | position `P[i].Pos` |
| `velx vely velz` | velocity `P[i].Vel` (Gadget internal velocity) |
| `accx accy accz` | `P[i].GravAccel`: tree gravity, multiplied by G; with `PMGRID` it is the short-range part only |
| `pmx pmy pmz` | `P[i].GravPM`: long-range PM acceleration (0 without `PMGRID`) |

The total gravitational acceleration is `acc + pm`. SPH fields
(density, smoothing length, hydrodynamic acceleration, entropy rate) are not in
GDUMP1; they are in the second dump, GDUMP2.
