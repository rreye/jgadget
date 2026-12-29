# pygadget

Small Python tools to read Gadget snapshots and GDUMP1 dumps
(`docs/formats/gdump1.md`) and to compare particle sets by ID.

```sh
python3 -m venv tools/pygadget/.venv
tools/pygadget/.venv/bin/pip install -r tools/pygadget/requirements.txt
cd tools/pygadget && .venv/bin/python -m pytest -q      # tests read src/test/resources/ics

# then, from tools/pygadget: compare two dumps, a dump and a snapshot, or two snapshots
.venv/bin/python -m pygadget.compare A/gdump_0 B/gdump_0 --fields pos,vel,acc,pm --rtol 1e-6
```

To read a snapshot from Python, also from `tools/pygadget`:

```python
from pygadget import snapshot

header, blocks = snapshot.read("../../output/gassphere/snapshot_015")
print(header["time"], blocks["POS"].shape)
```

`compare` matches particles by ID and prints, per field, the maximum, median
and 99th percentile of the relative error `|a-b|/|b|` (vector norm for
3-vectors). Gadget snapshot blocks are `float32`; use GDUMP1 dumps for
comparisons tighter than about 1e-7.

In format 1 files the optional blocks after `U` are recognised by their size,
in Gadget-2's output order (RHO, HSML, POT, ACCE, ENDT, TSTP). When every
particle is gas this is ambiguous, and blocks are assigned in that order.
