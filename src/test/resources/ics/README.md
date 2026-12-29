Initial-condition files copied unmodified from the Gadget-2.0.7 distribution (`ICs/`),
which is free software under the GNU GPL (v2 or later),
https://wwwmpa.mpa-garching.mpg.de/gadget/.

- `gassphere_{little,big}endian.dat`: 1472 gas particles; header has `npartTotal = 0`, `num_files = 0`.
- `galaxy_littleendian.dat`: 40000 halo + 20000 disk particles, masses from the header table.
- `lcdm_gas_littleendian.dat`: 32768 gas + 32768 halo particles, cosmological, `BoxSize = 0` in the header.

All are format 1 (`ICFormat 1`). The 8 MB `cluster` ICs are not included.
