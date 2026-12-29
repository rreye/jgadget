# Notice

jgadget is a Java implementation of the cosmological N-body/SPH code
**Gadget-2**, written from scratch after the original C code.

- Gadget-2 is Copyright (c) 2005 Volker Springel, Max-Planck-Institute for
  Astrophysics, and is distributed under the GNU General Public License,
  version 2 or (at your option) any later version.
- jgadget is a derivative work of Gadget-2 (its algorithms and code
  structure are ported to Java) and is distributed under the GNU General
  Public License, version 3 or later. See `LICENSE`.

Source files that port Gadget-2 logic say so in their header.

These data files come from the Gadget-2.0.7 distribution, which is under the
GNU General Public License, version 2 or later:

- the initial conditions in `src/test/resources/ics` and the parameter files in
  `src/test/resources/params`, unmodified;
- the parameter files `examples/*.param`, modified (the first line of each one
  says what was changed), and the list of output times
  `examples/outputs_lcdm_gas.txt`, unmodified.

`numeric/QagIntegrator.java` is derived from the GNU Scientific Library 2.8
(`integration/qag.c` and related files), Copyright (C) 1996-2000, 2007 Brian
Gough, GNU General Public License, version 3 or later.

The data layout and the transposition of `fft/Rfftw3dMpi.java`,
`fft/SlabLayout.java` and `fft/SlabTranspose.java` follow FFTW 2.1.5, Copyright
(c) 1997-1999, 2003 Massachusetts Institute of Technology, GNU General Public
License, version 2 or later.

`gravity/pm/Erfc.java` is a port of `erfc` from fdlibm (`s_erf.c`), which is
distributed under the following notice:

    ====================================================
    Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.

    Developed at SunSoft, a Sun Microsystems, Inc. business.
    Permission to use, copy, modify, and distribute this
    software is freely granted, provided that this notice
    is preserved.
    ====================================================
