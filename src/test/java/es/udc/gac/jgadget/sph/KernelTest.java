// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (density.c: density_evaluate kernel), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.sph;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

class KernelTest {

    private static final double K1 = 2.546479089470;
    private static final double K2 = 15.278874536822;
    private static final double K3 = 45.836623610466;
    private static final double K4 = 30.557749073644;
    private static final double K5 = 5.092958178941;
    private static final double K6 = -15.278874536822;

    @Test
    void splineValuesAtKnownPoints() {
        double u = 0.25;
        assertEquals(K1 + K2 * (u - 1) * u * u, Kernel.wk(u, 1.0), 1e-15);
        assertEquals(u * (K3 * u - K4), Kernel.dwk(u, 1.0), 1e-15);
        u = 0.75;
        assertEquals(K5 * 0.25 * 0.25 * 0.25, Kernel.wk(u, 1.0), 1e-15);
        assertEquals(K6 * 0.25 * 0.25, Kernel.dwk(u, 1.0), 1e-15);
        assertEquals(8.0 * Kernel.wk(0.25, 1.0), Kernel.wk(0.25, 8.0), 1e-14);
        assertEquals(16.0 * Kernel.dwk(0.75, 1.0), Kernel.dwk(0.75, 16.0), 1e-13);
    }

    @Test
    void branchesAgreeAtHalfAndVanishAtOne() {
        // The 12-digit literal constants of allvars.h make the branches differ by ~4e-13 at u = 0.5.
        double below = Math.nextDown(0.5);
        assertEquals(Kernel.wk(0.5, 1.0), Kernel.wk(below, 1.0), 1e-11);
        assertEquals(Kernel.dwk(0.5, 1.0), Kernel.dwk(below, 1.0), 1e-11);
        assertEquals(0.0, Kernel.wk(1.0, 3.0));
        assertEquals(0.0, Kernel.dwk(1.0, 3.0), 0.0);
        assertEquals(Kernel.KERNEL_COEFF_1, K1);
        assertEquals(Kernel.NORM_COEFF, 4.188790204786);
        assertEquals(3, Kernel.NUMDIMS);
    }
}
