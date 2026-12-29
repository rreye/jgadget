// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (allvars.h: KERNEL_COEFF_*; density.c: density_evaluate), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.sph;

/** Cubic spline SPH kernel of Gadget-2 in three dimensions, with the literal decimal constants of allvars.h. */
public final class Kernel {

    /** Number of space dimensions ({@code NUMDIMS}). */
    public static final int NUMDIMS = 3;
    /** {@code KERNEL_COEFF_1}. */
    public static final double KERNEL_COEFF_1 = 2.546479089470;
    /** {@code KERNEL_COEFF_2}. */
    public static final double KERNEL_COEFF_2 = 15.278874536822;
    /** {@code KERNEL_COEFF_3}. */
    public static final double KERNEL_COEFF_3 = 45.836623610466;
    /** {@code KERNEL_COEFF_4}. */
    public static final double KERNEL_COEFF_4 = 30.557749073644;
    /** {@code KERNEL_COEFF_5}. */
    public static final double KERNEL_COEFF_5 = 5.092958178941;
    /** {@code KERNEL_COEFF_6}. */
    public static final double KERNEL_COEFF_6 = -15.278874536822;
    /** {@code NORM_COEFF}. */
    public static final double NORM_COEFF = 4.188790204786;

    private Kernel() {
    }

    /** Kernel value {@code W(u)} with {@code u = r/h} and {@code hinv3 = 1/h^3}. */
    public static double wk(double u, double hinv3) {
        if (u < 0.5) {
            return hinv3 * (KERNEL_COEFF_1 + KERNEL_COEFF_2 * (u - 1) * u * u);
        }
        return hinv3 * KERNEL_COEFF_5 * (1.0 - u) * (1.0 - u) * (1.0 - u);
    }

    /** Kernel derivative {@code dW/du} with {@code hinv4 = 1/h^4}. */
    public static double dwk(double u, double hinv4) {
        if (u < 0.5) {
            return hinv4 * u * (KERNEL_COEFF_3 * u - KERNEL_COEFF_4);
        }
        return hinv4 * KERNEL_COEFF_6 * (1.0 - u) * (1.0 - u);
    }
}
