// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (forcetree.c: NEAREST; ngb.c: NGB_PERIODIC_X), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.numeric;

/** Periodic boundaries. */
public final class Periodic {

    private Periodic() {
    }

    /**
     * {@code NEAREST}: maps a coordinate difference to the nearest periodic image. A single shift by {@code box},
     * so {@code |d|} must not exceed {@code box + half}.
     *
     * @param half half of {@code box}
     */
    public static double nearest(double d, double box, double half) {
        return d > half ? d - box : d < -half ? d + box : d;
    }
}
