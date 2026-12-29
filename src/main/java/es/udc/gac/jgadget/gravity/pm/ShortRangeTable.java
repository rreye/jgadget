// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (forcetree.c: force_treeallocate), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity.pm;

/**
 * The short-range force correction table of the TreePM tree walk: the factor by which the
 * Newtonian force of a node or particle is multiplied at distance {@code r}, tabulated against
 * {@code u = r / (2 rs)} over {@code [0, 3)} in {@link #NTAB} bins evaluated at their centres
 * (forcetree.c, {@code force_treeallocate}). The values are stored as {@code float}, as in
 * Gadget-2.
 */
public final class ShortRangeTable {

    /** Number of table entries ({@code NTAB} in forcetree.c). */
    public static final int NTAB = 1000;

    private ShortRangeTable() {
    }

    /**
     * Builds the table {@code erfc(u) + 2 u / sqrt(pi) exp(-u^2)} with {@code u = 3/NTAB (i + 0.5)}.
     *
     * @return a new array of {@link #NTAB} entries on every call
     */
    public static float[] force() {
        float[] table = new float[NTAB];
        for (int i = 0; i < NTAB; i++) {
            double u = 3.0 / NTAB * (i + 0.5);
            table[i] = (float) (Erfc.erfc(u) + 2.0 * u / Math.sqrt(Math.PI) * StrictMath.exp(-u * u));
        }
        return table;
    }
}
