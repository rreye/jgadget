// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (peano.c: peano_hilbert_order), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.domain;

import es.udc.gac.jgadget.particles.Particles;

/**
 * In-memory Peano-Hilbert reordering of the particle store, a port of Gadget-2's
 * {@code peano_hilbert_order} / {@code reorder_particles}.
 *
 * <p>Ordering rule: particles end up sorted by the total order (key, previous index). Gadget-2
 * sorts with an unstable {@code qsort}, so ties are undefined there; this port makes them
 * deterministic: equal keys keep their previous relative order (stable sort). The particles are
 * moved one field at a time with a copy, not along the cycles of the permutation as in C.
 */
public final class PeanoOrder {

    private PeanoOrder() {}

    /**
     * Reorders the first {@code n} particles by ascending key (ties by previous index) and permutes
     * {@code keys} identically, so that on return keys are sorted within each block and aligned with
     * {@code p}. With gas present the gas block {@code [0, gasCount)} and the rest
     * {@code [gasCount, n)} are sorted separately, as in peano.c, so gas particles stay in the gas
     * block; {@link Particles#permute} moves the SphP data together with the particle.
     *
     * @throws IllegalArgumentException if {@code n} is outside {@code [0, p.count()]} or exceeds
     *     {@code keys.length}, or if gas is present and {@code n != p.count()}
     */
    public static void reorder(Particles p, int n, long[] keys) {
        if (n < 0 || n > p.count() || n > keys.length) {
            throw new IllegalArgumentException("invalid particle count " + n);
        }
        int gas = p.gasCount();
        if (gas > 0 && n != p.count()) {
            throw new IllegalArgumentException("with gas present n must equal p.count(): n=" + n);
        }
        reorderRange(p, 0, Math.min(gas, n), keys);
        reorderRange(p, Math.min(gas, n), n, keys);
    }

    /** Sorts the half-open block {@code [lo, hi)} in place (stable) and keeps {@code keys} aligned. */
    private static void reorderRange(Particles p, int lo, int hi, long[] keys) {
        int m = hi - lo;
        if (m < 2) {
            return;
        }
        // order[k] = previous (absolute) index of the particle that must end up at lo + k.
        int[] order = sortedIndices(keys, lo, m);
        p.permute(lo, order);
        long[] sorted = new long[m];
        for (int k = 0; k < m; k++) {
            sorted[k] = keys[order[k]];
        }
        System.arraycopy(sorted, 0, keys, lo, m);
    }

    /** Stable bottom-up merge sort of indices 0..n-1 by key; one scratch allocation. */
    private static int[] sortedIndices(long[] keys, int base, int n) {
        int[] a = new int[n];
        int[] b = new int[n];
        for (int i = 0; i < n; i++) {
            a[i] = base + i;
        }
        for (int width = 1; width < n; width <<= 1) {
            for (int lo = 0; lo < n; lo += 2 * width) {
                int mid = Math.min(lo + width, n);
                int hi = Math.min(lo + 2 * width, n);
                int l = lo;
                int r = mid;
                int o = lo;
                while (l < mid && r < hi) {
                    // Take from the left run on ties: stability, i.e. (key, previous index).
                    b[o++] = keys[a[r]] < keys[a[l]] ? a[r++] : a[l++];
                }
                while (l < mid) {
                    b[o++] = a[l++];
                }
                while (r < hi) {
                    b[o++] = a[r++];
                }
            }
            int[] t = a;
            a = b;
            b = t;
        }
        return a;
    }
}
