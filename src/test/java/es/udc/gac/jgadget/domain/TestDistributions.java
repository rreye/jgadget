// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.domain;

import es.udc.gac.jgadget.io.LoadedIcs;
import es.udc.gac.jgadget.particles.Particles;
import java.util.Arrays;

/** Initial particle distributions over ranks shared by the domain tests. */
public final class TestDistributions {

    private TestDistributions() {}

    /**
     * Gadget-2 read_ic distribution: per type, n/np particles plus one more on the first n%np ranks,
     * contiguous in file order; the types are concatenated in type order within a rank.
     *
     * @return the global (file-order) indices held by rank {@code r} out of {@code np}
     * @throws IllegalStateException if the IC particles are not grouped by type in file order
     */
    public static int[] cStyle(LoadedIcs ics, int r, int np) {
        byte[] type = ics.particles().type();
        int n = ics.particles().count();
        int[] out = new int[n];
        int k = 0;
        int typeStart = 0;
        for (int t = 0; t < 6; t++) {
            int nt = ics.header().npart[t];
            for (int i = typeStart; i < typeStart + nt; i++) {
                if (type[i] != t) {
                    throw new IllegalStateException("particles are not grouped by type in file order");
                }
            }
            int lo = typeStart;
            for (int q = 0; q < r; q++) {
                lo += nt / np + (q < nt % np ? 1 : 0);
            }
            int cnt = nt / np + (r < nt % np ? 1 : 0);
            for (int i = lo; i < lo + cnt; i++) {
                out[k++] = i;
            }
            typeStart += nt;
        }
        if (typeStart != n) {
            throw new IllegalStateException("header counts " + typeStart + " != particles " + n);
        }
        return Arrays.copyOf(out, k);
    }

    /**
     * Copies the particles at the global indices {@code idx} of {@code src} (no gas) into a new store of the given
     * capacity: positions, velocities, masses, IDs and types. The rest is set as {@code Simulation} does before the
     * first decomposition: {@code gravCost = 1}, {@code tiBegStep = tiEndStep = 0}, zero accelerations.
     */
    public static Particles subset(Particles src, int[] idx, int capacity) {
        Particles p = Particles.allocate(capacity, 0);
        p.setCounts(idx.length, 0);
        for (int i = 0; i < idx.length; i++) {
            int g = idx[i];
            System.arraycopy(src.pos(), 3 * g, p.pos(), 3 * i, 3);
            System.arraycopy(src.vel(), 3 * g, p.vel(), 3 * i, 3);
            p.mass()[i] = src.mass()[g];
            p.id()[i] = src.id()[g];
            p.type()[i] = src.type()[g];
            p.gravCost()[i] = 1;
            p.tiBegStep()[i] = 0;
            p.tiEndStep()[i] = 0;
        }
        return p;
    }

    /**
     * Gas variant of {@link #subset}: the particles of {@code idx} with type 0 must come first (as
     * {@link #cStyle} returns them); they become the gas block {@code [0, nGas)} of a store with the given gas
     * capacity, and their {@code entropy} is copied from {@code src} (the other SPH fields stay zero).
     *
     * @throws IllegalStateException if a gas particle follows a non-gas one in {@code idx}
     */
    public static Particles subsetWithGas(Particles src, int[] idx, int capacity, int sphCapacity) {
        int nGas = 0;
        while (nGas < idx.length && src.type()[idx[nGas]] == 0) {
            nGas++;
        }
        for (int i = nGas; i < idx.length; i++) {
            if (src.type()[idx[i]] == 0) {
                throw new IllegalStateException("gas particle after non-gas at position " + i);
            }
        }
        Particles p = Particles.allocate(capacity, sphCapacity);
        p.setCounts(idx.length, nGas);
        for (int i = 0; i < idx.length; i++) {
            int g = idx[i];
            System.arraycopy(src.pos(), 3 * g, p.pos(), 3 * i, 3);
            System.arraycopy(src.vel(), 3 * g, p.vel(), 3 * i, 3);
            p.mass()[i] = src.mass()[g];
            p.id()[i] = src.id()[g];
            p.type()[i] = src.type()[g];
            p.gravCost()[i] = 1;
            p.tiBegStep()[i] = 0;
            p.tiEndStep()[i] = 0;
            if (i < nGas) {
                p.entropy()[i] = src.entropy()[g];
            }
        }
        return p;
    }
}
