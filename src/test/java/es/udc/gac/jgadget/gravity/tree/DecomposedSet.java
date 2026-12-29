// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.gravity.tree;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.domain.DomainDecomposition;
import es.udc.gac.jgadget.domain.TestDistributions;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.particles.Particles;
import java.util.Arrays;

/**
 * A particle subset decomposed over the ranks of a communicator, with this rank's tree built
 * below its top level and the pseudo particles synchronised: the state {@code gravity_tree} starts
 * from. Shared by the distributed walk tests.
 */
public record DecomposedSet(Particles p, TopLevel top, Octree tree) {

    /** {@code TreeAllocFactor} of the tests. */
    public static final double ALLOC_FACTOR = 1.5;

    /**
     * Global indices of the {@code n} particles of {@code all} with the smallest IDs, in file
     * order.
     */
    public static int[] firstIds(Particles all, int n) {
        int[] ids = Arrays.copyOf(all.id(), all.count());
        Arrays.sort(ids);
        int limit = ids[n - 1];
        int[] out = new int[n];
        int k = 0;
        for (int i = 0; i < all.count(); i++) {
            if (all.id()[i] <= limit) {
                out[k++] = i;
            }
        }
        if (k != n) {
            throw new IllegalStateException("IDs are not unique");
        }
        return out;
    }

    /**
     * Splits {@code idx} into contiguous chunks over the ranks of {@code c} (the first
     * {@code n % np} ranks get one more), decomposes the set collectively, builds this rank's
     * tree and exchanges the top-leaf moments. Collective.
     */
    public static DecomposedSet build(Communicator c, Parameters params, Softening softening, Particles all,
            int[] idx) {
        int np = c.size();
        int n = idx.length;
        int lo = 0;
        for (int q = 0; q < c.rank(); q++) {
            lo += n / np + (q < n % np ? 1 : 0);
        }
        int cnt = n / np + (c.rank() < n % np ? 1 : 0);
        Particles p = TestDistributions.subset(all, Arrays.copyOfRange(idx, lo, lo + cnt),
                Particles.maxPart(1.5, n, np));
        DomainDecomposition d = new DomainDecomposition(c, params, n);
        d.decompose(p);
        TopLevel top = TopLevel.of(d.extent(), d.topTree(), d.split(), c.rank());
        Octree t = Octree.build(p, softening, p.count(), ALLOC_FACTOR, top);
        new TreeSync(c, t, top, softening).updatePseudoParticles();
        return new DecomposedSet(p, top, t);
    }
}
