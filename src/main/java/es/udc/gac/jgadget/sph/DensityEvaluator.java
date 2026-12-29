// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (density.c: density_evaluate), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.sph;

import es.udc.gac.jgadget.gravity.tree.Octree;
import es.udc.gac.jgadget.numeric.Periodic;
import es.udc.gac.jgadget.particles.Particles;

/**
 * SPH density sums of Gadget-2 ({@code density_evaluate}) for one target point: density, velocity divergence
 * and curl, the {@code dhsml} accumulator and the weighted neighbour number, summed over the neighbours found
 * by the tree in tree-walk order. Not thread safe (the neighbour list is shared scratch); allocation free.
 */
public final class DensityEvaluator {

    /** The accumulated sums; owned by the caller and overwritten by every {@link #evaluate} call. */
    public static final class Sums {
        public double rho;
        public double div;
        public double rot0;
        public double rot1;
        public double rot2;
        public double dhsml;
        public double ngb;
    }

    private final Octree tree;
    private final Particles particles;
    private final NeighbourSearch ngb;
    private final double boxSize;
    private final double boxHalf;
    private final int[] start = new int[1];

    public DensityEvaluator(Octree tree, Particles p, NeighbourSearch ngb) {
        this(tree, p, ngb, 0);
    }

    /** @param periodicBox side of the periodic box, 0 if not periodic */
    public DensityEvaluator(Octree tree, Particles p, NeighbourSearch ngb, double periodicBox) {
        this.tree = tree;
        this.particles = p;
        this.ngb = ngb;
        this.boxSize = periodicBox;
        this.boxHalf = 0.5 * periodicBox;
    }

    /**
     * Evaluates the sums at {@code (px,py,pz)} with velocity {@code (vx,vy,vz)} and smoothing length
     * {@code h}.
     *
     * @param exportFlag per-rank flags set for the pseudo particles reached; null for imported targets
     */
    public void evaluate(double px, double py, double pz, double vx, double vy, double vz, double h,
            boolean[] exportFlag, Sums out) {
        final double[] pos = particles.pos();
        final double[] mass = particles.mass();
        final double[] velPred = particles.velPred();
        final int[] list = ngb.list();

        final double h2 = h * h;
        final double hinv = 1.0 / h;
        final double hinv3 = hinv * hinv * hinv;
        final double hinv4 = hinv3 * hinv;

        double rho = 0;
        double divv = 0;
        double rot0 = 0;
        double rot1 = 0;
        double rot2 = 0;
        double weightedNumngb = 0;
        double dhsmlrho = 0;

        start[0] = tree.rootNode();
        do {
            final int numngbInbox = ngb.findVariable(px, py, pz, h, start, exportFlag);
            for (int n = 0; n < numngbInbox; n++) {
                final int j = list[n];
                double dx = px - pos[3 * j];
                double dy = py - pos[3 * j + 1];
                double dz = pz - pos[3 * j + 2];
                if (boxSize > 0) { // closest image in the periodic box
                    dx = Periodic.nearest(dx, boxSize, boxHalf);
                    dy = Periodic.nearest(dy, boxSize, boxHalf);
                    dz = Periodic.nearest(dz, boxSize, boxHalf);
                }
                final double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 < h2) {
                    final double r = Math.sqrt(r2);
                    final double u = r * hinv;
                    final double wk = Kernel.wk(u, hinv3);
                    final double dwk = Kernel.dwk(u, hinv4);
                    final double massJ = mass[j];

                    rho += massJ * wk;
                    weightedNumngb += Kernel.NORM_COEFF * wk / hinv3;
                    dhsmlrho += -massJ * (Kernel.NUMDIMS * hinv * wk + u * dwk);

                    if (r > 0) {
                        final double fac = massJ * dwk / r;
                        final double dvx = vx - velPred[3 * j];
                        final double dvy = vy - velPred[3 * j + 1];
                        final double dvz = vz - velPred[3 * j + 2];
                        divv -= fac * (dx * dvx + dy * dvy + dz * dvz);
                        rot0 += fac * (dz * dvy - dy * dvz);
                        rot1 += fac * (dx * dvz - dz * dvx);
                        rot2 += fac * (dy * dvx - dx * dvy);
                    }
                }
            }
        } while (start[0] >= 0);

        out.rho = rho;
        out.div = divv;
        out.rot0 = rot0;
        out.rot1 = rot1;
        out.rot2 = rot2;
        out.dhsml = dhsmlrho;
        out.ngb = weightedNumngb;
    }
}
