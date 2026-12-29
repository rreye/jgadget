// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (domain.c: domain_findExtent; restart.c), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.domain;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.ReduceOp;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.restart.StateIo;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;

/**
 * Global extent of the particle distribution (a cube slightly larger than the bounding box) and the
 * Peano-Hilbert keys of particles inside it.
 */
public final class DomainExtent {

    private final double len;
    private final double fac;
    private final double[] center;
    private final double[] corner;

    private DomainExtent(double len, double fac, double[] center, double[] corner) {
        this.len = len;
        this.fac = fac;
        this.center = center;
        this.corner = corner;
    }

    /**
     * Finds the global extent with two allreduces (MIN and MAX of three doubles). Collective.
     *
     * <p>A rank without particles contributes {@code +/-Double.MAX_VALUE} as neutral elements (Gadget-2
     * uses 1.0e60). Either choice leaves the result unchanged as long as some rank holds a particle.
     */
    public static DomainExtent find(Communicator c, Particles p) {
        double[] xmin = {Double.MAX_VALUE, Double.MAX_VALUE, Double.MAX_VALUE};
        double[] xmax = {-Double.MAX_VALUE, -Double.MAX_VALUE, -Double.MAX_VALUE};
        double[] pos = p.pos();
        int n = p.count();
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < 3; j++) {
                double v = pos[3 * i + j];
                if (xmin[j] > v) {
                    xmin[j] = v;
                }
                if (xmax[j] < v) {
                    xmax[j] = v;
                }
            }
        }
        double[] xminGlob = new double[3];
        double[] xmaxGlob = new double[3];
        c.allreduce(xmin, xminGlob, 3, ReduceOp.MIN);
        c.allreduce(xmax, xmaxGlob, 3, ReduceOp.MAX);

        double len = 0;
        for (int j = 0; j < 3; j++) {
            if (xmaxGlob[j] - xminGlob[j] > len) {
                len = xmaxGlob[j] - xminGlob[j];
            }
        }
        len *= 1.001;

        double[] center = new double[3];
        double[] corner = new double[3];
        for (int j = 0; j < 3; j++) {
            center[j] = 0.5 * (xminGlob[j] + xmaxGlob[j]);
            corner[j] = 0.5 * (xminGlob[j] + xmaxGlob[j]) - 0.5 * len;
        }
        double fac = 1.0 / len * (double) (1L << PeanoKey.BITS);
        return new DomainExtent(len, fac, center, corner);
    }

    /** Writes {@code DomainLen}, {@code DomainFac}, {@code DomainCenter} and {@code DomainCorner}. */
    void writeState(DataOutput out) throws IOException {
        StateIo.writeDoubles(out, new double[] {len, fac}, 2);
        StateIo.writeDoubles(out, center, 3);
        StateIo.writeDoubles(out, corner, 3);
    }

    /** Reads what {@link #writeState} wrote. */
    static DomainExtent readState(DataInput in) throws IOException {
        double[] lenFac = new double[2];
        double[] center = new double[3];
        double[] corner = new double[3];
        StateIo.readDoubles(in, lenFac, 2);
        StateIo.readDoubles(in, center, 3);
        StateIo.readDoubles(in, corner, 3);
        return new DomainExtent(lenFac[0], lenFac[1], center, corner);
    }

    /** Side of the cubic domain. */
    public double len() {
        return len;
    }

    /** Scale from coordinates to integer cells, 2^BITS / len. */
    public double fac() {
        return fac;
    }

    /** Center of the bounding box (copy). */
    public double[] center() {
        return center.clone();
    }

    /** Lower corner of the cubic domain (copy). */
    public double[] corner() {
        return corner.clone();
    }

    /** Key of particle {@code i} of the interleaved position array {@code pos} (3*i+k). */
    public long keyOf(double[] pos, int i) {
        // (int) truncates toward zero, like the implicit double-to-int conversion in C.
        return PeanoKey.key(
                (int) ((pos[3 * i] - corner[0]) * fac),
                (int) ((pos[3 * i + 1] - corner[1]) * fac),
                (int) ((pos[3 * i + 2] - corner[2]) * fac),
                PeanoKey.BITS);
    }

    /** Writes the keys of the first {@code n} particles of {@code p} into {@code out}. */
    public void keys(Particles p, int n, long[] out) {
        double[] pos = p.pos();
        for (int i = 0; i < n; i++) {
            out[i] = keyOf(pos, i);
        }
    }
}
