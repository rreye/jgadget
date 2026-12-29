// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (pm_nonperiodic.c: pm_init_regionsize; restart.c), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity.pm;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.ReduceOp;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.restart.StateIo;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;

/**
 * Placement of the non-periodic (isolated) PM mesh, computed from the bounding box of all
 * particles ({@code pm_init_regionsize} of pm_nonperiodic.c, with {@code PLACEHIGHRESREGION}
 * off, so only the coarse mesh exists). The actual FFT mesh is twice as large per dimension as
 * the PM grid; the region keeps a zero-padding and finite-differencing buffer around the
 * occupied part.
 *
 * <p>Throughout this class {@code grid} is the FFT mesh size {@code GRID = 2 * PMGRID} of
 * pm_nonperiodic.c (cells per dimension of the zero-padded mesh), never {@code PMGRID} itself.
 *
 * <p>Instances are immutable; the array accessors return copies.
 */
public final class PmRegion {

    /** Gaussian split scale in units of the mesh cell ({@code ASMTH} in pm_nonperiodic.c). */
    public static final double ASMTH = 1.25;

    /** Cut-off radius in units of {@link #ASMTH} ({@code RCUT} in pm_nonperiodic.c). */
    public static final double RCUT = 4.5;

    private final int grid;
    private final double meshInner;
    private final double totalMeshSize;
    private final double[] xmintot;
    private final double[] xmaxtot;
    private final double[] corner;
    private final double[] upperCorner;
    private final double asmth;
    private final double rcut;

    private PmRegion(int grid, double meshInner, double totalMeshSize, double[] xmintot, double[] xmaxtot,
            double[] corner, double[] upperCorner, double asmth, double rcut) {
        this.grid = grid;
        this.meshInner = meshInner;
        this.totalMeshSize = totalMeshSize;
        this.xmintot = xmintot;
        this.xmaxtot = xmaxtot;
        this.corner = corner;
        this.upperCorner = upperCorner;
        this.asmth = asmth;
        this.rcut = rcut;
    }

    /**
     * Computes the region. Collective: every rank must call it with the same {@code grid} and
     * {@code enlargeRegion}, and every rank gets bit-identical values.
     *
     * @param c             communicator of all ranks
     * @param p             local particles (only {@code pos()} and {@code count()} are read)
     * @param grid          FFT mesh size per dimension, {@code GRID = 2 * PMGRID} (not {@code PMGRID}), larger than 10
     * @param enlargeRegion {@code ENLARGEREGION} factor on the extent of the particle region, or 0 when absent
     * @throws IllegalStateException on every rank when the particles have no positive extent
     *                               (no particles at all, a single one, or all at the same point)
     */
    public static PmRegion init(Communicator c, Particles p, int grid, double enlargeRegion) {
        double[] xmin = {1.0e36, 1.0e36, 1.0e36};
        double[] xmax = {-1.0e36, -1.0e36, -1.0e36};
        double[] pos = p.pos();
        int n = p.count();

        for (int i = 0; i < n; i++) {
            for (int j = 0; j < 3; j++) {
                double x = pos[3 * i + j];
                if (x > xmax[j]) {
                    xmax[j] = x;
                }
                if (x < xmin[j]) {
                    xmin[j] = x;
                }
            }
        }

        double[] xmintot = new double[3];
        double[] xmaxtot = new double[3];
        c.allreduce(xmin, xmintot, 3, ReduceOp.MIN);
        c.allreduce(xmax, xmaxtot, 3, ReduceOp.MAX);

        double totalMeshSize = xmaxtot[0] - xmintot[0];
        totalMeshSize = Math.max(totalMeshSize, xmaxtot[1] - xmintot[1]);
        totalMeshSize = Math.max(totalMeshSize, xmaxtot[2] - xmintot[2]);
        // The reduced values are identical on every rank, so every rank takes this decision together.
        if (!(totalMeshSize > 0)) {
            throw new IllegalStateException("Cannot place the isolated PM mesh: the particles have no extent"
                    + " (extent " + Parameters.formatG(totalMeshSize) + "); at least two distinct positions are needed");
        }
        if (enlargeRegion != 0) {
            totalMeshSize *= enlargeRegion;
        }

        /* symmetrize the box onto the center */
        for (int i = 0; i < 3; i++) {
            xmintot[i] = (xmintot[i] + xmaxtot[i]) / 2 - totalMeshSize / 2;
            xmaxtot[i] = xmintot[i] + totalMeshSize;
        }

        /* this will produce enough room for zero-padding and buffer region to
           allow finite differencing of the potential  */
        double meshInner = totalMeshSize;
        totalMeshSize *= 2.001 * (grid) / ((double) (grid - 2 - 8));

        /* move lower left corner by two cells to allow finite differencing of the potential by a 4-point function */
        double[] corner = new double[3];
        double[] upperCorner = new double[3];
        for (int i = 0; i < 3; i++) {
            corner[i] = xmintot[i] - 2.0005 * totalMeshSize / grid;
            upperCorner[i] = corner[i] + (grid / 2 - 1) * (totalMeshSize / grid);
        }

        double asmth = ASMTH * totalMeshSize / grid;
        double rcut = RCUT * asmth;

        return new PmRegion(grid, meshInner, totalMeshSize, xmintot, xmaxtot, corner, upperCorner, asmth, rcut);
    }

    /** Writes the region ({@code All.TotalMeshSize[0]}, {@code All.Corner[0]}, ..., {@code All.Rcut[0]}). Local. */
    public void writeState(DataOutput out) throws IOException {
        out.writeInt(grid);
        StateIo.writeDoubles(out, new double[] {meshInner, totalMeshSize, asmth, rcut}, 4);
        for (double[] a : new double[][] {xmintot, xmaxtot, corner, upperCorner}) {
            StateIo.writeDoubles(out, a, 3);
        }
    }

    /** Reads what {@link #writeState} wrote. Local. */
    public static PmRegion readState(DataInput in) throws IOException {
        int grid = in.readInt();
        double[] s = new double[4];
        StateIo.readDoubles(in, s, 4);
        double[][] v = new double[4][3];
        for (double[] a : v) {
            StateIo.readDoubles(in, a, 3);
        }
        return new PmRegion(grid, s[0], s[1], v[0], v[1], v[2], v[3], s[2], s[3]);
    }

    /** {@code All.TotalMeshSize[0]}: side length of the FFT mesh region ({@code grid} cells), including zero-padding and buffer. */
    public double totalMeshSize() {
        return totalMeshSize;
    }

    /** {@code All.Xmintot[0]}: lower corner of the (enlarged, symmetrized) particle region. */
    public double[] xmintot() {
        return xmintot.clone();
    }

    /** {@code All.Xmaxtot[0]}: upper corner of the (enlarged, symmetrized) particle region. */
    public double[] xmaxtot() {
        return xmaxtot.clone();
    }

    /** {@code All.Corner[0]}: lower corner of the mesh, two cells below {@link #xmintot()}. */
    public double[] corner() {
        return corner.clone();
    }

    /** {@code All.UpperCorner[0]}: upper end of the mesh part that holds the particles. */
    public double[] upperCorner() {
        return upperCorner.clone();
    }

    /** {@code All.Asmth[0]}: Gaussian split scale. */
    public double asmth() {
        return asmth;
    }

    /** {@code All.Rcut[0]}: cut-off radius of the short-range force. */
    public double rcut() {
        return rcut;
    }

    /** The FFT mesh size per dimension, {@code GRID = 2 * PMGRID} (not {@code PMGRID}). */
    public int grid() {
        return grid;
    }

    /** The text that Gadget-2 prints on task 0 for the coarse mesh, newlines included. */
    public String describe() {
        return "\nAllowed region for isolated PM mesh (coarse):\n"
                + "(" + g(xmintot[0]) + "|" + g(xmintot[1]) + "|" + g(xmintot[2]) + ")  -> ("
                + g(xmaxtot[0]) + "|" + g(xmaxtot[1]) + "|" + g(xmaxtot[2]) + ")   ext=" + g(meshInner)
                + "  totmeshsize=" + g(totalMeshSize) + "  meshsize=" + g(totalMeshSize / grid) + "\n\n";
    }

    private static String g(double x) {
        return Parameters.formatG(x);
    }
}
