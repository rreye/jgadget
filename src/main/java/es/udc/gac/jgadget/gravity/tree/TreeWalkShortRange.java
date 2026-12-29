// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (forcetree.c: force_treeevaluate_shortrange), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity.tree;

import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.gravity.pm.ShortRangeTable;
import es.udc.gac.jgadget.numeric.Periodic;
import es.udc.gac.jgadget.particles.Particles;

/**
 * Short-range tree walk of the TreePM algorithm:
 * {@code force_treeevaluate_shortrange} of Gadget-2, compiled with {@code UNEQUALSOFTENINGS} and
 * without {@code ADAPTIVE_GRAVSOFT_FORGAS} or {@code PLACEHIGHRESREGION}. Same contract as
 * {@link TreeWalk} (G-free acceleration, cost = number of interactions, export through pseudo
 * particles in mode 0, top-node skipping in mode 1), with two differences:
 *
 * <ul>
 *   <li>A node whose centre of mass is farther than {@code rcut} is discarded with its subtree
 *       when its cube lies entirely beyond {@code rcut + 0.5 len} along some axis. This test
 *       comes before the opening criterion; single particles are never discarded this way.
 *   <li>The Newtonian (spline-softened) force factor is multiplied by the short-range table at
 *       {@code tabindex = (int) (asmthfac * r)}, {@code asmthfac = 0.5 / asmth * (NTAB / 3.0)};
 *       an interaction with {@code tabindex >= NTAB} adds nothing and is not counted.
 * </ul>
 *
 * <p>{@code asmth} and {@code rcut} ({@code All.Asmth[0]}, {@code All.Rcut[0]}) are set with
 * {@link #setSplit} and read at the start of each evaluation; an evaluation before the first
 * {@link #setSplit} throws {@link IllegalStateException} (it would otherwise be silently
 * Newtonian). With
 * {@code setSplit(1e30, 1e30)} and {@code table[0] == 1.0f} nothing is pruned, every index is 0
 * and, without periodic boundaries, the result is bit for bit that of {@link TreeWalk}.
 *
 * <p>With {@code PeriodicBoundariesOn == 1} (Gadget-2's {@code PERIODIC}) the separations to
 * particles and nodes, and the distances of the cube test, are those of the nearest image in a box
 * of side {@code BoxSize}. The "inside the cell" test of the relative criterion is not wrapped, as
 * in the C code.
 *
 * <p>The walk only reads the tree, the particles and the table; it does not allocate.
 */
public final class TreeWalkShortRange implements ForceWalk {

    private static final int NTAB = ShortRangeTable.NTAB;

    private final Octree tree;
    private final Particles particles;
    private final Softening softening;
    private final double errTolTheta;
    private final double errTolForceAcc;
    private final double g;
    private final float[] table;
    private final double periodicBox; // 0 if not periodic
    private double asmth = Double.NaN;
    private double rcut = Double.NaN;

    /**
     * @param g gravitational constant in internal units ({@code All.G}); kept for symmetry with
     *     {@link TreeWalk}, the walk itself is G-free
     * @param table the short-range force table ({@code shortrange_table}) of {@code NTAB} entries,
     *     see {@link ShortRangeTable#force()}
     */
    public TreeWalkShortRange(Octree tree, Particles particles, Softening softening, Parameters params,
            double g, float[] table) {
        if (table.length != NTAB) {
            throw new IllegalArgumentException("short-range table must have " + NTAB + " entries: "
                    + table.length);
        }
        this.tree = tree;
        this.particles = particles;
        this.softening = softening;
        this.errTolTheta = params.getDouble(Param.ErrTolTheta);
        this.errTolForceAcc = params.getDouble(Param.ErrTolForceAcc);
        this.g = g;
        this.table = table;
        this.periodicBox = params.periodicBox();
    }

    /** Gravitational constant given to the constructor. */
    public double g() {
        return g;
    }

    /**
     * Sets the force split scale and the cut-off radius ({@code All.Asmth[0]},
     * {@code All.Rcut[0]}) used by the following evaluations.
     */
    public void setSplit(double asmth, double rcut) {
        this.asmth = asmth;
        this.rcut = rcut;
    }

    /**
     * Mode 0 of {@code force_treeevaluate_shortrange}: the G-free short-range acceleration on
     * local particle {@code target}. Reaching a pseudo particle sets {@code exportFlag[task]} for
     * the rank owning that top leaf ({@code Exportflag[DomainTask[...]]}).
     *
     * @throws RankLocalException for a node with mass but no softening type (C's
     *     {@code endrun(987)}), or for a pseudo particle when {@code exportFlag} is {@code null}
     * @throws IllegalStateException if {@link #setSplit} has not been called
     */
    @Override
    public double evaluateLocal(int target, double[] accOut, boolean useBarnesHut, boolean[] exportFlag) {
        final double[] pos = particles.pos();
        return walk(false, pos[3 * target], pos[3 * target + 1], pos[3 * target + 2],
                particles.type()[target], particles.oldAcc()[target], accOut, useBarnesHut, exportFlag);
    }

    /**
     * Mode 1 of {@code force_treeevaluate_shortrange}: the G-free short-range acceleration that
     * this rank's particles exert on an imported particle.
     *
     * @throws RankLocalException for a node with mass but no softening type
     * @throws IllegalStateException if {@link #setSplit} has not been called
     */
    @Override
    public double evaluateImported(double x, double y, double z, int type, double oldAcc, double[] accOut,
            boolean useBarnesHut) {
        return walk(true, x, y, z, type, oldAcc, accOut, useBarnesHut, null);
    }

    /** {@code force_treeevaluate_shortrange} (forcetree.c:1416-1737). */
    private double walk(boolean imported, double posX, double posY, double posZ, int ptype, double oldAcc,
            double[] accOut, boolean useBarnesHut, boolean[] exportFlag) {
        if (Double.isNaN(asmth) || Double.isNaN(rcut)) {
            throw new IllegalStateException("short-range walk before setSplit(asmth, rcut)");
        }
        final double[] pos = particles.pos();
        final double[] pmass = particles.mass();
        final byte[] ptypes = particles.type();
        final int[] nextNode = tree.nextNode();
        final int base = tree.firstNode();
        final int pseudoBase = tree.pseudoBase();
        final int maxNodes = tree.maxNodes();
        final double[] cx = tree.cx();
        final double[] cy = tree.cy();
        final double[] cz = tree.cz();
        final double[] len = tree.len();
        final double[] nmass = tree.mass();
        final double[] sx = tree.sx();
        final double[] sy = tree.sy();
        final double[] sz = tree.sz();
        final int[] next = tree.next();
        final int[] sibling = tree.sibling();
        final int[] bitflags = tree.bitflags();

        final double hTarget = softening.force(ptype);
        final double aold = errTolForceAcc * oldAcc;
        final double theta2 = errTolTheta * errTolTheta;

        final double rc = rcut;
        final double rcut2 = rc * rc;
        final double asmthfac = 0.5 / asmth * (NTAB / 3.0);
        final double boxSize = periodicBox;
        final double boxHalf = 0.5 * periodicBox;
        final boolean periodic = periodicBox > 0;

        double accX = 0;
        double accY = 0;
        double accZ = 0;
        int ninteractions = 0;

        int no = tree.rootNode();
        while (no >= 0) {
            double dx;
            double dy;
            double dz;
            double mass;
            double h;
            double r2;
            if (no < base) { // single particle
                dx = pos[3 * no] - posX;
                dy = pos[3 * no + 1] - posY;
                dz = pos[3 * no + 2] - posZ;
                if (periodic) {
                    dx = Periodic.nearest(dx, boxSize, boxHalf);
                    dy = Periodic.nearest(dy, boxSize, boxHalf);
                    dz = Periodic.nearest(dz, boxSize, boxHalf);
                }
                r2 = dx * dx + dy * dy + dz * dz;
                mass = pmass[no];
                h = hTarget;
                double hs = softening.force(ptypes[no]);
                if (h < hs) {
                    h = hs;
                }
                no = nextNode[no];
            } else {
                if (no >= pseudoBase) { // pseudo particle: a top leaf of another rank
                    if (!imported) {
                        if (exportFlag == null) {
                            throw new RankLocalException("short-range walk reached pseudo particle " + no
                                    + " (top leaf " + (no - pseudoBase) + " of another rank) without an export list");
                        }
                        exportFlag[tree.topLevel().task(no - pseudoBase)] = true;
                    }
                    no = nextNode[no - maxNodes];
                    continue;
                }

                // internal node
                final int k = no - base;
                final int flags = bitflags[k];
                if (imported && (flags & 3) == 1) {
                    // A top node without local leaves: the exporter has dealt with all of it.
                    no = sibling[k];
                    continue;
                }

                mass = nmass[k];
                dx = sx[k] - posX;
                dy = sy[k] - posY;
                dz = sz[k] - posZ;
                if (periodic) {
                    dx = Periodic.nearest(dx, boxSize, boxHalf);
                    dy = Periodic.nearest(dy, boxSize, boxHalf);
                    dz = Periodic.nearest(dz, boxSize, boxHalf);
                }
                r2 = dx * dx + dy * dy + dz * dz;

                final double l = len[k];
                if (r2 > rcut2) {
                    // Check whether we can stop walking along this branch.
                    double effDist = rc + 0.5 * l;
                    double dist = cx[k] - posX;
                    if (periodic) {
                        dist = Periodic.nearest(dist, boxSize, boxHalf);
                    }
                    if (dist < -effDist || dist > effDist) {
                        no = sibling[k];
                        continue;
                    }
                    dist = cy[k] - posY;
                    if (periodic) {
                        dist = Periodic.nearest(dist, boxSize, boxHalf);
                    }
                    if (dist < -effDist || dist > effDist) {
                        no = sibling[k];
                        continue;
                    }
                    dist = cz[k] - posZ;
                    if (periodic) {
                        dist = Periodic.nearest(dist, boxSize, boxHalf);
                    }
                    if (dist < -effDist || dist > effDist) {
                        no = sibling[k];
                        continue;
                    }
                }

                if (useBarnesHut) {
                    if (l * l > r2 * theta2) {
                        no = next[k]; // open cell
                        continue;
                    }
                } else {
                    if (mass * l * l > r2 * r2 * aold) {
                        no = next[k]; // open cell
                        continue;
                    }
                    // Check in addition whether we lie inside the cell.
                    if (Math.abs(cx[k] - posX) < 0.60 * l
                            && Math.abs(cy[k] - posY) < 0.60 * l
                            && Math.abs(cz[k] - posZ) < 0.60 * l) {
                        no = next[k];
                        continue;
                    }
                }

                h = hTarget;
                int maxSoftType = Octree.maxSoftType(flags);
                if (maxSoftType == Octree.NO_SOFT_TYPE) { // may only occur for zero-mass top nodes
                    if (mass > 0) {
                        throw new RankLocalException("short-range walk: tree node " + no + " has mass " + mass
                                + " but no softening type (endrun 987)");
                    }
                    no = next[k];
                    continue;
                }
                double hn = softening.force(maxSoftType);
                if (h < hn) {
                    h = hn;
                    if (r2 < h * h && Octree.mixedSoftening(flags)) {
                        // Particles of different softening inside: open the node.
                        no = next[k];
                        continue;
                    }
                }
                no = sibling[k]; // the node can be used

                if (imported && Octree.isTopNode(flags)) {
                    // An accepted top node: the exporter has already used it as a whole.
                    continue;
                }
            }

            double r = Math.sqrt(r2);
            double fac = kernel(r, r2, h, mass);

            int tabindex = (int) (asmthfac * r);
            if (tabindex < NTAB) {
                fac *= table[tabindex];
                accX += dx * fac;
                accY += dy * fac;
                accZ += dz * fac;
                ninteractions++;
            }
        }

        accOut[0] = accX;
        accOut[1] = accY;
        accOut[2] = accZ;
        return ninteractions;
    }

    /**
     * Force factor {@code fac} of the spline-softened monopole, so that {@code acc += d * fac}:
     * the same expressions as {@link TreeWalk}'s (duplicated so that TreeWalk stays unchanged).
     */
    private static double kernel(double r, double r2, double h, double mass) {
        if (r >= h) {
            return mass / (r2 * r);
        }
        double hInv = 1.0 / h;
        double h3Inv = hInv * hInv * hInv;
        double u = r * hInv;
        if (u < 0.5) {
            return mass * h3Inv * (10.666666666667 + u * u * (32.0 * u - 38.4));
        }
        return mass * h3Inv * (21.333333333333 - 48.0 * u + 38.4 * u * u
                - 10.666666666667 * u * u * u - 0.066666666667 / (u * u * u));
    }
}
