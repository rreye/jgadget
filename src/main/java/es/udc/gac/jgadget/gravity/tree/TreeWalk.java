// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (forcetree.c: force_treeevaluate), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity.tree;

import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.particles.Particles;

/**
 * Gravitational tree walk for one target particle: the non-periodic {@code force_treeevaluate}
 * of Gadget-2, without Ewald correction, compiled with {@code UNEQUALSOFTENINGS}, for a local
 * particle ({@link #evaluateLocal}, {@code mode == 0}, which flags the ranks the particle must be
 * exported to) or for a particle imported from another rank ({@link #evaluateImported},
 * {@code mode == 1}).
 *
 * <p>Opening criteria: the geometric Barnes-Hut test with {@code ErrTolTheta}, or the relative
 * criterion with {@code ErrTolForceAcc * oldAcc[target]} plus the "inside the cell" test. In C
 * the choice is {@code if (All.ErrTolTheta)}, and {@code gravity_tree} sets
 * {@code ErrTolTheta = 0} after the first pass when {@code TypeOfOpeningCriterion == 1}. Here
 * the caller chooses explicitly with {@code useBarnesHut}: it should pass
 * {@code criterion == 0 || first pass}. Thus {@code ErrTolTheta = 0} with Barnes-Hut opens every
 * node of non-zero size (a direct sum), while in C it would fall into the relative criterion.
 *
 * <p>The softening of each interaction is the larger of the target's and the source's
 * ({@code ForceSoftening} of the particle type, or of the node's largest-softening type). A node
 * with particles of different softening is opened when the target is inside that softening.
 *
 * <p>The walk only reads the tree and the particles; it does not allocate and does not write
 * {@code gravAccel}, {@code gravCost} or {@code oldAcc}.
 */
public final class TreeWalk implements ForceWalk {

    private final Octree tree;
    private final Particles particles;
    private final Softening softening;
    private final double errTolTheta;
    private final double errTolForceAcc;
    private final double g;
    private final boolean comoving;

    /**
     * @param g gravitational constant in internal units ({@code All.G})
     * @param comoving whether {@code ComovingIntegrationOn} is set; it has no effect on the walk
     *     (the comoving term {@code 0.5 H^2 Omega0 / G * pos} is added by the gravity pass)
     */
    public TreeWalk(Octree tree, Particles particles, Softening softening, Parameters params,
            double g, boolean comoving) {
        this.tree = tree;
        this.particles = particles;
        this.softening = softening;
        this.errTolTheta = params.getDouble(Param.ErrTolTheta);
        this.errTolForceAcc = params.getDouble(Param.ErrTolForceAcc);
        this.g = g;
        this.comoving = comoving;
    }

    /** Whether the walk was created for a comoving integration. */
    public boolean comoving() {
        return comoving;
    }

    /**
     * Acceleration on particle {@code target}, multiplied by {@code G}, written to
     * {@code accOut[0..2]}.
     *
     * @return the number of interactions (Gadget-2's {@code GravCost}), self term included
     * @see #evaluateRaw
     */
    public double evaluate(int target, double[] accOut, boolean useBarnesHut) {
        double cost = evaluateRaw(target, accOut, useBarnesHut);
        accOut[0] *= g;
        accOut[1] *= g;
        accOut[2] *= g;
        return cost;
    }

    /**
     * Acceleration on particle {@code target} without the factor {@code G}, exactly as
     * {@code force_treeevaluate} stores it in {@code GravAccel} before {@code gravity_tree}
     * multiplies by {@code All.G}. {@code oldAcc} must be the magnitude of this G-free value
     * (plus the comoving term), as in C, because the relative criterion compares it with
     * {@code mass * len^2 / r^4}.
     *
     * <p>This is the mode-0 walk without export: it is only valid on a tree without remote top
     * leaves (one rank).
     *
     * @return the number of interactions (Gadget-2's {@code GravCost}), self term included
     * @throws RankLocalException for a node with mass but no softening type (C's
     *     {@code endrun(986)}), or if the walk reaches a pseudo particle (a top leaf of another
     *     rank, whose contribution would be lost); use {@link #evaluateLocal} on such a tree
     */
    public double evaluateRaw(int target, double[] accOut, boolean useBarnesHut) {
        return evaluateLocal(target, accOut, useBarnesHut, null);
    }

    /**
     * Mode 0 of {@code force_treeevaluate}: the G-free acceleration on local particle
     * {@code target} from this rank's tree, written to {@code accOut[0..2]}. Top nodes are used
     * like any node, so an accepted top node contributes its whole mass, remote mass included.
     * Reaching a pseudo particle sets {@code exportFlag[task]} for the rank owning that top leaf
     * and continues with the next index: the particle must then be exported to that rank.
     * The flags are only set, never cleared.
     *
     * @param exportFlag one flag per rank ({@code Exportflag}), or {@code null} if the tree must
     *     not contain reachable pseudo particles (see {@link #evaluateRaw})
     * @return the number of interactions, self term included
     * @throws RankLocalException for a node with mass but no softening type, or for a pseudo
     *     particle when {@code exportFlag} is {@code null}
     */
    public double evaluateLocal(int target, double[] accOut, boolean useBarnesHut, boolean[] exportFlag) {
        final double[] pos = particles.pos();
        return walk(false, pos[3 * target], pos[3 * target + 1], pos[3 * target + 2],
                particles.type()[target], particles.oldAcc()[target], accOut, useBarnesHut, exportFlag);
    }

    /**
     * Mode 1 of {@code force_treeevaluate}: the G-free acceleration that this rank's particles
     * exert on a particle imported from another rank, written to {@code accOut[0..2]}. The
     * exporter has already used every top node it accepted, so a top node without a local leaf
     * ({@code (bitflags & 3) == 1}) is skipped with its subtree, a top node that passes the
     * opening criterion is skipped without interacting, and a pseudo particle is just passed.
     *
     * @param type particle type of the target (selects its softening)
     * @param oldAcc the target's {@code OldAcc}, for the relative criterion
     * @return the number of interactions
     * @throws RankLocalException for a node with mass but no softening type
     */
    public double evaluateImported(double x, double y, double z, int type, double oldAcc, double[] accOut,
            boolean useBarnesHut) {
        return walk(true, x, y, z, type, oldAcc, accOut, useBarnesHut, null);
    }

    /** {@code force_treeevaluate} (forcetree.c:1126-1402) without the periodic parts. */
    private double walk(boolean imported, double posX, double posY, double posZ, int ptype, double oldAcc,
            double[] accOut, boolean useBarnesHut, boolean[] exportFlag) {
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
            if (no < base) { // single particle
                dx = pos[3 * no] - posX;
                dy = pos[3 * no + 1] - posY;
                dz = pos[3 * no + 2] - posZ;
                mass = pmass[no];
                double r2 = dx * dx + dy * dy + dz * dz;
                h = hTarget;
                double hs = softening.force(ptypes[no]);
                if (h < hs) {
                    h = hs;
                }
                no = nextNode[no];
                double r = Math.sqrt(r2);
                double fac = kernel(r, r2, h, mass);
                accX += dx * fac;
                accY += dy * fac;
                accZ += dz * fac;
                ninteractions++;
                continue;
            }
            if (no >= pseudoBase) { // pseudo particle: a top leaf of another rank
                if (!imported) {
                    if (exportFlag == null) {
                        throw new RankLocalException("tree walk reached pseudo particle " + no + " (top leaf "
                                + (no - pseudoBase) + " of another rank) without an export list");
                    }
                    exportFlag[tree.topLevel().task(no - pseudoBase)] = true;
                }
                no = nextNode[no - maxNodes];
                continue;
            }

            // internal node
            final int k = no - base;
            dx = sx[k] - posX;
            dy = sy[k] - posY;
            dz = sz[k] - posZ;
            mass = nmass[k];
            double r2 = dx * dx + dy * dy + dz * dz;
            final int flags = bitflags[k];

            if (imported && (flags & 3) == 1) {
                // A top node without local leaves: the exporter has dealt with all of it.
                no = sibling[k];
                continue;
            }

            double l = len[k];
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
            if (maxSoftType == Octree.NO_SOFT_TYPE) { // a node without particles
                if (mass > 0) {
                    throw new RankLocalException(
                            "tree node " + no + " has mass " + mass + " but no softening type");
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

            double r = Math.sqrt(r2);
            double fac = kernel(r, r2, h, mass);
            accX += dx * fac;
            accY += dy * fac;
            accZ += dz * fac;
            ninteractions++;
        }

        accOut[0] = accX;
        accOut[1] = accY;
        accOut[2] = accZ;
        return ninteractions;
    }

    /** Force factor {@code fac} of the spline-softened monopole, so that {@code acc += d * fac}. */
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
