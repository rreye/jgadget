// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (forcetree.c: force_treeevaluate_potential; potential.c: compute_potential), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity.tree;

import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.particles.Particles;

/**
 * Gravitational potential of one target particle by walking the tree: the non-periodic
 * {@code force_treeevaluate_potential} of Gadget-2, without Ewald correction, compiled with
 * {@code UNEQUALSOFTENINGS}, for a local particle ({@link #evaluateLocal}, {@code mode == 0},
 * which flags the ranks the particle must be exported to) or for a particle imported from another
 * rank ({@link #evaluateImported}, {@code mode == 1}). Both return the G-free sum.
 * {@link #evaluate} is the one-rank path: the mode-0 walk without export followed by the
 * per-particle part of {@code compute_potential}, the self-potential correction and the factor
 * {@code G}.
 *
 * <p>The traversal, the opening criteria and the softening rules are those of {@link TreeWalk}
 * (C uses the same ones for both walks), including the explicit {@code useBarnesHut} choice:
 * with {@code ErrTolTheta = 0} and Barnes-Hut every node of non-zero size is opened, a direct
 * sum. The walk includes the target itself (spline potential at {@code r = 0},
 * {@code -2.8 m / h}); as in C it is removed afterwards by adding {@code m / SofteningTable}.
 *
 * <p>The term {@code -0.5 Omega H^2 r^2} of {@code compute_potential} (comoving or vacuum
 * energy) is not added here: it is added by the caller, after the factor {@code G}, in the same
 * order as in C.
 *
 * <p>The walk only reads the tree and the particles and does not allocate.
 */
public final class TreePotential {

    private final Octree tree;
    private final Particles particles;
    private final Softening softening;
    private final double errTolTheta;
    private final double errTolForceAcc;
    private final double g;

    /**
     * @param g gravitational constant in internal units ({@code All.G})
     */
    public TreePotential(Octree tree, Particles particles, Softening softening, Parameters params, double g) {
        this.tree = tree;
        this.particles = particles;
        this.softening = softening;
        this.errTolTheta = params.getDouble(Param.ErrTolTheta);
        this.errTolForceAcc = params.getDouble(Param.ErrTolForceAcc);
        this.g = g;
    }

    /**
     * Potential of particle {@code target}: {@code G * (walk + m / SofteningTable[type])}, the
     * value of {@code P[target].Potential} in {@code compute_potential} before the quadratic
     * (comoving or vacuum-energy) term.
     *
     * @param useBarnesHut the opening criterion, as in {@link TreeWalk#evaluateRaw}: C's
     *     {@code if (All.ErrTolTheta)}, which is false after the first gravity pass with
     *     {@code TypeOfOpeningCriterion == 1}
     * @throws RankLocalException for a node with mass but no softening type (C's
     *     {@code endrun(988)}), or if the walk reaches a pseudo particle (a top leaf of another
     *     rank, whose contribution would be lost): this is the mode-0 walk without export, only
     *     valid on a tree without remote top leaves; use {@link #evaluateLocal} on such a tree
     */
    public double evaluate(int target, boolean useBarnesHut) {
        double pot = evaluateLocal(target, useBarnesHut, null);
        // remove the self-potential
        pot += particles.mass()[target] / softening.table(particles.type()[target]);
        return pot * g;
    }

    /**
     * Mode 0 of {@code force_treeevaluate_potential}: the G-free potential of local particle
     * {@code target} from this rank's tree, self term included ({@code P.Potential} before the
     * export results are added). Top nodes are used like any node, so an accepted top node
     * contributes its whole mass, remote mass included. Reaching a pseudo particle sets
     * {@code exportFlag[task]} for the rank owning that top leaf and continues with the next
     * index. The flags are only set, never cleared.
     *
     * @param exportFlag one flag per rank ({@code Exportflag}), or {@code null} if the tree must
     *     not contain reachable pseudo particles (see {@link #evaluate})
     * @throws RankLocalException for a node with mass but no softening type, or for a pseudo
     *     particle when {@code exportFlag} is {@code null}
     */
    public double evaluateLocal(int target, boolean useBarnesHut, boolean[] exportFlag) {
        final double[] pos = particles.pos();
        return walk(false, pos[3 * target], pos[3 * target + 1], pos[3 * target + 2], particles.type()[target],
                particles.oldAcc()[target], useBarnesHut, exportFlag);
    }

    /**
     * Mode 1 of {@code force_treeevaluate_potential}: the G-free potential that this rank's
     * particles create at a particle imported from another rank ({@code GravDataResult.Potential}).
     * As in {@link TreeWalk#evaluateImported}, a top node without a local leaf
     * ({@code (bitflags & 3) == 1}) is skipped with its subtree, a top node that passes the opening
     * criterion is skipped without contributing, and a pseudo particle is just passed.
     *
     * @param type particle type of the target (selects its softening)
     * @param oldAcc the target's {@code OldAcc}, for the relative criterion
     * @throws RankLocalException for a node with mass but no softening type
     */
    public double evaluateImported(double x, double y, double z, int type, double oldAcc, boolean useBarnesHut) {
        return walk(true, x, y, z, type, oldAcc, useBarnesHut, null);
    }

    /** {@code force_treeevaluate_potential} (forcetree.c:2041-2292) without the periodic parts. */
    private double walk(boolean imported, double posX, double posY, double posZ, int ptype, double oldAcc,
            boolean useBarnesHut, boolean[] exportFlag) {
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

        double pot = 0;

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
                mass = pmass[no];
                r2 = dx * dx + dy * dy + dz * dz;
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
                            throw new RankLocalException("potential walk reached pseudo particle " + no
                                    + " (top leaf " + (no - pseudoBase) + " of another rank) without an export list");
                        }
                        exportFlag[tree.topLevel().task(no - pseudoBase)] = true;
                    }
                    no = nextNode[no - maxNodes];
                    continue;
                }
                // internal node: check the opening criterion
                final int k = no - base;
                dx = sx[k] - posX;
                dy = sy[k] - posY;
                dz = sz[k] - posZ;
                mass = nmass[k];
                final int flags = bitflags[k];

                if (imported && (flags & 3) == 1) {
                    // A top node without local leaves: the exporter has dealt with all of it.
                    no = sibling[k];
                    continue;
                }

                r2 = dx * dx + dy * dy + dz * dz;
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
            }

            double r = Math.sqrt(r2);
            if (r >= h) {
                pot -= mass / r;
            } else {
                double hInv = 1.0 / h;
                double u = r * hInv;
                double wp;
                if (u < 0.5) {
                    wp = -2.8 + u * u * (5.333333333333 + u * u * (6.4 * u - 9.6));
                } else {
                    wp = -3.2 + 0.066666666667 / u
                            + u * u * (10.666666666667 + u * (-16.0 + u * (9.6 - 2.133333333333 * u)));
                }
                pot += mass * hInv * wp;
            }
        }
        return pot;
    }
}
