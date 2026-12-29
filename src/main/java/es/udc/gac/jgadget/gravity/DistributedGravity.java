// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (gravtree.c: gravity_tree; forcetree.c: force_treeevaluate, force_treeevaluate_potential; potential.c: compute_potential), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.gravity.tree.ForceWalk;
import es.udc.gac.jgadget.gravity.tree.Octree;
import es.udc.gac.jgadget.gravity.tree.TopLevel;
import es.udc.gac.jgadget.gravity.tree.TreePotential;
import es.udc.gac.jgadget.gravity.tree.TreeWalk;
import es.udc.gac.jgadget.particles.Particles;

/**
 * Tree gravity of the active particles across ranks: the force part of Gadget-2's
 * {@code gravity_tree} (gravtree.c:75-317), with the round/level/{@code ngrp} state machine of
 * {@link Exporter}. Each active particle is walked on this rank's tree (mode 0 of
 * {@link ForceWalk#evaluateLocal}); if the walk reached top leaves of other ranks, the particle is
 * sent there, walked in mode 1 ({@link ForceWalk#evaluateImported}) and the partial results are
 * added back: local first, then remote in ascending {@code ngrp}.
 *
 * <p>For each active particle {@link #compute} writes:
 * <ul>
 *   <li>{@code gravAccel}: the G-free tree sum plus, if a comoving factor was given, the comoving
 *       term {@code comovingFac * pos} (C's {@code GravAccel} just before the multiplication by
 *       {@code All.G}). The factor {@code G} and the vacuum-energy term are left to the caller,
 *       which must not add the comoving term again.</li>
 *   <li>{@code gravCost}: the local interactions plus those of every remote walk
 *       ({@code P.GravCost = ninteractions; P.GravCost += Ninteractions}). C sums them in a
 *       {@code float}; here a {@code double} holding the same integers, exact below 2^24.</li>
 *   <li>{@code oldAcc}: the magnitude of that {@code gravAccel}, computed only after all rounds,
 *       because every walk of the call (and every exported request) must see the previous
 *       {@code oldAcc}. After {@link #enablePm} ({@code PMGRID}) it is the magnitude of
 *       {@code gravAccel + gravPM / G} (gravtree.c:305-317).</li>
 * </ul>
 *
 * <p>{@link #computePotential} is the tree part of {@code compute_potential} (potential.c:66-232)
 * on the same {@link Exporter}: every local particle, active or not, with
 * {@link TreePotential#evaluateLocal} and {@link TreePotential#evaluateImported}.
 *
 * <p>All buffers are allocated in the constructor and shared by both computations; they only
 * allocate their {@link Result}. One instance serves one tree; after the tree is rebuilt with the
 * top level of a new domain decomposition, {@link #rebind} points the instance at that top level,
 * so that the {@link Exporter} buffers (about {@code BufferSize} MB) are allocated once per run.
 */
public final class DistributedGravity {

    /** Message tag of the gravity requests ({@code TAG_GRAV_A}, tags.h). */
    static final int TAG_GRAV_A = 18;
    /** Message tag of the gravity results ({@code TAG_GRAV_B}, tags.h). */
    static final int TAG_GRAV_B = 19;
    /** Message tag of the potential requests ({@code TAG_POTENTIAL_A}, tags.h). */
    static final int TAG_POTENTIAL_A = 33;
    /** Message tag of the potential results ({@code TAG_POTENTIAL_B}, tags.h). */
    static final int TAG_POTENTIAL_B = 34;

    /**
     * Diagnostics of one {@link #compute} call, as {@code gravity_tree} collects them for
     * {@code timings.txt}, or of one {@link #computePotential} call (where {@code nTotal} counts
     * all particles and {@code interactions} is 0: {@code compute_potential} counts none).
     *
     * @param nExport exports queued by this rank ({@code nexportsum})
     * @param nTotal global number of active particles ({@code ntot})
     * @param iterations rounds ({@code iter}), the same on every rank
     * @param interactions interactions of the local and imported walks of this rank ({@code costtotal})
     * @param walkSeconds this rank's time in the walks ({@code timetree})
     * @param commSeconds this rank's time in the exchanges ({@code timecommsumm})
     * @param imbalanceSeconds this rank's time in the count gather and the barrier ({@code timeimbalance})
     */
    public record Result(int nExport, long nTotal, int iterations, double interactions, double walkSeconds,
            double commSeconds, double imbalanceSeconds) {}

    private final Octree tree;
    private TopLevel top;
    private final ForceWalk walk;
    /** The potential walk, or {@code null} if this instance only computes forces. */
    private final TreePotential potentialWalk;
    private final Particles particles;
    private final double comovingFac;
    /** {@code All.G} of a TreePM run ({@link #enablePm}), or {@code NaN} without PM. */
    private double pmG = Double.NaN;
    private final Exporter exporter;
    /** Records of an export buffer ({@code BunchSizeForce}). */
    private final int bunchSize;
    private final GravityKernel kernel = new GravityKernel();
    private final PotentialKernel potentialKernel = new PotentialKernel();

    private int tiCurrent;
    private boolean useBarnesHut;
    /** Output of the running {@link #computePotential}. */
    private double[] potentialOut;

    /**
     * Non-comoving gravity with {@code BufferSize = bufferSizeMb}.
     *
     * @see #DistributedGravity(Communicator, Octree, TopLevel, ForceWalk, Particles, int, double)
     */
    public DistributedGravity(Communicator c, Octree tree, TopLevel top, ForceWalk walk, Particles p,
            int bufferSizeMb) {
        this(c, tree, top, walk, p, bufferSizeMb, 0.0);
    }

    /**
     * @param c communicator of the decomposition
     * @param tree this rank's tree, built with {@code top}, with synchronised pseudo particles
     * @param top this rank's top level
     * @param walk walk over {@code tree} and {@code p}
     * @param p this rank's particles
     * @param bufferSizeMb {@code BufferSize} in MB; the buffers hold
     *     {@link BunchSizes#force} records
     * @param comovingFac {@code 0.5 H^2 Omega0 / G} for a comoving integration, added to
     *     {@code gravAccel} before {@code oldAcc} is taken; 0 otherwise
     * @throws RankLocalException if {@code tree} was not built with {@code top}
     * @throws IllegalArgumentException if the buffer holds no more than NTask records
     */
    public DistributedGravity(Communicator c, Octree tree, TopLevel top, ForceWalk walk, Particles p,
            int bufferSizeMb, double comovingFac) {
        this(c, tree, top, walk, null, p, comovingFac, BunchSizes.force(bufferSizeMb));
    }

    /**
     * As {@link #DistributedGravity(Communicator, Octree, TopLevel, ForceWalk, Particles, int, double)}, with the
     * export buffers sized as the C build does ({@link BunchSizes#force(int, boolean)}).
     *
     * @param unequalSoftenings whether the C build defines {@code UNEQUALSOFTENINGS}: it only changes the number of
     *     records of a buffer, so the number of export rounds, never the results
     */
    public DistributedGravity(Communicator c, Octree tree, TopLevel top, ForceWalk walk, Particles p,
            int bufferSizeMb, double comovingFac, boolean unequalSoftenings) {
        this(c, tree, top, walk, null, p, comovingFac, BunchSizes.force(bufferSizeMb, unequalSoftenings));
    }

    /**
     * Gravity and potential on the same buffers.
     *
     * @param potentialWalk potential walk over {@code tree} and {@code p}, used by
     *     {@link #computePotential}
     * @see #DistributedGravity(Communicator, Octree, TopLevel, ForceWalk, Particles, int, double)
     */
    public DistributedGravity(Communicator c, Octree tree, TopLevel top, ForceWalk walk, TreePotential potentialWalk,
            Particles p, int bufferSizeMb, double comovingFac) {
        this(c, tree, top, walk, potentialWalk, p, comovingFac, BunchSizes.force(bufferSizeMb));
    }

    /**
     * As {@link #DistributedGravity(Communicator, Octree, TopLevel, ForceWalk, TreePotential, Particles, int,
     * double)}, with the export buffers sized as the C build does ({@link BunchSizes#force(int, boolean)}).
     *
     * @param unequalSoftenings whether the C build defines {@code UNEQUALSOFTENINGS}
     */
    public DistributedGravity(Communicator c, Octree tree, TopLevel top, ForceWalk walk, TreePotential potentialWalk,
            Particles p, int bufferSizeMb, double comovingFac, boolean unequalSoftenings) {
        this(c, tree, top, walk, potentialWalk, p, comovingFac, BunchSizes.force(bufferSizeMb, unequalSoftenings));
    }

    private DistributedGravity(Communicator c, Octree tree, TopLevel top, ForceWalk walk, TreePotential potentialWalk,
            Particles p, double comovingFac, int bunchSize) {
        checkTopLevel(tree, top);
        this.tree = tree;
        this.top = top;
        this.walk = walk;
        this.potentialWalk = potentialWalk;
        this.particles = p;
        this.comovingFac = comovingFac;
        this.bunchSize = bunchSize;
        this.exporter = new Exporter(c, bunchSize);
    }

    /** The number of records of an export buffer ({@code BunchSizeForce}). */
    public int bunchSize() {
        return bunchSize;
    }

    /** An instance whose buffers hold exactly {@code bunchSize} records (tests of tiny buffers). */
    static DistributedGravity withBunchSize(Communicator c, Octree tree, TopLevel top, ForceWalk walk,
            Particles p, int bunchSize, double comovingFac) {
        return new DistributedGravity(c, tree, top, walk, null, p, comovingFac, bunchSize);
    }

    /** As {@link #withBunchSize(Communicator, Octree, TopLevel, ForceWalk, Particles, int, double)}, with potential. */
    static DistributedGravity withBunchSize(Communicator c, Octree tree, TopLevel top, ForceWalk walk,
            TreePotential potentialWalk, Particles p, int bunchSize, double comovingFac) {
        return new DistributedGravity(c, tree, top, walk, potentialWalk, p, comovingFac, bunchSize);
    }

    /**
     * Uses this instance with the top level {@code top}, with which its tree has just been rebuilt
     * ({@code Octree.rebuild(p, n, top)} after a new domain decomposition). The walks and the
     * exporter buffers are kept.
     *
     * @throws RankLocalException if the tree was not rebuilt with {@code top}
     */
    public void rebind(TopLevel top) {
        checkTopLevel(tree, top);
        this.top = top;
    }

    /**
     * Includes the long-range force in {@code oldAcc}, as C compiled with {@code PMGRID}:
     * from now on {@link #compute} sets {@code oldAcc = |gravAccel + gravPM / g|}, with the
     * {@code gravPM} the long-range force left in the particles (gravtree.c:305-317). With
     * {@code PMGRID} C adds no comoving term in {@code gravity_tree} (it is in {@code gravPM}), so
     * this instance must have been created with {@code comovingFac == 0}.
     *
     * @param g the gravitational constant {@code All.G} that {@code gravPM} includes
     * @throws IllegalStateException if this instance adds a comoving term
     * @throws IllegalArgumentException if {@code g} is not finite and positive ({@code NaN} is the
     *     internal marker of a run without PM)
     */
    public void enablePm(double g) {
        if (!(Double.isFinite(g) && g > 0.0)) {
            throw new IllegalArgumentException("PMGRID: the gravitational constant must be finite and positive, got " + g);
        }
        if (comovingFac != 0.0) {
            throw new IllegalStateException("PMGRID: the comoving term belongs to gravPM, not to the tree pass"
                    + " (comovingFac = " + comovingFac + ")");
        }
        this.pmG = g;
    }

    private static void checkTopLevel(Octree tree, TopLevel top) {
        if (tree.topLevel() != top) {
            throw new RankLocalException("the tree was built with another top level");
        }
    }

    /**
     * Gravity of the particles with {@code tiEndStep == tiCurrent} ({@code gravity_tree} up to
     * {@code OldAcc}, before the multiplication by {@code G}). Collective: every rank calls it,
     * also one without active particles.
     *
     * @param useBarnesHut the opening criterion, as in {@link TreeWalk#evaluateRaw}
     * @throws RankLocalException if the tree was rebuilt with another top level, a walk fails or a
     *     partner sends a message of an unexpected size
     */
    public Result compute(int tiCurrent, boolean useBarnesHut) {
        checkTopLevel(tree, top);
        this.tiCurrent = tiCurrent;
        this.useBarnesHut = useBarnesHut;
        final int numPart = particles.count();
        exporter.run(numPart, kernel, TAG_GRAV_A, TAG_GRAV_B);

        final int[] tiEndStep = particles.tiEndStep();
        final double[] pos = particles.pos();
        final double[] gravAccel = particles.gravAccel();
        final double[] oldAcc = particles.oldAcc();
        // Now add things for comoving integration (gravtree.c:289-302).
        if (comovingFac != 0.0) {
            for (int i = 0; i < numPart; i++) {
                if (tiEndStep[i] == tiCurrent) {
                    for (int j = 0; j < 3; j++) {
                        gravAccel[3 * i + j] += comovingFac * pos[3 * i + j];
                    }
                }
            }
        }
        if (Double.isNaN(pmG)) {
            for (int i = 0; i < numPart; i++) {
                if (tiEndStep[i] == tiCurrent) {
                    double ax = gravAccel[3 * i];
                    double ay = gravAccel[3 * i + 1];
                    double az = gravAccel[3 * i + 2];
                    oldAcc[i] = Math.sqrt(ax * ax + ay * ay + az * az);
                }
            }
        } else {
            final double[] gravPM = particles.gravPM();
            for (int i = 0; i < numPart; i++) {
                if (tiEndStep[i] == tiCurrent) {
                    double ax = gravAccel[3 * i] + gravPM[3 * i] / pmG;
                    double ay = gravAccel[3 * i + 1] + gravPM[3 * i + 1] / pmG;
                    double az = gravAccel[3 * i + 2] + gravPM[3 * i + 2] / pmG;
                    oldAcc[i] = Math.sqrt(ax * ax + ay * ay + az * az);
                }
            }
        }
        return new Result(exporter.nExport(), exporter.nTotal(), exporter.iterations(), exporter.interactions(),
                exporter.walkSeconds(), exporter.commSeconds(), exporter.imbalanceSeconds());
    }

    /**
     * Tree potential of every local particle, active or not ({@code compute_potential} from the
     * {@code Allgather} of {@code NumPart} to the end of the rounds), written to
     * {@code potential[0..count-1]}: the G-free sum of {@code force_treeevaluate_potential}, self
     * term included, local part first and then the remote parts in ascending {@code ngrp}. The
     * caller removes the self-potential ({@code + m / SofteningTable}), multiplies by {@code G}
     * and adds the quadratic term, as {@link TreePotential#evaluate} and {@code compute_potential}
     * do. Collective: every rank calls it, also one without particles. {@code gravAccel},
     * {@code gravCost} and {@code oldAcc} are not touched; {@code oldAcc} is read for the relative
     * criterion and sent with each request.
     *
     * @param useBarnesHut the opening criterion, as in {@link TreePotential#evaluate}
     * @param potential output, at least {@code particles.count()} long
     * @throws IllegalStateException if this instance was created without a potential walk (the
     *     same on every rank for the same construction)
     * @throws RankLocalException if the tree was rebuilt with another top level, {@code potential}
     *     is too short, a walk fails or a partner sends a message of an unexpected size
     */
    public Result computePotential(boolean useBarnesHut, double[] potential) {
        if (potentialWalk == null) {
            throw new IllegalStateException("this instance was created without a potential walk");
        }
        checkTopLevel(tree, top);
        final int numPart = particles.count();
        if (potential.length < numPart) {
            throw new RankLocalException("potential array of " + potential.length + " for " + numPart
                    + " particles");
        }
        this.useBarnesHut = useBarnesHut;
        this.potentialOut = potential;
        try {
            exporter.run(numPart, potentialKernel, TAG_POTENTIAL_A, TAG_POTENTIAL_B);
        } finally {
            this.potentialOut = null;
        }
        return new Result(exporter.nExport(), exporter.nTotal(), exporter.iterations(), exporter.interactions(),
                exporter.walkSeconds(), exporter.commSeconds(), exporter.imbalanceSeconds());
    }

    /** Levels of the last {@link #compute} or {@link #computePotential}, summed over its rounds (for tests). */
    int lastLevelCount() {
        return exporter.levels();
    }

    /** Mode 0 and mode 1 of {@code force_treeevaluate} with the gravity records. */
    private final class GravityKernel implements Exporter.Kernel {

        private final double[] acc = new double[3];
        private final ExportCodec.Request request = new ExportCodec.Request();
        private final ExportCodec.Result result = new ExportCodec.Result();

        @Override
        public boolean selected(int i) {
            return particles.tiEndStep()[i] == tiCurrent;
        }

        @Override
        public double evaluateLocal(int i, boolean[] exportFlag) {
            double cost = walk.evaluateLocal(i, acc, useBarnesHut, exportFlag);
            final double[] gravAccel = particles.gravAccel();
            gravAccel[3 * i] = acc[0];
            gravAccel[3 * i + 1] = acc[1];
            gravAccel[3 * i + 2] = acc[2];
            particles.gravCost()[i] = cost;
            return cost;
        }

        @Override
        public void packRequest(int i, byte[] b, int off) {
            final double[] pos = particles.pos();
            ExportCodec.packRequest(b, off, pos[3 * i], pos[3 * i + 1], pos[3 * i + 2], particles.type()[i],
                    particles.oldAcc()[i]);
        }

        @Override
        public double evaluateImported(byte[] in, int inOff, byte[] out, int outOff) {
            ExportCodec.unpackRequest(in, inOff, request);
            double cost = walk.evaluateImported(request.x, request.y, request.z, request.type, request.oldAcc,
                    acc, useBarnesHut);
            ExportCodec.packResult(out, outOff, acc[0], acc[1], acc[2], (int) cost);
            return cost;
        }

        @Override
        public void addResult(int i, byte[] b, int off) {
            ExportCodec.unpackResult(b, off, result);
            final double[] gravAccel = particles.gravAccel();
            gravAccel[3 * i] += result.ax;
            gravAccel[3 * i + 1] += result.ay;
            gravAccel[3 * i + 2] += result.az;
            particles.gravCost()[i] += result.nInteractions;
        }
    }

    /** Mode 0 and mode 1 of {@code force_treeevaluate_potential} with the potential records. */
    private final class PotentialKernel implements Exporter.Kernel {

        private final ExportCodec.Request request = new ExportCodec.Request();
        private final ExportCodec.Result result = new ExportCodec.Result();

        /** {@code compute_potential} evaluates every local particle, active or not. */
        @Override
        public boolean selected(int i) {
            return true;
        }

        @Override
        public double evaluateLocal(int i, boolean[] exportFlag) {
            potentialOut[i] = potentialWalk.evaluateLocal(i, useBarnesHut, exportFlag);
            return 0;
        }

        @Override
        public void packRequest(int i, byte[] b, int off) {
            final double[] pos = particles.pos();
            ExportCodec.packRequest(b, off, pos[3 * i], pos[3 * i + 1], pos[3 * i + 2], particles.type()[i],
                    particles.oldAcc()[i]);
        }

        @Override
        public double evaluateImported(byte[] in, int inOff, byte[] out, int outOff) {
            ExportCodec.unpackRequest(in, inOff, request);
            double phi = potentialWalk.evaluateImported(request.x, request.y, request.z, request.type,
                    request.oldAcc, useBarnesHut);
            ExportCodec.packPotential(out, outOff, phi);
            return 0;
        }

        @Override
        public void addResult(int i, byte[] b, int off) {
            ExportCodec.unpackResult(b, off, result);
            potentialOut[i] += result.phi;
        }
    }
}
