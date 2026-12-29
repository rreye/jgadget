// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (accel.c, gravtree.c, domain.c, init.c, predict.c, timestep.c, potential.c, restart.c), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.comm.SerialCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.domain.DomainDecomposition;
import es.udc.gac.jgadget.gravity.pm.LongRange;
import es.udc.gac.jgadget.gravity.pm.ShortRangeTable;
import es.udc.gac.jgadget.gravity.tree.ForceWalk;
import es.udc.gac.jgadget.gravity.tree.Octree;
import es.udc.gac.jgadget.gravity.tree.TopLevel;
import es.udc.gac.jgadget.gravity.tree.TreePotential;
import es.udc.gac.jgadget.gravity.tree.TreeSync;
import es.udc.gac.jgadget.gravity.tree.TreeWalk;
import es.udc.gac.jgadget.gravity.tree.TreeWalkShortRange;
import es.udc.gac.jgadget.integrate.PmSteps;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.timing.CpuTimers;
import es.udc.gac.jgadget.units.Units;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;

/**
 * Gravitational force pass across the ranks of a communicator: {@code compute_accelerations(0)}
 * without the hydrodynamics and {@code gravity_tree} without FORCETEST (with the TreePM
 * force of {@code PMGRID} if a {@link LongRange} is set, see {@link #setLongRange}), plus Gadget-2's domain
 * and tree reuse policy. Gas particles get their gravity like any other particle; the gas counts
 * reach the decomposition through the {@link DomainDecomposition} the solver is given
 * ({@code All.TotN_gas}, {@code maxloadsph}), and {@code TotNumPart} counts the gas too. Every public method that changes the tree is collective:
 * every rank calls it in the same order, also a rank without particles.
 *
 * <p>Tree policy, as C: the domain is decomposed and the tree rebuilt only when
 * {@link #domainDecompositionCheck} finds that more than {@code TotNumPart * TreeDomainUpdateFrequency}
 * forces were computed (over all ranks) since the last decomposition ({@code domain_Decomposition}).
 * Between rebuilds the tree is kept and updated: {@link #kickNodes} adds the velocity kick of each
 * active local particle to its parent nodes ({@code advance_and_find_timesteps}), and
 * {@link #prepareForDrift} moves the node centers of mass with the node velocities, enlarges the
 * node sizes and exchanges the top-leaf lengths and moments ({@code move_particles}:
 * {@code force_update_len}, {@code force_update_pseudoparticles}). The threshold uses the global
 * {@code TotNumPart}, with {@code >} for the decomposition and {@code <} for the dynamic update:
 * at exact equality neither happens, as in C.
 *
 * <p>Two modes:
 * <ul>
 *   <li>With a {@link DomainDecomposition} ({@link #GravitySolver(Communicator, DomainDecomposition,
 *       Parameters, Units, Softening, Particles, boolean, long, CpuTimers)}), {@link #domainDecompositionCheck}
 *       decomposes the domain collectively (the particles are exchanged and put in Peano-Hilbert
 *       order) and the tree is built below the top level of that decomposition. This is the path of
 *       the parallel run, also with one rank.</li>
 *   <li>Without one (the single-process constructor), the particles are never
 *       reordered and the tree is rebuilt below a single top leaf enclosing the current positions
 *       ({@link TopLevel#single}), on a {@link SerialCommunicator}.</li>
 * </ul>
 *
 * <p>Long-lived state: the {@link Octree} (with its node budget {@code MaxNodes}), the walks and the
 * {@link DistributedGravity} with its exporter buffers are allocated at the first tree build and
 * reused for the whole run; a new top level is bound with {@link DistributedGravity#rebind}. A new
 * {@link TreeSync} is created for every new top level: it holds the leaf ranges of that top level,
 * and its buffers are about {@code 72 * NTopleaves} bytes, small next to the tree.
 *
 * <p>Expected call order per step (run.c): {@link #addForces} with the global number of active
 * particles, <em>before</em> any drift of the step ({@code find_next_sync_point_and_drift}); then,
 * for every drift segment, drift the particles and call {@link #prepareForDrift};
 * {@link #domainDecompositionCheck}; {@link #computeAccelerations}; then the kick with
 * {@link #kickNodes} for each active local particle. With a domain decomposition the start-up
 * decomposition of {@code init()} is {@link #initialDecomposition}.
 *
 * <p>{@link #prepareForDrift} must be called exactly once per {@code move_particles} drift
 * segment, including the segments that end at an output time inside a step and the zero-length
 * ones, because C updates the nodes in every {@code move_particles} call ({@code SyncPoint} does
 * this through its drift listener).
 */
public final class GravitySolver {

    /**
     * Diagnostics of one {@code gravity_tree} pass on this rank, as gathered for {@code timings.txt}
     * (gravtree.c:372-438). Two fields are global, the same on every rank: {@code activeCount} and
     * {@code iterations}. All the others are this rank's own values, which the log gathers or reduces
     * to rank 0 (the maximum and average walk time, the most loaded rank, the largest tree, the sums
     * of the exports, interactions and communication times).
     *
     * @param activeCount the number of forces computed over all ranks ({@code ntot})
     * @param numPart the number of local particles ({@code NumPart})
     * @param interactions the interactions of this rank's local and imported walks ({@code costtotal})
     * @param numNodes the number of nodes of the local tree ({@code Numnodestree})
     * @param nodeCapacity {@code TreeAllocFactor * MaxPart}, the denominator of the fill factor (the
     *     same on every rank)
     * @param walkSeconds this rank's time in the tree walks ({@code timetree})
     * @param buildSeconds the time of the tree construction, 0 if the tree was reused
     * @param exported the particles this rank exported to other ranks ({@code nexportsum})
     * @param iterations the export rounds ({@code iter}), the same on every rank
     * @param commSeconds this rank's time in the exchanges ({@code timecommsumm})
     * @param imbalanceSeconds this rank's time waiting for the others ({@code timeimbalance})
     */
    public record PassStats(long activeCount, int numPart, double interactions, int numNodes,
            double nodeCapacity, double walkSeconds, double buildSeconds, int exported, int iterations,
            double commSeconds, double imbalanceSeconds) {
    }

    /**
     * What a restart file keeps of the solver.
     *
     * @param numForcesSinceLastDomainDecomp {@code All.NumForcesSinceLastDomainDecomp}
     * @param relativeCriterionActive whether C has set {@code All.ErrTolTheta = 0}
     * @param tree the tree in use, with its top level
     */
    public record State(long numForcesSinceLastDomainDecomp, boolean relativeCriterionActive, Octree tree) {
    }

    private final Communicator c;
    /** The domain decomposition, or {@code null} in the single-process mode. */
    private final DomainDecomposition domain;
    private final Particles particles;
    private final Softening softening;
    private final Parameters params;
    private final boolean comoving;
    private final long totNumPart;
    private final int typeOfOpeningCriterion;
    private final double treeDomainUpdateFrequency;
    private final double treeAllocFactor;
    private final int bufferSizeMb;
    private final double g;
    /** Comoving term {@code 0.5 H^2 Omega0 / G}, added before G (gravity_tree). */
    private final double comovingFac;
    /** Vacuum-energy term {@code OmegaLambda H^2}, added after G in physical coordinates. */
    private final double lambdaFac;
    /** Potential term {@code -0.5 Omega0 H^2} of {@code compute_potential} (comoving). */
    private final double comovingPotFac;
    /** Potential term {@code -0.5 OmegaLambda H^2} of {@code compute_potential} (not comoving). */
    private final double lambdaPotFac;

    private Octree tree;
    private ForceWalk walk;
    /** The long-range (PM) force of a TreePM run, or {@code null} for the plain tree. */
    private LongRange longRange;
    /** The PM time step of a TreePM run ({@code PM_Ti_begstep}, {@code PM_Ti_endstep}), or {@code null}. */
    private PmSteps pm;
    /** The short-range walk of a TreePM run ({@link #walk} itself), or {@code null}. */
    private TreeWalkShortRange shortRangeWalk;
    /** Number of {@link LongRange#force} calls so far (tests). */
    private int pmForceCount;
    private TreePotential potentialWalk;
    private DistributedGravity gravity;
    /**
     * Whether the C build defines {@code UNEQUALSOFTENINGS}, which sizes the export buffers
     * ({@link BunchSizes#force(int, boolean)}). {@code true} unless {@link #setUnequalSoftenings} says otherwise.
     */
    private boolean unequalSoftenings = true;
    /** The top level of the current tree, and the synchronisation of its top nodes. */
    private TopLevel top;
    private TreeSync treeSync;
    /** Receives the time of {@link TreeSync#updateHmax}; {@code null} if not timed. */
    private final CpuTimers timers;

    /** {@code All.NumForcesSinceLastDomainDecomp}; {@code long long} in C. */
    private long numForcesSinceLastDomainDecomp;
    /** {@code TreeReconstructFlag}; false in a resumed run, see {@link #restore}. */
    private boolean treeReconstructFlag = true;
    /** C sets {@code ErrTolTheta = 0} after the first pass with criterion 1. */
    private boolean relativeCriterionActive;
    /** The active particles of this rank in the last pass (local, unlike {@link PassStats#activeCount()}). */
    private int lastActiveCount;
    private int buildCount;
    private int passCount;
    private int decompositionCount;
    private int dynamicUpdateCount;
    /** The passes of the last {@link #computeAccelerations} call: one, or two in the first step. */
    private final PassStats[] lastPasses = new PassStats[2];
    private int lastPassCount;
    /** The time of the long-range force in the last {@link #computeAccelerations} call. */
    private double lastPmSeconds;

    /**
     * A single-process solver without domain decomposition: the particles are never
     * reordered and {@code TotNumPart} is {@code particles.count()}.
     *
     * @param timers receives the {@code PREDICT} time of {@link #updateHmax}; may be {@code null}
     */
    public GravitySolver(Parameters params, Units units, Softening softening, Particles particles,
            boolean comoving, CpuTimers timers) {
        this(new SerialCommunicator(), null, params, units, softening, particles, comoving, particles.count(),
                timers);
    }

    /**
     * A solver over the ranks of {@code c} that decomposes the domain with {@code domain}.
     *
     * @param c communicator of the run
     * @param domain the domain decomposition of the run, or {@code null} for the single-process
     *     mode (only with one rank)
     * @param particles this rank's particles
     * @param totNumPart {@code All.TotNumPart}, the number of particles over all ranks
     * @param timers receives the {@code PREDICT} time of {@link #updateHmax}; may be {@code null}
     */
    public GravitySolver(Communicator c, DomainDecomposition domain, Parameters params, Units units,
            Softening softening, Particles particles, boolean comoving, long totNumPart, CpuTimers timers) {
        this.timers = timers;
        if (domain == null && c.size() != 1) {
            throw new IllegalArgumentException("a solver on " + c.size() + " ranks needs a domain decomposition");
        }
        this.c = c;
        this.domain = domain;
        this.params = params;
        this.particles = particles;
        this.softening = softening;
        this.comoving = comoving;
        this.totNumPart = totNumPart;
        this.typeOfOpeningCriterion = params.getInt(Param.TypeOfOpeningCriterion);
        this.treeDomainUpdateFrequency = params.getDouble(Param.TreeDomainUpdateFrequency);
        this.treeAllocFactor = params.getDouble(Param.TreeAllocFactor);
        this.bufferSizeMb = params.getInt(Param.BufferSize);
        this.g = units.g();
        double hubble = units.hubble();
        this.comovingFac = 0.5 * hubble * hubble * params.getDouble(Param.Omega0) / g;
        this.lambdaFac = params.getDouble(Param.OmegaLambda) * hubble * hubble;
        this.comovingPotFac = -0.5 * params.getDouble(Param.Omega0) * hubble * hubble;
        this.lambdaPotFac = -0.5 * params.getDouble(Param.OmegaLambda) * hubble * hubble;
    }

    /**
     * The start-up decomposition of {@code init()} (init.c:135-137): sets the counter to
     * {@code 1 + TotNumPart * TreeDomainUpdateFrequency} (truncated to {@code long long}, as C) and
     * calls {@link #domainDecompositionCheck}, which therefore decomposes. Collective.
     */
    public void initialDecomposition() {
        forceDomainDecomposition();
        domainDecompositionCheck();
    }

    /**
     * Makes the next {@link #domainDecompositionCheck} decompose, by setting the counter to
     * {@code 1 + TotNumPart * TreeDomainUpdateFrequency} (truncated to {@code long long}, as C). It is the
     * forcing of {@code domain_Decomposition} at a PM step (domain.c:67-72) and of
     * {@code advance_and_find_timesteps} when the long-range kick is due (timestep.c:76-80, "we don't kick
     * the tree nodes in this case"): afterwards {@link #kickNodes} and {@link #prepareForDrift} leave the
     * tree alone. Local: no communication.
     */
    public void forceDomainDecomposition() {
        numForcesSinceLastDomainDecomp = (long) (1 + totNumPart * treeDomainUpdateFrequency);
    }

    /**
     * Sets whether the export buffers are sized as a C build with {@code UNEQUALSOFTENINGS}
     * ({@link BunchSizes#force(int, boolean)}); the default is {@code true}, the size of the 40-byte records Java
     * sends. It changes the number of export rounds, never the results.
     *
     * @throws IllegalStateException if called after the first tree build
     */
    public void setUnequalSoftenings(boolean unequal) {
        if (tree != null) {
            throw new IllegalStateException("setUnequalSoftenings must be called before the first tree build");
        }
        this.unequalSoftenings = unequal;
    }

    /** The records of an export buffer once the tree has been built ({@code BunchSizeForce}), 0 before. */
    public int exportBunchSize() {
        return gravity == null ? 0 : gravity.bunchSize();
    }

    /**
     * Makes this solver a TreePM solver ({@code PMGRID}): every later
     * {@link #computeAccelerations} first computes the long-range force with {@code lr}
     * ({@code long_range_force}, into {@link Particles#gravPM()}), and the tree passes use the
     * short-range walk ({@link TreeWalkShortRange} with {@link ShortRangeTable#force()}) with the
     * split scale of {@code lr}. As C with {@code PMGRID}, {@code gravity_tree} then adds
     * neither the comoving term nor the vacuum-energy term to {@code gravAccel}. In an isolated run both are in
     * {@code gravPM}, added by {@link LongRange#force}; in a periodic run they exist nowhere. {@code oldAcc} is
     * {@code |gravAccel + gravPM / G|} ({@link DistributedGravity#enablePm}). In an isolated run the
     * caller must have placed the mesh ({@link LongRange#initRegion()}) before the first force computation; in
     * a periodic one a decomposition, which wraps the particles into the box, must precede every PM computation.
     *
     * <p>Without {@link #setPmSteps} the PM force is computed on every {@link #computeAccelerations} call,
     * as if every step were a PM step (which is exact for step 0). With it, as C, only at
     * the PM steps, and the domain decomposition is forced there.
     *
     * @throws IllegalStateException if called after the first tree build, or twice
     */
    public void setLongRange(LongRange lr) {
        if (tree != null || longRange != null) {
            throw new IllegalStateException("setLongRange must be called once, before the first force computation");
        }
        this.longRange = lr;
    }

    /**
     * Gives this TreePM solver the PM time step: {@link #computeAccelerations} then computes the
     * long-range force only if {@code pm.isPmStep(tiCurrent)} (accel.c:35), and
     * {@link #domainDecompositionCheck(int)} forces the decomposition at a PM step (domain.c:67). The
     * object is shared: whoever advances the PM step ({@code TimeStepper}) does so on the same instance.
     * Without it the solver computes the PM force on every call.
     *
     * @throws IllegalStateException if no {@link LongRange} is set yet, if called after the first tree
     *     build, or twice
     */
    public void setPmSteps(PmSteps pm) {
        if (longRange == null) {
            throw new IllegalStateException("setPmSteps needs the LongRange: call setLongRange first");
        }
        if (tree != null || this.pm != null) {
            throw new IllegalStateException("setPmSteps must be called once, before the first force computation");
        }
        this.pm = pm;
    }

    /**
     * Computes the gravitational acceleration of the active particles
     * ({@code tiEndStep == tiCurrent}): {@code compute_accelerations(0)}. With
     * {@code TypeOfOpeningCriterion == 1} and {@code tiCurrent == 0} the pass is repeated, so
     * that the first step uses the relative criterion with the {@code oldAcc} of the first
     * (Barnes-Hut) pass. With a {@link LongRange} ({@link #setLongRange}) the long-range force is
     * computed once before the passes, at the PM steps only if {@link #setPmSteps} was called, else in every
     * call (see {@link #setLongRange}). Collective.
     *
     * @param time the current time or scale factor, used for the comoving softenings
     */
    public void computeAccelerations(int tiCurrent, double time) {
        lastPassCount = 0;
        lastPmSeconds = 0;
        if (longRange != null && (pm == null || pm.isPmStep(tiCurrent))) {
            // accel.c:34-42: long_range_force() before gravity_tree(), if PM_Ti_endstep == Ti_Current
            long tPm = CpuTimers.start();
            longRange.force();
            lastPmSeconds = CpuTimers.since(tPm);
            if (timers != null) {
                timers.add(CpuTimers.Category.PM, lastPmSeconds); // All.CPU_PM
            }
            pmForceCount++;
        }
        gravityTree(tiCurrent, time);
        if (typeOfOpeningCriterion == 1 && tiCurrent == 0) {
            gravityTree(tiCurrent, time);
        }
    }

    /**
     * The seconds the last {@link #computeAccelerations} call spent in the long-range force ({@code CPU_PM}), 0 if it
     * computed none. They are already charged to the {@code PM} timer; the caller that times the whole call must
     * leave them out of {@code GRAVITY}, which in C covers only the {@code gravity_tree} passes (accel.c:34-54).
     */
    public double lastPmSeconds() {
        return lastPmSeconds;
    }

    /** Number of {@code gravity_tree} passes in the last {@link #computeAccelerations} call. */
    public int lastPassCount() {
        return lastPassCount;
    }

    /** Diagnostics of pass {@code k} (0-based) of the last {@link #computeAccelerations} call. */
    public PassStats lastPass(int k) {
        if (k < 0 || k >= lastPassCount) {
            throw new IndexOutOfBoundsException(k);
        }
        return lastPasses[k];
    }

    /**
     * One {@code gravity_tree} pass: the distributed walk leaves the G-free sum plus the comoving
     * term in {@code gravAccel} and sets {@code oldAcc} ({@link DistributedGravity#compute}); here
     * only the factor {@code G} and, without comoving integration, the vacuum-energy term are
     * applied (gravtree.c:289-317). With PM the walk is the short-range one, with the current split
     * ({@code All.Asmth[0]}, {@code All.Rcut[0]}: in an isolated run the region may have been
     * placed anew by the retry of {@link LongRange#force}), and neither term is added here.
     */
    private void gravityTree(int tiCurrent, double time) {
        if (comoving) {
            softening.update(time, true);
        }
        double buildSeconds = buildTreeIfNeeded();
        if (shortRangeWalk != null) {
            shortRangeWalk.setSplit(longRange.asmth(), longRange.rcut());
        }

        final boolean useBarnesHut = !relativeCriterionActive;
        DistributedGravity.Result r = gravity.compute(tiCurrent, useBarnesHut);

        final int numPart = particles.count();
        final int[] tiEndStep = particles.tiEndStep();
        final double[] pos = particles.pos();
        final double[] gravAccel = particles.gravAccel();
        int active = 0;
        for (int i = 0; i < numPart; i++) {
            if (tiEndStep[i] != tiCurrent) {
                continue;
            }
            active++;
            for (int j = 0; j < 3; j++) {
                gravAccel[3 * i + j] *= g;
            }
            if (!comoving && longRange == null) {
                for (int j = 0; j < 3; j++) {
                    gravAccel[3 * i + j] += lambdaFac * pos[3 * i + j];
                }
            }
        }
        if (typeOfOpeningCriterion == 1) {
            relativeCriterionActive = true;
        }
        lastActiveCount = active;
        passCount++;
        lastPasses[lastPassCount++] = new PassStats(r.nTotal(), numPart, r.interactions(), tree.numNodes(),
                treeAllocFactor * particles.capacity(), r.walkSeconds(), buildSeconds, r.nExport(), r.iterations(),
                r.commSeconds(), r.imbalanceSeconds());
    }

    /**
     * Builds the tree if {@code TreeReconstructFlag} is set ({@code force_treebuild}): below the top
     * level of the last decomposition, or a single leaf without decomposition, followed by the
     * exchange of the top-leaf moments ({@code force_update_pseudoparticles}). Collective.
     *
     * @return the seconds spent building it, 0 if the tree was kept
     */
    private double buildTreeIfNeeded() {
        if (!treeReconstructFlag) {
            return 0;
        }
        long tBuild = CpuTimers.start();
        int numPart = particles.count();
        TopLevel newTop = domain == null ? TopLevel.single(particles, numPart)
                : TopLevel.of(domain.extent(), domain.topTree(), domain.split(), c.rank());
        if (tree == null) {
            useTree(Octree.build(particles, softening, numPart, treeAllocFactor, newTop));
        } else {
            tree.rebuild(particles, numPart, newTop);
            gravity.rebind(newTop);
        }
        if (newTop != top) {
            top = newTop;
            treeSync = new TreeSync(c, tree, top, softening, timers);
        }
        treeSync.updatePseudoParticles();
        buildCount++;
        treeReconstructFlag = false;
        return CpuTimers.since(tBuild);
    }

    /** Makes {@code t} the tree of the run and creates the walks and the export buffers on it. */
    private void useTree(Octree t) {
        tree = t;
        if (longRange == null) {
            walk = new TreeWalk(tree, particles, softening, params, g, comoving);
        } else {
            shortRangeWalk = new TreeWalkShortRange(tree, particles, softening, params, g, ShortRangeTable.force());
            walk = shortRangeWalk;
        }
        potentialWalk = new TreePotential(tree, particles, softening, params, g);
        // with PMGRID the tree adds no comoving term (gravtree.c:291-302 is compiled out): an isolated run has it
        // in gravPM, a periodic run has none
        gravity = new DistributedGravity(c, tree, tree.topLevel(), walk, potentialWalk, particles, bufferSizeMb,
                comoving && longRange == null ? comovingFac : 0.0, unequalSoftenings);
        if (longRange != null) {
            gravity.enablePm(g);
        }
    }

    /**
     * Writes the {@link State}: the tree is saved as it is, since it is reused, drifted and kicked, until the next
     * decomposition. Local. To be called after the kick of a step, when no reconstruction is pending.
     *
     * @throws IllegalStateException if there is no up-to-date tree or no domain decomposition
     */
    public void writeState(DataOutput out) throws IOException {
        if (domain == null || tree == null || treeReconstructFlag) {
            throw new IllegalStateException("the gravity can be saved only after a step with a domain decomposition");
        }
        out.writeLong(numForcesSinceLastDomainDecomp);
        out.writeBoolean(relativeCriterionActive);
        tree.writeState(out);
    }

    /**
     * Reads what {@link #writeState} wrote. Local.
     *
     * @param particles the particles, already read
     * @param softening the softenings of this run, updated to the saved time
     * @param treeAllocFactor {@code TreeAllocFactor} of this run
     * @param top the top level of the saved decomposition
     */
    public static State readState(DataInput in, Particles particles, Softening softening, double treeAllocFactor,
            TopLevel top) throws IOException {
        return new State(in.readLong(), in.readBoolean(),
                Octree.readState(in, particles, softening, treeAllocFactor, top));
    }

    /**
     * Continues with the saved tree instead of building one: as C on a restart, {@code TreeReconstructFlag} is false.
     * After {@link #setUnequalSoftenings}, {@link #setLongRange} and {@link #setPmSteps}. Local.
     *
     * @param s read with the particles and the softenings of this solver
     * @throws IllegalStateException without a domain decomposition, or if there is a tree already
     */
    public void restore(State s) {
        if (domain == null || tree != null) {
            throw new IllegalStateException("only a new solver with a domain decomposition can be restored");
        }
        numForcesSinceLastDomainDecomp = s.numForcesSinceLastDomainDecomp();
        relativeCriterionActive = s.relativeCriterionActive();
        useTree(s.tree());
        top = tree.topLevel();
        treeSync = new TreeSync(c, tree, top, softening, timers);
        treeReconstructFlag = false;
    }

    /**
     * Computes the gravitational potential of all the local particles with the tree
     * ({@code compute_potential}, non-periodic, without PM), in {@code potential[0..count-1]}.
     * Called at the energy statistics when {@code COMPUTE_POTENTIAL_ENERGY} is set, right after
     * {@link #computeAccelerations}, so the current tree is used; it is built first only if a
     * reconstruction is pending, as in C. The opening criterion is that of the last force pass
     * (relative after the first pass with {@code TypeOfOpeningCriterion == 1}). Does not change
     * the reuse counter, the forces or {@code oldAcc}. Collective.
     *
     * <p>Each value is {@code G * (tree sum + m / SofteningTable)}, plus
     * {@code -0.5 Omega0 H^2 r^2} if comoving or {@code -0.5 OmegaLambda H^2 r^2} otherwise. The
     * values belong to the current particle order: they are invalid after the next decomposition.
     *
     * @param time the current time or scale factor, used for the comoving softenings
     * @return the seconds spent building the tree, 0 if it was kept
     * @throws RankLocalException if {@code potential} is shorter than the local particle count
     * @throws IllegalStateException with a {@link LongRange} (the PM potential is not ported)
     */
    public double computePotential(double time, double[] potential) {
        if (longRange != null) {
            throw new IllegalStateException("the potential of a PMGRID run is not supported yet");
        }
        if (comoving) {
            softening.update(time, true);
        }
        double buildSeconds = buildTreeIfNeeded();
        final boolean useBarnesHut = !relativeCriterionActive;
        gravity.computePotential(useBarnesHut, potential);
        final int numPart = particles.count();
        final double[] mass = particles.mass();
        final byte[] type = particles.type();
        for (int i = 0; i < numPart; i++) {
            // remove the self-potential
            potential[i] = (potential[i] + mass[i] / softening.table(type[i])) * g;
        }
        final double[] pos = particles.pos();
        final double fac = comoving ? comovingPotFac : lambdaPotFac;
        if (comoving || fac != 0) {
            for (int i = 0; i < numPart; i++) {
                double x = pos[3 * i];
                double y = pos[3 * i + 1];
                double z = pos[3 * i + 2];
                potential[i] += fac * (x * x + y * y + z * z);
            }
        }
        return buildSeconds;
    }

    /**
     * The last branch of {@code move_particles} (predict.c:78-87), taken only if the tree is not
     * going to be rebuilt: moves the node centers of mass with the node velocities
     * ({@link Octree#driftNodes}), enlarges the node sizes so that they contain their particles
     * again and exchanges the top-leaf lengths ({@code force_update_len},
     * {@link TreeSync#updateLengths}), and exchanges the top-leaf moments
     * ({@code force_update_pseudoparticles}, {@link TreeSync#updatePseudoParticles}). Call it after
     * the particles have been drifted by {@code vel * dtDrift}. Does nothing before the first tree
     * build. Collective (the decision depends only on global quantities).
     */
    public void prepareForDrift(double dtDrift) {
        if (tree == null || !treeWillBeKept()) {
            return;
        }
        tree.driftNodes(dtDrift);
        treeSync.updateLengths();
        treeSync.updatePseudoParticles();
        dynamicUpdateCount++;
    }

    /**
     * Adds the velocity change {@code dv} of local particle {@code i} to the velocities of its
     * parent nodes, weighted by mass, if the tree is not going to be rebuilt (the node kick at the
     * end of {@code advance_and_find_timesteps}, {@link Octree#kickNodes}). Does nothing before the
     * first tree build. Local: no communication.
     */
    public void kickNodes(int i, double dvx, double dvy, double dvz) {
        if (tree == null || !treeWillBeKept()) {
            return;
        }
        tree.kickNodes(i, dvx, dvy, dvz);
    }

    /**
     * Whether the tree will be kept in the next {@link #domainDecompositionCheck}, as tested by
     * {@code move_particles} and {@code advance_and_find_timesteps}. C uses {@code <} here and
     * {@code >} in {@code domain_Decomposition}: at exact equality neither the nodes are updated
     * nor the tree is rebuilt. This is reproduced.
     */
    boolean treeWillBeKept() {
        return numForcesSinceLastDomainDecomp < totNumPart * treeDomainUpdateFrequency;
    }

    /**
     * The condition of {@code domain_Decomposition} (domain.c:76): if more than
     * {@code TotNumPart * TreeDomainUpdateFrequency} forces were computed since the last
     * decomposition, resets the counter, decomposes the domain (with a domain decomposition) and
     * marks the tree for reconstruction. Collective: the decision is the same on every rank.
     *
     * @return whether the domain was decomposed (or, without decomposition, the tree marked for
     *     reconstruction)
     */
    public boolean domainDecompositionCheck() {
        if (numForcesSinceLastDomainDecomp > totNumPart * treeDomainUpdateFrequency) {
            numForcesSinceLastDomainDecomp = 0;
            treeReconstructFlag = true;
            if (domain != null) {
                domain.decompose(particles);
            }
            decompositionCount++;
            return true;
        }
        return false;
    }

    /**
     * {@code domain_Decomposition} at {@code tiCurrent} (domain.c:67-72): at a PM step
     * ({@code PM_Ti_endstep == Ti_Current}) the decomposition is forced, "to make sure that the
     * particles are wrapped into the box", then as {@link #domainDecompositionCheck()}. Without
     * {@link #setPmSteps} it is the same as the check without argument. Collective.
     */
    public boolean domainDecompositionCheck(int tiCurrent) {
        if (pm != null && pm.isPmStep(tiCurrent)) {
            forceDomainDecomposition();
        }
        return domainDecompositionCheck();
    }

    /**
     * Adds the global number of particles that will be active in this step
     * ({@code NumForceUpdate} summed over the ranks).
     */
    public void addForces(long n) {
        numForcesSinceLastDomainDecomp += n;
    }

    /**
     * Number of decompositions so far (with a domain decomposition, the start-up one included), or
     * of tree reconstructions decided by {@link #domainDecompositionCheck} without one.
     */
    public int decompositionCount() {
        return decompositionCount;
    }

    /** Number of dynamic tree updates so far: {@link #prepareForDrift} calls that kept the tree. */
    public int dynamicUpdateCount() {
        return dynamicUpdateCount;
    }

    /**
     * Number of active particles of this rank in the last pass (local; the global count is
     * {@link PassStats#activeCount()}).
     */
    public int lastActiveCount() {
        return lastActiveCount;
    }

    /** Number of tree builds so far. */
    int buildCount() {
        return buildCount;
    }

    /** Number of {@code gravity_tree} passes so far. */
    int passCount() {
        return passCount;
    }

    /** Number of long-range force computations so far (0 without a {@link LongRange}). */
    int pmForceCount() {
        return pmForceCount;
    }

    /** The long-range force of a TreePM solver, or {@code null}. */
    public LongRange longRange() {
        return longRange;
    }

    /**
     * Raises the gas {@code hmax} of every tree node to the smoothing lengths now in the particles
     * ({@code force_update_hmax}), exchanging the top-leaf values between the ranks. Collective.
     * Required after every tree rebuild and after every density pass, before any read of
     * {@code hmax} (rebuilds do not carry it over for the remote top leaves, and density changes
     * {@code hsml}).
     *
     * @throws RankLocalException if the gravity tree has not been built yet
     */
    public void updateHmax() {
        if (treeSync == null) {
            throw new RankLocalException("updateHmax before the gravity tree was built");
        }
        treeSync.updateHmax(particles);
    }

    /**
     * The current tree (the live object, rebuilt in place), or {@code null} before the first pass.
     */
    public Octree tree() {
        return tree;
    }
}
