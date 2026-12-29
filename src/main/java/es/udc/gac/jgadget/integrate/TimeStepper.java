// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (timestep.c), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.integrate;

import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA;
import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA_MINUS1;
import static es.udc.gac.jgadget.units.PhysicalConstants.TIMEBASE;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.comm.ReduceOp;
import es.udc.gac.jgadget.comm.SerialCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.cosmology.Cosmology;
import es.udc.gac.jgadget.cosmology.DriftKickTables;
import es.udc.gac.jgadget.cosmology.Timeline;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.units.Units;
import java.util.Arrays;
import java.util.Locale;
import java.util.function.DoubleSupplier;

/**
 * Individual particle time steps and the velocity kick ({@code get_timestep} and
 * {@code advance_and_find_timesteps} of {@code timestep.c}).
 *
 * <p>Scope: gravity and gas (the first {@code gasCount} particles, {@code Type == 0}): for gas the
 * hydrodynamical acceleration enters the acceleration criterion, the Courant condition limits the
 * step, the kick adds the hydro part, and {@code VelPred} and the entropy (with its limits and the
 * {@code MinEgySpec} floor) are updated. With {@link #setPm} the TreePM ({@code PMGRID}) terms are
 * added: {@code GravPM} enters the acceleration criterion, {@code asmth} bounds the displacement
 * constraint, the domain decomposition is forced at the end of a PM step, and the long-range kick
 * is applied to all local particles (timestep.c:62-80, 346-380, 442, 622-630). With gas,
 * {@code VelPred} also takes the long-range force: in the kick of an active particle, and in its
 * recomputation for every gas particle after the long-range kick (timestep.c:294, 375-402). Not
 * handled: {@code PLACEHIGHRESREGION} (a second {@code asmth}),
 * {@code FLEXSTEPS}, {@code PSEUDOSYMMETRIC}, {@code MAKEGLASS}, {@code ADAPTIVE_GRAVSOFT_FORGAS},
 * {@code CONDUCTION}; only {@code TypeOfTimestepCriterion == 0}. {@code SYNCHRONIZATION} is always
 * on (see {@code BuildOptions}).
 *
 * <p>As in C, the half kick that closes a particle's previous step and the half kick that opens
 * its new step are applied as one kick, from the middle of the old step to the middle of the new
 * one. At {@code Ti_Current == 0} the old step is empty, so this is only the opening half kick; at
 * {@code Ti_Current == TIMEBASE} the new step is empty, so it is only the closing one.
 *
 * <p>The softening table must be current ({@link Softening#update}) when the step is assigned.
 *
 * <p>With several ranks every rank kicks its own particles. The only collective part is the
 * comoving displacement constraint ({@code find_dt_displacement_constraint}, reductions over the
 * ranks), taken when the step is a full step ({@code Flag_FullStep}, a global flag that the caller
 * passes to {@link #advanceAndFindTimesteps(int, boolean)}). The time-step failures
 * ({@code endrun} 818 and 888) are found by one rank for one particle and throw
 * {@link RankLocalException}.
 */
public final class TimeStepper {

    private static final int NTYPES = 6;

    private final Communicator c;
    private final Timeline timeline;
    private final Softening softening;
    private final Cosmology cosmology;
    private final DriftKickTables tables;
    private final Particles particles;
    private final boolean comoving;
    private final double timebaseInterval;
    private final int typeOfTimestepCriterion;
    private final double errTolIntAccuracy;
    private final double maxSizeTimestep;
    private final double minSizeTimestep;
    private final double maxRmsDisplacementFac;
    private final double omegaBaryon;
    private final double g;
    /** {@code All.CourantFac}. */
    private final double courantFac;
    /** {@code All.MinEgySpec}: the entropy floor is applied only when it is not 0. */
    private final double minEgySpec;

    private NodeKicker nodeKicker = NodeKicker.NONE;

    /** The long-range (PM) step; {@code null} in runs without {@code PMGRID}. */
    private PmSteps pm;
    /** {@code All.Asmth[0]}; only used when {@link #pm} is set. */
    private DoubleSupplier asmth;
    /** Forces the domain decomposition and tree rebuild at the next force computation. */
    private Runnable forceDecomposition;

    /** {@code fac1 = 1/a^2}, converts the comoving acceleration to a physical one. */
    private double fac1 = 1;
    /** {@code fac2 = 1/a^(3 GAMMA - 2)}, converts the comoving hydro acceleration to a physical one. */
    private double fac2 = 1;
    /** {@code fac3 = a^(3 (1 - GAMMA) / 2)}, converts the comoving signal velocity to a physical one. */
    private double fac3 = 1;
    /** {@code a3inv = 1/a^3} in the comoving case, else 1. */
    private double a3inv = 1;
    /** {@code hubble_a = H(a)} in the comoving case, else 1. */
    private double hubbleA = 1;
    /** {@code atime = a} in the comoving case, else 1. */
    private double atime = 1;
    /**
     * {@code dt_displacement}: 0 means "not yet computed" (as the C static). In the Newtonian case
     * {@code find_dt_displacement_constraint} always yields {@code MaxSizeTimestep}, so it is set
     * here and {@link #timestep} can be used before the first {@link #advanceAndFindTimesteps}.
     *
     * <p>Not saved in the restart files, as in C: a resumed comoving run computes it again in its first step, even if
     * that is not a full step, and may then choose other time steps than an uninterrupted run.
     */
    private double dtDisplacement;

    private final double[] vSum = new double[NTYPES];
    private final double[] minMass = new double[NTYPES];
    private final long[] typeCount = new long[NTYPES];
    private final double[] vSumGlobal = new double[NTYPES];
    private final double[] minMassGlobal = new double[NTYPES];
    private final long[] typeCountGlobal = new long[NTYPES];

    /**
     * A single-process time stepper: {@link #TimeStepper(Communicator, Parameters, Timeline,
     * Softening, Cosmology, DriftKickTables, Particles)} with a {@link SerialCommunicator}.
     */
    public TimeStepper(Parameters params, Timeline timeline, Softening softening, Cosmology cosmology,
            DriftKickTables tables, Particles particles) {
        this(new SerialCommunicator(), params, timeline, softening, cosmology, tables, particles);
    }

    /**
     * @param c communicator of the run, used by the comoving displacement constraint
     * @param cosmology background cosmology; only used (and required) when the timeline is comoving
     * @param tables drift/kick tables; only used (and required) when the timeline is comoving
     * @param particles this rank's particles
     */
    public TimeStepper(Communicator c, Parameters params, Timeline timeline, Softening softening,
            Cosmology cosmology, DriftKickTables tables, Particles particles) {
        this.c = c;
        this.timeline = timeline;
        this.softening = softening;
        this.cosmology = cosmology;
        this.tables = tables;
        this.particles = particles;
        this.comoving = timeline.comoving();
        if (comoving && (cosmology == null || tables == null)) {
            throw new IllegalArgumentException("comoving integration needs a cosmology and drift/kick tables");
        }
        this.timebaseInterval = timeline.timebaseInterval();
        this.typeOfTimestepCriterion = params.getInt(Param.TypeOfTimestepCriterion);
        this.errTolIntAccuracy = params.getDouble(Param.ErrTolIntAccuracy);
        this.maxSizeTimestep = params.getDouble(Param.MaxSizeTimestep);
        this.minSizeTimestep = params.getDouble(Param.MinSizeTimestep);
        this.maxRmsDisplacementFac = params.getDouble(Param.MaxRMSDisplacementFac);
        this.omegaBaryon = params.getDouble(Param.OmegaBaryon);
        Units units = Units.from(params);
        this.g = units.g();
        this.courantFac = params.getDouble(Param.CourantFac);
        this.minEgySpec = units.minEgySpec();
        this.dtDisplacement = comoving ? 0 : maxSizeTimestep;
    }

    /**
     * Sets the receiver of the per-particle kicks (normally {@code GravitySolver::kickNodes},
     * which itself checks whether the tree will be reused). The default is a no-op.
     */
    public void setNodeKicker(NodeKicker kicker) {
        this.nodeKicker = kicker == null ? NodeKicker.NONE : kicker;
    }

    /**
     * Enables the TreePM terms of the step (see the class comment). Call once, before the first
     * step. Without it nothing of the PM part is done.
     *
     * @param pm the long-range step; its {@link PmSteps#advance} is called here, at the end of
     *     every PM step
     * @param asmth {@code All.Asmth[0]}, the split scale ({@code LongRange.asmth()})
     * @param forceDecomposition makes the next force computation redo the domain decomposition and
     *     the tree ({@code GravitySolver::forceDomainDecomposition}); called at the start of a PM
     *     step, before the particles are kicked, because the tree nodes are not kicked then
     */
    public void setPm(PmSteps pm, DoubleSupplier asmth, Runnable forceDecomposition) {
        this.pm = pm;
        this.asmth = asmth;
        this.forceDecomposition = forceDecomposition;
    }

    /**
     * {@code get_timestep(p, &aphys, 0)}: the maximum allowed integer time step of particle
     * {@code i}, not yet rounded to a power of two. Uses the time factors of the last
     * {@link #advanceAndFindTimesteps} call (Newtonian: all 1).
     *
     * @throws RankLocalException as {@code endrun(888)} if the step is below
     *     {@code MinSizeTimestep} or the criterion is not 0 (rejected earlier by
     *     {@code Parameters.validate}), and as {@code endrun(818)} if the integer step is not in
     *     {@code (0, TIMEBASE)}: checks of one particle, made by its rank alone
     */
    public int timestep(int i) {
        final double[] acc = particles.gravAccel();
        double ax = fac1 * acc[3 * i];
        double ay = fac1 * acc[3 * i + 1];
        double az = fac1 * acc[3 * i + 2];
        if (pm != null) {
            final double[] gravPm = particles.gravPM();
            ax += fac1 * gravPm[3 * i];
            ay += fac1 * gravPm[3 * i + 1];
            az += fac1 * gravPm[3 * i + 2];
        }
        final boolean isGas = i < particles.gasCount();
        if (isGas) {
            final double[] hydro = particles.hydroAccel();
            ax += fac2 * hydro[3 * i];
            ay += fac2 * hydro[3 * i + 1];
            az += fac2 * hydro[3 * i + 2];
        }
        double ac = Math.sqrt(ax * ax + ay * ay + az * az); // physical acceleration
        if (ac == 0) {
            ac = 1.0e-30;
        }
        if (typeOfTimestepCriterion != 0) {
            throw new RankLocalException("unsupported TypeOfTimestepCriterion "
                    + typeOfTimestepCriterion + " (only 0 is implemented; Gadget-2 endrun 888)");
        }
        final int type = particles.type()[i];
        double dt = Math.sqrt(2 * errTolIntAccuracy * atime * softening.table(type) / ac);

        if (isGas) {
            // csnd of C is computed there but unused: not ported. MaxSignalVel == 0 gives an
            // infinite (or, with Hsml == 0, NaN) dt_courant, which the comparison ignores.
            final double hsml = particles.hsml()[i];
            final double maxSignalVel = particles.maxSignalVel()[i];
            double dtCourant = comoving
                    ? 2 * courantFac * atime * hsml / (fac3 * maxSignalVel)
                    : 2 * courantFac * hsml / maxSignalVel;
            if (dtCourant < dt) {
                dt = dtCourant;
            }
        }

        dt *= hubbleA; // physical time step to d(ln a) in the comoving case

        if (dt >= maxSizeTimestep) {
            dt = maxSizeTimestep;
        }
        if (dt >= dtDisplacement) {
            dt = dtDisplacement;
        }
        if (dt < minSizeTimestep) {
            throw new RankLocalException(String.format(Locale.ROOT,
                    "Timestep wants to be below the limit `MinSizeTimestep' (%g): Part-ID=%d dt=%g ac=%g"
                            + " xyz=(%g|%g|%g) (Gadget-2 endrun 888)",
                    minSizeTimestep, Integer.toUnsignedLong(particles.id()[i]), dt, ac,
                    particles.pos()[3 * i], particles.pos()[3 * i + 1], particles.pos()[3 * i + 2]));
        }

        int tiStep = (int) (dt / timebaseInterval);
        if (!(tiStep > 0 && tiStep < TIMEBASE)) {
            throw new RankLocalException(String.format(Locale.ROOT,
                    "A timestep of size zero was assigned on the integer timeline: Part-ID=%d dt=%g"
                            + " tibase=%g ti_step=%d ac=%g xyz=(%g|%g|%g) tree=(%g|%g|%g)"
                            + " (Gadget-2 endrun 818)",
                    Integer.toUnsignedLong(particles.id()[i]), dt, timebaseInterval, tiStep, ac,
                    particles.pos()[3 * i], particles.pos()[3 * i + 1], particles.pos()[3 * i + 2],
                    acc[3 * i], acc[3 * i + 1], acc[3 * i + 2]));
        }
        return tiStep;
    }

    /**
     * {@link #advanceAndFindTimesteps(int, boolean)} on one process, with {@code Flag_FullStep}
     * computed from the local particles (with {@link #setPm}, a PM step is a full step too:
     * run.c:176-180).
     */
    public void advanceAndFindTimesteps(int tiCurrent) {
        final int n = particles.count();
        final int[] tiEnd = particles.tiEndStep();
        boolean fullStep = true;
        for (int i = 0; i < n; i++) {
            if (tiEnd[i] != tiCurrent) {
                fullStep = false;
                break;
            }
        }
        if (pm != null) {
            fullStep = fullStep || pm.isPmStep(tiCurrent);
        }
        advanceAndFindTimesteps(tiCurrent, fullStep);
    }

    /**
     * {@code advance_and_find_timesteps}: for every local particle whose step ends at
     * {@code tiCurrent}, assigns a new power-of-two step and applies the combined kick with
     * {@code gravAccel} (and, for gas, {@code hydroAccel}, then {@code velPred}, {@code entropy}
     * and {@code dtEntropy}), then updates {@code tiBegStep}/{@code tiEndStep}. Collective in comoving
     * runs (the displacement constraint), where every rank must pass the same {@code fullStep}.
     *
     * <p>With {@link #setPm}: at a PM step end the decomposition is forced before the loop (as in
     * C, so that the kicks see that the tree will be rebuilt) and after the loop every local
     * particle gets the long-range kick, whether active or not, and every local gas particle,
     * active or not, has its {@code velPred} recomputed.
     *
     * @param fullStep {@code Flag_FullStep}: whether every particle of every rank is active (a PM
     *     step end must be flagged as a full step by the caller)
     * @throws RankLocalException for a time step that C rejects with {@code endrun} 818 or 888
     */
    public void advanceAndFindTimesteps(int tiCurrent, boolean fullStep) {
        final int n = particles.count();
        final int[] tiBeg = particles.tiBegStep();
        final int[] tiEnd = particles.tiEndStep();
        final double[] vel = particles.vel();
        final double[] acc = particles.gravAccel();
        final int nGas = particles.gasCount();
        final double[] hydro = particles.hydroAccel();
        final double[] velPred = particles.velPred();
        final double[] entropy = particles.entropy();
        final double[] dtEntropy = particles.dtEntropy();
        final double[] density = particles.density();

        if (comoving) {
            double a = timeline.time(tiCurrent);
            fac1 = 1 / (a * a);
            fac2 = 1 / Math.pow(a, 3 * GAMMA - 2);
            fac3 = Math.pow(a, 3 * (1 - GAMMA) / 2.0);
            a3inv = 1 / (a * a * a);
            hubbleA = cosmology.hubbleA(a);
            atime = a;
            if (fullStep || dtDisplacement == 0) {
                findDtDisplacementConstraint(hubbleA * a * a);
            }
        }

        if (pm != null && pm.isPmStep(tiCurrent)) {
            // timestep.c:76-80: the tree nodes are not kicked in this case, so rebuild next time
            forceDecomposition.run();
        }

        final double[] gravPm = particles.gravPM();
        // dt_gravkickB of the PM step that is current before the long-range kick (timestep.c:69-72)
        final double dtGravkickB = pm != null ? pm.gravKickPm(tiCurrent) : 0;

        for (int i = 0; i < n; i++) {
            if (tiEnd[i] != tiCurrent) {
                continue;
            }
            int tiStep = timestep(i);

            // make it a power 2 subdivision
            int tiMin = TIMEBASE;
            while (tiMin > tiStep) {
                tiMin >>= 1;
            }
            tiStep = tiMin;

            // SYNCHRONIZATION: the step may only grow if the particle stays aligned with it
            if (tiStep > tiEnd[i] - tiBeg[i]) {
                if ((TIMEBASE - tiEnd[i]) % tiStep > 0) {
                    tiStep = tiEnd[i] - tiBeg[i];
                }
            }

            if (tiCurrent == TIMEBASE) { // we here finish the last timestep
                tiStep = 0;
            }
            if (TIMEBASE - tiCurrent < tiStep) { // do not run beyond the end
                tiStep = TIMEBASE - tiCurrent;
            }

            int tstart = (tiBeg[i] + tiEnd[i]) / 2; // midpoint of old step
            int tend = tiEnd[i] + tiStep / 2; // midpoint of new step

            final boolean isGas = i < nGas;
            double dtGravkick;
            double dtEntr = 0;
            double dtHydrokick = 0;
            double dtGravkick2 = 0;
            double dtHydrokick2 = 0;
            if (comoving) {
                dtGravkick = tables.gravKickFactor(tstart, tend);
                if (isGas) {
                    dtEntr = (tend - tstart) * timebaseInterval;
                    dtHydrokick = tables.hydroKickFactor(tstart, tend);
                    dtGravkick2 = tables.gravKickFactor(tiEnd[i], tend);
                    dtHydrokick2 = tables.hydroKickFactor(tiEnd[i], tend);
                }
            } else {
                dtEntr = dtGravkick = dtHydrokick = (tend - tstart) * timebaseInterval;
                dtGravkick2 = dtHydrokick2 = (tend - tiEnd[i]) * timebaseInterval;
            }

            tiBeg[i] = tiEnd[i];
            tiEnd[i] = tiBeg[i] + tiStep;

            double dvx = acc[3 * i] * dtGravkick;
            double dvy = acc[3 * i + 1] * dtGravkick;
            double dvz = acc[3 * i + 2] * dtGravkick;
            vel[3 * i] += dvx;
            vel[3 * i + 1] += dvy;
            vel[3 * i + 2] += dvz;

            if (isGas) { // SPH stuff
                for (int j = 0; j < 3; j++) {
                    final int k = 3 * i + j;
                    // C increments Vel a second time (not Vel += dv as a whole)
                    vel[k] += hydro[k] * dtHydrokick;
                    velPred[k] = vel[k] - dtGravkick2 * acc[k] - dtHydrokick2 * hydro[k];
                    if (pm != null) {
                        velPred[k] += gravPm[k] * dtGravkickB;
                    }
                }
                dvx += hydro[3 * i] * dtHydrokick;
                dvy += hydro[3 * i + 1] * dtHydrokick;
                dvz += hydro[3 * i + 2] * dtHydrokick;

                // In case of cooling, prevent the entropy from decreasing by more than a factor 0.5
                if (dtEntropy[i] * dtEntr > -0.5 * entropy[i]) {
                    entropy[i] += dtEntropy[i] * dtEntr;
                } else {
                    entropy[i] *= 0.5;
                }

                if (minEgySpec != 0) {
                    double minentropy = minEgySpec * GAMMA_MINUS1 / Math.pow(density[i] * a3inv, GAMMA_MINUS1);
                    if (entropy[i] < minentropy) {
                        entropy[i] = minentropy;
                        dtEntropy[i] = 0;
                    }
                }

                // Do not 'overcool' when predicting over the next half step (at most ti_step/2).
                // Integer ti_step / 2 first. On the last step ti_step = 0, so dt_entr = 0 and the
                // test is false for Entropy >= 0: no division by zero.
                dtEntr = tiStep / 2 * timebaseInterval;
                if (entropy[i] + dtEntropy[i] * dtEntr < 0.5 * entropy[i]) {
                    dtEntropy[i] = -0.5 * entropy[i] / dtEntr;
                }
            }

            // if the tree is not going to be reconstructed, kick the parent nodes
            nodeKicker.kick(i, dvx, dvy, dvz);
        }

        if (pm != null && pm.isPmStep(tiCurrent)) { // timestep.c:346: need to do the long-range kick
            final double dtGravkick = pm.advance(tiCurrent, dtDisplacement);
            // the new PM step begins at tiCurrent, so this is minus the factor up to its midpoint
            final double dtGravkickBNew = pm.gravKickPm(tiCurrent);
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < 3; j++) {
                    vel[3 * i + j] += gravPm[3 * i + j] * dtGravkick;
                }
                if (i < nGas) {
                    recomputeVelPred(i, tiCurrent, dtGravkickBNew);
                }
            }
        }
    }

    /**
     * {@code VelPred} of gas particle {@code i} from the kicked velocity (timestep.c:383-401): back
     * from the middle of its step to {@code tiCurrent}, plus the long-range term.
     */
    private void recomputeVelPred(int i, int tiCurrent, double dtGravkickB) {
        final int beg = particles.tiBegStep()[i];
        final int mid = (beg + particles.tiEndStep()[i]) / 2;
        final double dtGravkickA;
        final double dtHydrokick;
        if (comoving) {
            dtGravkickA = tables.gravKickFactor(beg, tiCurrent) - tables.gravKickFactor(beg, mid);
            dtHydrokick = tables.hydroKickFactor(beg, tiCurrent) - tables.hydroKickFactor(beg, mid);
        } else {
            dtGravkickA = dtHydrokick = (tiCurrent - mid) * timebaseInterval;
        }
        final double[] vel = particles.vel();
        final double[] acc = particles.gravAccel();
        final double[] hydro = particles.hydroAccel();
        final double[] gravPm = particles.gravPM();
        final double[] velPred = particles.velPred();
        for (int j = 0; j < 3; j++) {
            final int k = 3 * i + j;
            velPred[k] = vel[k] + acc[k] * dtGravkickA + hydro[k] * dtHydrokick + gravPm[k] * dtGravkickB;
        }
    }

    /**
     * {@code find_dt_displacement_constraint}: in comoving runs, bounds the global step so that
     * the rms displacement of each particle type stays below {@code MaxRMSDisplacementFac} times
     * its mean interparticle separation (estimated from the minimum particle mass). Without
     * comoving integration it imposes nothing ({@code MaxSizeTimestep}). Collective: the sums of
     * {@code v^2}, the minimum masses and the counts per type are reduced over the ranks
     * ({@code MPI_Allreduce} SUM and MIN, {@code MPI_Allgather} of the counts, timestep.c:592-601);
     * a rank without particles of a type contributes 0, {@code 1e30} and 0.
     *
     * @param hfac {@code a^2 H(a)}
     */
    private void findDtDisplacementConstraint(double hfac) {
        dtDisplacement = maxSizeTimestep;
        if (!comoving) {
            return;
        }
        Arrays.fill(vSum, 0);
        Arrays.fill(minMass, 1.0e30);
        Arrays.fill(typeCount, 0);
        final int n = particles.count();
        final double[] vel = particles.vel();
        final double[] mass = particles.mass();
        final byte[] type = particles.type();
        for (int i = 0; i < n; i++) {
            int t = type[i];
            vSum[t] += vel[3 * i] * vel[3 * i] + vel[3 * i + 1] * vel[3 * i + 1] + vel[3 * i + 2] * vel[3 * i + 2];
            if (minMass[t] > mass[i]) {
                minMass[t] = mass[i];
            }
            typeCount[t]++;
        }
        c.allreduce(vSum, vSumGlobal, NTYPES, ReduceOp.SUM);
        c.allreduce(minMass, minMassGlobal, NTYPES, ReduceOp.MIN);
        c.allreduce(typeCount, typeCountGlobal, NTYPES, ReduceOp.SUM);
        final double asmthNow = pm != null ? asmth.getAsDouble() : 0;
        final double hubble = cosmology.hubble();
        final double rhoCrit = 3 * hubble * hubble / (8 * Math.PI * g);
        for (int t = 0; t < NTYPES; t++) {
            if (typeCountGlobal[t] > 0) {
                double omega = t == 0 ? omegaBaryon : cosmology.omega0() - omegaBaryon;
                double dmean = Math.pow(minMassGlobal[t] / (omega * rhoCrit), 1.0 / 3);
                double dt = maxRmsDisplacementFac * hfac * dmean / Math.sqrt(vSumGlobal[t] / typeCountGlobal[t]);
                if (pm != null && asmthNow < dmean) { // timestep.c:622-630, the PMGRID cap
                    dt = maxRmsDisplacementFac * hfac * asmthNow / Math.sqrt(vSumGlobal[t] / typeCountGlobal[t]);
                }
                if (dt < dtDisplacement) {
                    dtDisplacement = dt;
                }
            }
        }
    }
}
