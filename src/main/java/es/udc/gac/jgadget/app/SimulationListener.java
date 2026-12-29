// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (run.c), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.app;

import es.udc.gac.jgadget.gravity.GravitySolver;
import java.io.IOException;

/**
 * Hooks of the main loop ({@link Simulation#run}), used by the log files, the force dumps and
 * the snapshots. All methods do nothing by default. An {@link IOException} thrown by a hook stops
 * the run and is propagated by {@link Simulation#run}.
 *
 * <p>During a hook, the getters of the {@link Simulation} ({@code particles()}, {@code tiCurrent()},
 * {@code time()}, ...) describe the state at that point of the step.
 */
public interface SimulationListener {

    /** No-op listener. */
    SimulationListener NONE = new SimulationListener() { };

    /**
     * The system has been drifted to the new synchronization point, before the force
     * computation ({@code every_timestep_stuff}).
     *
     * @param step {@code All.NumCurrentTiStep}, 0 for the first step
     * @param time {@code All.Time}
     * @param timeStep {@code All.TimeStep}, the time advanced by the drift
     */
    default void stepBegin(int step, double time, double timeStep) throws IOException {
    }

    /**
     * The domain has just been decomposed by the {@code domain_Decomposition} of the step, before
     * the force computation ({@link Simulation#domainStatsMessage()} describes it). Only in parallel
     * runs (the collective {@code create}); not called for the start-up decomposition done by
     * {@code create}.
     */
    default void domainDecomposition(int step) throws IOException {
    }

    /**
     * One {@code gravity_tree} pass has been done (its {@code timings.txt} record). Called after
     * the force computation of the step, once per pass, before {@link #afterForces}: twice in
     * the first step with {@code TypeOfOpeningCriterion 1}. In parallel runs it is called on
     * every rank alike, so an implementation may be collective ({@link RunLogs} is).
     */
    default void gravityPass(int step, double time, double timeStep, GravitySolver.PassStats pass)
            throws IOException {
    }

    /** The accelerations of the active particles of this step have been computed. */
    default void afterForces(int step, int tiCurrent, double time) throws IOException {
    }

    /**
     * The energy statistics are due ({@code energy_statistics}), after the force computation and
     * before the kick.
     */
    default void energyStatistics(double time, Statistics.SystemState state) throws IOException {
    }

    /**
     * A snapshot must be written now ({@code savepositions}): either an output time reached while
     * drifting (the particles are at {@code tiCurrent}, which is not a synchronization point in
     * general), or the final snapshot after the loop.
     *
     * @param number the snapshot number ({@code All.SnapshotFileCount}), starting at 0
     */
    default void snapshotDue(int number, int tiCurrent, double time) throws IOException {
    }

    /**
     * The restart files must be written now ({@code restart(0)}): after the kick of a step, when
     * {@link es.udc.gac.jgadget.restart.StopControl} asks for it, or after the loop, before the final snapshot. What
     * belongs in them of the simulation is what {@link Simulation#writeState} writes at this moment. Called on every
     * rank alike, so an implementation is collective.
     */
    default void restartDue() throws IOException {
    }
}
