// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.app;

import static es.udc.gac.jgadget.units.PhysicalConstants.TIMEBASE;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.BuildOptions;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterException;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.cosmology.Timeline;
import es.udc.gac.jgadget.gravity.tree.Octree;
import es.udc.gac.jgadget.gravity.tree.TreeStates;
import es.udc.gac.jgadget.integrate.PmSteps;
import es.udc.gac.jgadget.integrate.SyncPoint;
import es.udc.gac.jgadget.io.GadgetHeader;
import es.udc.gac.jgadget.io.IcLoader;
import es.udc.gac.jgadget.io.LoadedIcs;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.restart.RestartFiles;
import es.udc.gac.jgadget.restart.RestartHeader;
import es.udc.gac.jgadget.restart.ResumeParameters;
import es.udc.gac.jgadget.restart.StopControl;
import es.udc.gac.jgadget.timing.CpuTimers;
import es.udc.gac.jgadget.timing.CpuTimers.Category;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.OptionalInt;
import java.util.function.UnaryOperator;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Saving a run and resuming it. Every state goes through {@link RestartFiles} one rank at a time
 * ({@code NumFilesWrittenInParallel = 1}), as in a real run.
 */
class ResumeTest {

    /** A step of {@link #rankWithoutParticles} that is not the end of a PM step. */
    private static final int SAVE_INSIDE_PM_STEP = 10;

    @TempDir
    Path dir;

    /** The initial conditions of one rank. */
    private interface Ics {
        LoadedIcs load(Communicator c, Parameters params) throws Exception;
    }

    private Parameters example(String name) throws Exception {
        return ParameterFile.parse(TestResources.path("params/" + name + ".param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/" + name + "_littleendian.dat").toString())
                .withOverride(Param.OutputDir, dir.toString())
                .withOverride(Param.BufferSize, "4");
    }

    /** Twelve steps of galaxy with snapshots and statistics at several of them. */
    private Parameters galaxy() throws Exception {
        return example("galaxy").withOverride(Param.TimeMax, "0.02").withOverride(Param.TimeBetSnapshot, "0.006")
                .withOverride(Param.TimeBetStatistics, "0.003");
    }

    private Parameters gassphere() throws Exception {
        return example("gassphere").withOverride(Param.TimeMax, "0.1875")
                .withOverride(Param.TimeBetSnapshot, "0.04").withOverride(Param.TimeBetStatistics, "0.03")
                .withOverride(Param.PartAllocFactor, "3");
    }

    /** Runs up to and including step {@code last}, recording what is reported from step {@code from} on. */
    private static List<String> run(Simulation sim, int last, int from) throws IOException {
        List<String> events = new ArrayList<>();
        sim.setMaxSteps(last);
        sim.run(new SimulationListener() {
            private void add(String what) {
                if (sim.step() >= from) {
                    events.add("step " + sim.step() + ": " + what);
                }
            }

            @Override
            public void stepBegin(int step, double time, double timeStep) {
                add("begin " + time + " " + timeStep);
            }

            @Override
            public void domainDecomposition(int step) {
                add("decomposition " + sim.domainStatsMessage());
            }

            @Override
            public void energyStatistics(double time, Statistics.SystemState state) {
                add("energy " + time + " " + state.energyTot());
            }

            @Override
            public void snapshotDue(int number, int tiCurrent, double time) {
                add("snapshot " + number + " " + tiCurrent + " " + time);
            }
        });
        return events;
    }

    private static void save(Communicator c, Parameters params, BuildOptions options, Simulation sim)
            throws IOException, ParameterException {
        RestartFiles.write(c, params, RestartHeader.of(c.size(), options, sim.step()), sim::writeState);
    }

    private static SimulationState load(Communicator c, Parameters given, BuildOptions options,
            UnaryOperator<Parameters> resumedParams) throws Exception {
        SimulationState[] state = new SimulationState[1];
        RestartFiles.read(c, given, options, (header, in) -> state[0] =
                SimulationState.read(c.rank(), header, options, resumedParams, in));
        return state[0];
    }

    /**
     * All that a later restart file would hold (it does not depend on the capacities), without the CPU times, which no
     * two runs share, and without the parameters, which come first.
     */
    private static byte[] comparableState(Simulation sim, Parameters params) throws IOException {
        sim.cpuTimers().restore(new double[Category.values().length]);
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        params.writeState(new DataOutputStream(bytes));
        int skip = bytes.size();
        bytes.reset();
        sim.writeState(new DataOutputStream(bytes));
        return Arrays.copyOfRange(bytes.toByteArray(), skip, bytes.size());
    }

    /** Every field of the local particles, by index and bit for bit. */
    private static void assertSameParticles(Particles p, Particles q, String what) {
        assertEquals(p.count(), q.count(), what + " count");
        assertEquals(p.gasCount(), q.gasCount(), what + " gas count");
        int n = p.count();
        int gas = p.gasCount();
        assertSame(vectors(p), vectors(q), 3 * n, what + " vector ");
        assertSame(new double[][] {p.mass(), p.gravCost(), p.oldAcc()},
                new double[][] {q.mass(), q.gravCost(), q.oldAcc()}, n, what + " scalar ");
        assertSame(gasScalars(p), gasScalars(q), gas, what + " gas scalar ");
        assertSame(new double[][] {p.hydroAccel(), p.velPred(), p.rot()},
                new double[][] {q.hydroAccel(), q.velPred(), q.rot()}, 3 * gas, what + " gas vector ");
        for (int i = 0; i < n; i++) {
            assertEquals(p.id()[i], q.id()[i], what + " id " + i);
            assertEquals(p.type()[i], q.type()[i], what + " type " + i);
            assertEquals(p.tiBegStep()[i], q.tiBegStep()[i], what + " tiBegStep " + i);
            assertEquals(p.tiEndStep()[i], q.tiEndStep()[i], what + " tiEndStep " + i);
        }
    }

    private static double[][] vectors(Particles p) {
        return new double[][] {p.pos(), p.vel(), p.gravAccel(), p.gravPM()};
    }

    private static double[][] gasScalars(Particles p) {
        return new double[][] {p.entropy(), p.density(), p.hsml(), p.pressure(), p.dtEntropy(), p.divVel(),
            p.curlVel(), p.dhsmlDensityFactor(), p.maxSignalVel(), p.left(), p.right(), p.numNgb()};
    }

    private static void assertSame(double[][] a, double[][] b, int n, String what) {
        for (int f = 0; f < a.length; f++) {
            for (int i = 0; i < n; i++) {
                assertEquals(Double.doubleToRawLongBits(a[f][i]), Double.doubleToRawLongBits(b[f][i]),
                        what + f + " at " + i);
            }
        }
    }

    /** The step to save at, the last step, and whether the case must reuse the saved tree. */
    private record Plan(int saveAfter, int last, boolean reusesTree) {
    }

    /**
     * Runs to {@code plan.last()} without stopping, and again stopping after {@code plan.saveAfter()}, saving, and
     * resuming; both must give the same events and end with the same state, bit for bit.
     *
     * @param resumedParams the parameters of the resumed run from the saved ones
     */
    private void assertResumedMatches(int np, Parameters params, BuildOptions options, Ics ics, Plan plan,
            UnaryOperator<Parameters> resumedParams) {
        ThreadCommunicator.run(np, c -> {
            String at = "np " + np + " rank " + c.rank();
            Simulation whole = Simulation.create(c, params, options, ics.load(c, params), new CpuTimers());
            List<String> wantEvents = run(whole, plan.last(), plan.saveAfter() + 1);

            Simulation first = Simulation.create(c, params, options, ics.load(c, params), new CpuTimers());
            run(first, plan.saveAfter(), 0);
            save(c, params, options, first);
            SimulationState state = load(c, params, options, resumedParams);
            if (plan.reusesTree()) {
                assertTrue(state.gravity.numForcesSinceLastDomainDecomp() > 0, "precondition: a counter to save");
                assertTrue(first.dynamicTreeUpdateCount() > 0, "precondition: the saved tree has been drifted");
            }
            Simulation resumed = Simulation.resume(c, state, options, new CpuTimers(), null);
            assertEquals(plan.saveAfter() + 1, resumed.step());
            TreeStates.assertSameTree(first.gravity().tree(), resumed.gravity().tree(), at + " when resumed");
            List<String> gotEvents = run(resumed, plan.last(), 0);
            if (plan.reusesTree()) {
                assertTrue(resumed.dynamicTreeUpdateCount() > 0, "precondition: the resumed run reuses the tree");
                assertTrue(resumed.decompositionCount() > 0, "precondition: and decomposes later");
            }

            assertEquals(wantEvents, gotEvents, at);
            assertSameParticles(whole.particles(), resumed.particles(), at);
            assertArrayEquals(comparableState(whole, params), comparableState(resumed, state.params()),
                    at + " state");
        });
    }

    /**
     * Stops where the counter is not zero and the next step keeps the tree, and goes on past the next decomposition:
     * with {@code TreeDomainUpdateFrequency = 3.5} the tree serves several steps.
     */
    @Test
    void resumedRunMatchesContinuous() throws Exception {
        for (int np : new int[] {1, 2}) {
            assertResumedMatches(np, galaxy().withOverride(Param.TreeDomainUpdateFrequency, "1.5"),
                    BuildOptions.parse("UNEQUALSOFTENINGS\nCOMPUTE_POTENTIAL_ENERGY\n", "test"), IcLoader::load,
                    new Plan(5, 11, true), p -> p);
            assertResumedMatches(np, gassphere().withOverride(Param.TreeDomainUpdateFrequency, "3.5"),
                    BuildOptions.none(), IcLoader::load, new Plan(5, 10, true), p -> p);
        }
    }

    /**
     * The tree is indexed with the capacities of the run, so with other ones every link must still lead to the same
     * place, the pseudo particles included (np > 1). The continuation is the same: the larger {@code MaxPart} does not
     * bind the decompositions of this run.
     */
    @Test
    void resumedRunWithOtherCapacitiesMatchesContinuous() throws Exception {
        assertResumedMatches(2, gassphere().withOverride(Param.TreeDomainUpdateFrequency, "3.5"),
                BuildOptions.none(), IcLoader::load, new Plan(5, 10, true),
                p -> p.withOverride(Param.PartAllocFactor, "3.7").withOverride(Param.TreeAllocFactor, "1.1"));
    }

    /**
     * {@code lcdm_gas}, periodic TreePM with comoving integration and gas, with the physical softenings bounded, so that
     * the softening table depends on the time ({@link TreeStates#assertSameTree} compares it).
     */
    @Test
    void resumedComovingRunMatchesContinuous() throws Exception {
        Parameters params = example("lcdm_gas").withOverride(Param.OutputListFilename,
                TestResources.path("params/outputs_lcdm_gas.txt").toString());
        for (Param max : new Param[] {Param.SofteningGasMaxPhys, Param.SofteningHaloMaxPhys}) {
            params = params.withOverride(max, "3");
        }
        assertTrue(params.getDouble(Param.SofteningHalo) * params.getDouble(Param.TimeBegin) > 3,
                "precondition: the bound applies");
        BuildOptions options = BuildOptions.parse("PERIODIC\nPMGRID=32\n", "test");
        assertResumedMatches(2, params, options, IcLoader::load, new Plan(1, 3, false), p -> p);
    }

    /**
     * The tree of the resumed run is the saved one, not one built from the particles: with gas (so {@code hmax} is not
     * zero), after it has been drifted and kicked, with other {@code PartAllocFactor} and {@code TreeAllocFactor}.
     */
    @Test
    void resumedTreeEqualsSavedTree() throws Exception {
        Parameters params = gassphere().withOverride(Param.TreeDomainUpdateFrequency, "3.5");
        BuildOptions options = BuildOptions.none();
        for (int np : new int[] {1, 2, 4}) {
            ThreadCommunicator.run(np, c -> {
                String at = "np " + np + " rank " + c.rank();
                Simulation sim = Simulation.create(c, params, options, IcLoader.load(c, params), new CpuTimers());
                run(sim, 5, 0);
                Octree saved = sim.gravity().tree();
                assertTrue(sim.dynamicTreeUpdateCount() > 0, "precondition: the tree has been drifted");
                assertTrue(saved.hmax()[0] > 0, "precondition: gas in the tree");
                save(c, params, options, sim);
                for (String[] f : new String[][] {{"3", "0.8"}, {"3.7", "1.1"}, {"2.9", "0.9"}}) {
                    SimulationState state = load(c, params, options, p -> p.withOverride(Param.PartAllocFactor, f[0])
                            .withOverride(Param.TreeAllocFactor, f[1]));
                    Simulation resumed = Simulation.resume(c, state, options, new CpuTimers(), null);
                    Octree tree = resumed.gravity().tree();
                    assertEquals(Particles.maxPart(Double.parseDouble(f[0]), sim.icInfo().totNumPart(), np),
                            tree.firstNode());
                    TreeStates.assertSameTree(saved, tree, at);
                    assertSameParticles(sim.particles(), resumed.particles(), at);
                }
            });
        }
    }

    /**
     * The ranks write and read their files in turns, so neither may communicate: here each rank does it when no other
     * one is running. (Within {@link RestartFiles} a stray barrier could pair with those of the turns, unnoticed.)
     */
    @Test
    void savingAndLoadingAreLocal() throws Exception {
        Parameters params = gassphere();
        BuildOptions options = BuildOptions.none();
        List<Simulation> sims = ThreadCommunicator.map(2, c -> {
            Simulation sim = Simulation.create(c, params, options, IcLoader.load(c, params), new CpuTimers());
            run(sim, 1, 0);
            return sim;
        });
        assertTimeoutPreemptively(Duration.ofSeconds(30), () -> {
            for (int rank = 0; rank < 2; rank++) {
                ByteArrayOutputStream bytes = new ByteArrayOutputStream();
                sims.get(rank).writeState(new DataOutputStream(bytes));
                DataInputStream in = new DataInputStream(new ByteArrayInputStream(bytes.toByteArray()));
                SimulationState s = SimulationState.read(rank, RestartHeader.of(2, options, sims.get(rank).step()),
                        options, p -> p, in);
                assertEquals(0, in.available());
                assertEquals(sims.get(rank).particles().count(), s.particles.count());
            }
        });
    }

    /** The scalars of the run, the CPU times of each rank and the fields that C does not save. */
    @Test
    void countersAndParametersAreRestored() throws Exception {
        Parameters params = galaxy();
        BuildOptions options = BuildOptions.none();
        ThreadCommunicator.run(2, c -> {
            Simulation sim = Simulation.create(c, params, options, IcLoader.load(c, params), new CpuTimers());
            run(sim, 6, 0);
            sim.cpuTimers().add(Category.PEANO, 10 + c.rank());
            save(c, params, options, sim);
            CpuTimers timers = new CpuTimers();
            timers.add(Category.PEANO, 1000);
            Simulation resumed = Simulation.resume(c, load(c, params, options, p -> p), options, timers, null);
            for (Category k : Category.values()) {
                assertEquals(sim.cpuTimers().get(k), timers.get(k), k.toString());
            }
            assertEquals(sim.step(), resumed.step());
            assertEquals(sim.tiCurrent(), resumed.tiCurrent());
            assertEquals(sim.time(), resumed.time());
            assertEquals(sim.timeStep(), resumed.timeStep());
            assertEquals(sim.timeline(), resumed.timeline());
            assertArrayEquals(sim.icInfo().massTable(), resumed.icInfo().massTable());
            assertEquals(sim.icInfo().totNumPart(), resumed.icInfo().totNumPart());
            assertEquals(sim.icInfo().totNumGas(), resumed.icInfo().totNumGas());
            assertEquals(0, resumed.decompositionCount());
        });
    }

    /** Four particles, three of them too close for the Peano-Hilbert grid to separate; rank r holds body r. */
    private static LoadedIcs fourBodies(Communicator c, int capacity) {
        double[][] pos = {{1, 1, 1}, {1 + 1e-8, 1, 1}, {1, 1 + 1e-8, 1}, {-7, -5, 6}};
        Particles p = Particles.allocate(capacity, 0);
        p.setCounts(1, 0);
        System.arraycopy(pos[c.rank()], 0, p.pos(), 0, 3);
        p.mass()[0] = 1.0;
        p.id()[0] = c.rank() + 1;
        p.type()[0] = 1;
        GadgetHeader h = new GadgetHeader();
        h.npart[1] = 1;
        h.npartTotal[1] = 4;
        return new LoadedIcs(h, p, new double[6], 4, 0);
    }

    private Parameters fourBodyParams() throws Exception {
        return example("galaxy").withOverride(Param.GravityConstantInternal, "1")
                .withOverride(Param.TimeMax, "2").withOverride(Param.TimeBetSnapshot, "0.7")
                .withOverride(Param.TimeBetStatistics, "0.3").withOverride(Param.MaxSizeTimestep, "0.5")
                .withOverride(Param.ErrTolIntAccuracy, "0.00005")
                .withOverride(Param.PartAllocFactor, "2000").withOverride(Param.TreeAllocFactor, "2");
    }

    private static BuildOptions fourBodyOptions() throws Exception {
        return BuildOptions.parse("PMGRID=8\nENLARGEREGION=1.2\n", "test");
    }

    /**
     * np = 4 with 4 particles, of which one rank at least holds none: it saves and loads like the others. The run is
     * an isolated TreePM one, stopped inside a PM step, so it also covers the PM step and the PM region.
     */
    @Test
    void rankWithoutParticles() throws Exception {
        Parameters params = fourBodyParams();
        BuildOptions options = fourBodyOptions();
        Ics ics = (c, p) -> fourBodies(c, 2000);
        List<int[]> ranks = ThreadCommunicator.map(4, c -> {
            Simulation sim = Simulation.create(c, params, options, ics.load(c, params), new CpuTimers());
            run(sim, SAVE_INSIDE_PM_STEP, 0);
            save(c, params, options, sim);
            SimulationState s = load(c, params, options, p -> p);
            Simulation resumed = Simulation.resume(c, s, options, new CpuTimers(), null);
            assertEquals(sim.gravity().longRange().region().describe(),
                    resumed.gravity().longRange().region().describe());
            assertEquals(sim.gravity().longRange().asmth(), resumed.gravity().longRange().asmth());
            TreeStates.assertSameTree(sim.gravity().tree(), resumed.gravity().tree(), "rank " + c.rank());
            return new int[] {s.particles.count(), s.syncPoint.tiCurrent(), s.pmSteps.begStep(),
                s.pmSteps.endStep()};
        });
        assertTrue(ranks.stream().anyMatch(r -> r[0] == 0), "precondition: a rank without particles");
        for (int[] r : ranks) {
            assertTrue(r[2] < r[1] && r[1] < r[3], "precondition: inside a PM step: " + Arrays.toString(r));
        }
        assertResumedMatches(4, params, options, ics, new Plan(SAVE_INSIDE_PM_STEP, 40, false), p -> p);
    }

    /** Loading and resuming with these factors fails on every rank with this type; returns the common message. */
    private String failure(int np, Parameters params, Class<? extends Exception> type, String partAllocFactor,
            String treeAllocFactor) {
        List<String> messages = ThreadCommunicator.map(np, c -> {
            try {
                SimulationState s = load(c, params, BuildOptions.none(),
                        p -> p.withOverride(Param.PartAllocFactor, partAllocFactor)
                                .withOverride(Param.TreeAllocFactor, treeAllocFactor));
                Simulation.resume(c, s, BuildOptions.none(), new CpuTimers(), null);
                return "no failure";
            } catch (Exception e) {
                return e.getClass().getName() + "|" + e.getMessage();
            }
        });
        for (String m : messages) {
            assertEquals(messages.get(0), m);
        }
        assertTrue(messages.get(0).startsWith(type.getName() + "|"), messages.get(0));
        return messages.get(0);
    }

    /** Factors between what the least and the most loaded rank need, so that only some ranks have the problem. */
    @Test
    void smallerAllocFactorsFailClearly() throws Exception {
        Parameters params = galaxy();
        for (int np : new int[] {2, 4}) {
            List<long[]> sizes = ThreadCommunicator.map(np, c -> {
                Simulation sim = Simulation.create(c, params, BuildOptions.none(), IcLoader.load(c, params),
                        new CpuTimers());
                run(sim, 2, 0);
                save(c, params, BuildOptions.none(), sim);
                return new long[] {sim.particles().count(), sim.gravity().tree().numNodes(),
                    sim.icInfo().totNumPart()};
            });
            long[] parts = sizes.stream().mapToLong(s -> s[0]).sorted().toArray();
            long[] nodes = sizes.stream().mapToLong(s -> s[1]).sorted().toArray();
            assertNotEquals(parts[0], parts[np - 1], "precondition: ranks with different loads");
            assertNotEquals(nodes[0], nodes[np - 1], "precondition: ranks with different trees");
            double mean = sizes.get(0)[2] / np;

            String m = failure(np, params, IOException.class,
                    Double.toString((parts[np - 1] - 0.5) / mean), "0.8");
            assertTrue(m.contains("|task ") && m.contains(": PartAllocFactor is too small to load the restart file: it"
                    + " holds " + parts[np - 1] + " particles, more than MaxPart=" + (parts[np - 1] - 1)), m);
            int maxPart = Particles.maxPart(1.5, sizes.get(0)[2], np);
            m = failure(np, params, IOException.class, "1.5",
                    Double.toString((nodes[np - 1] - 0.5) / maxPart));
            assertTrue(m.contains("|task ") && m.contains(": TreeAllocFactor or PartAllocFactor is too small to load"
                    + " the restart file: its tree has " + nodes[np - 1] + " nodes, more than MaxNodes="
                    + (nodes[np - 1] - 1)), m);
        }
    }

    /** One rank holds all its particles with a factor of 1, but no decomposition could keep 2 % free as C asks. */
    @Test
    void factorTooSmallForAnyDecompositionFails() throws Exception {
        Parameters params = galaxy();
        ThreadCommunicator.run(1, c -> {
            Simulation sim = Simulation.create(c, params, BuildOptions.none(), IcLoader.load(c, params),
                    new CpuTimers());
            run(sim, 0, 0);
            save(c, params, BuildOptions.none(), sim);
        });
        String m = failure(1, params, IllegalArgumentException.class, "1.0", "1.2");
        assertTrue(m.contains("PartAllocFactor 1.0 is too small"), m);
    }

    /** Saving before any step makes no sense: C writes restart files only from the main loop. */
    @Test
    void savingBeforeAnyStepFails() throws Exception {
        Parameters params = galaxy();
        ThreadCommunicator.run(2, c -> {
            Simulation sim = Simulation.create(c, params, BuildOptions.none(), IcLoader.load(c, params),
                    new CpuTimers());
            assertThrows(IllegalStateException.class,
                    () -> sim.writeState(new DataOutputStream(new ByteArrayOutputStream())));
        });
    }

    /** The parameters of a run resumed with {@code given}, without any warning. */
    private static UnaryOperator<Parameters> mergedWith(Parameters given) {
        return saved -> {
            List<String> warnings = new ArrayList<>();
            Parameters merged = ResumeParameters.merge(saved, given, warnings);
            assertEquals(List.of(), warnings);
            return merged;
        };
    }

    /**
     * A run saved after {@code saveAfter} and resumed with twice the {@code TimeMax} equals, bit for bit, one that had
     * that {@code TimeMax} from the start: with {@code TimeBegin = 0} the interval doubles exactly, and the steps are
     * powers of two far from the end of the timeline. No output time may come before the save except 0: C truncates it
     * to a tick, which is not the same time in the two timelines.
     */
    private void assertExtendedMatches(int np, Parameters params, BuildOptions options, Ics ics, int saveAfter,
            int last) {
        double timeMax = params.getDouble(Param.TimeMax);
        Parameters extended = params.withOverride(Param.TimeMax, Double.toString(2 * timeMax));
        ThreadCommunicator.run(np, c -> {
            String at = "np " + np + " rank " + c.rank();
            Simulation whole = Simulation.create(c, extended, options, ics.load(c, extended), new CpuTimers());
            List<String> wantEvents = run(whole, last, saveAfter + 1);
            assertTrue(whole.time() > timeMax, "precondition: beyond the first TimeMax: " + whole.time());

            Simulation first = Simulation.create(c, params, options, ics.load(c, params), new CpuTimers());
            run(first, saveAfter, 0);
            assertTrue(first.time() > 0 && first.time() < timeMax, "precondition: " + first.time());
            save(c, params, options, first);
            Simulation resumed = Simulation.resume(c, load(c, extended, options, mergedWith(extended)), options,
                    new CpuTimers(), null);
            assertEquals(first.tiCurrent() / 2, resumed.tiCurrent());
            assertEquals(first.time(), resumed.time());
            assertEquals(wantEvents, run(resumed, last, 0), at);
            assertSameParticles(whole.particles(), resumed.particles(), at);
            assertArrayEquals(comparableState(whole, extended), comparableState(resumed, extended), at + " state");
        });
    }

    @Test
    void extendedRunMatchesOneWithThatTimeMax() throws Exception {
        for (int np : new int[] {1, 2}) {
            assertExtendedMatches(np, galaxy().withOverride(Param.TimeBetSnapshot, "0.017"), BuildOptions.none(),
                    IcLoader::load, 5, 18);
            assertExtendedMatches(np, gassphere().withOverride(Param.TimeBetSnapshot, "0.15"), BuildOptions.none(),
                    IcLoader::load, 5, 18);
        }
    }

    /** The isolated TreePM run of {@link #rankWithoutParticles}, saved inside a PM step. */
    @Test
    void extendedPmRunMatchesOneWithThatTimeMax() throws Exception {
        assertExtendedMatches(4, fourBodyParams().withOverride(Param.TimeBetSnapshot, "1.7"), fourBodyOptions(),
                (c, p) -> fourBodies(c, 2000), SAVE_INSIDE_PM_STEP, 60);
    }

    /** The usual case: the run ended at {@code TimeMax}, and goes on to a later one that is not a power of two away. */
    @Test
    void finishedRunGoesOnToALaterTimeMax() throws Exception {
        Parameters params = galaxy();
        BuildOptions options = BuildOptions.none();
        Parameters longer = params.withOverride(Param.TimeMax, "0.05");
        ThreadCommunicator.run(2, c -> {
            Simulation sim = Simulation.create(c, params, options, IcLoader.load(c, params), new CpuTimers());
            List<Integer> snapshots = new ArrayList<>();
            sim.run(new SimulationListener() {
                @Override
                public void snapshotDue(int number, int tiCurrent, double time) {
                    snapshots.add(number);
                }

                @Override
                public void restartDue() throws IOException {
                    try {
                        save(c, params, options, sim);
                    } catch (ParameterException e) {
                        throw new IOException(e);
                    }
                }
            });
            assertEquals(TIMEBASE, sim.tiCurrent());
            int last = snapshots.get(snapshots.size() - 1);
            ByteArrayOutputStream log = new ByteArrayOutputStream();
            Simulation resumed = Simulation.resume(c, load(c, longer, options, mergedWith(longer)), options,
                    new CpuTimers(), new PrintStream(log));
            assertEquals(c.rank() == 0, log.toString().contains("All.TimeMax has been changed"));
            assertEquals(TIMEBASE / 4, resumed.tiCurrent());
            assertEquals(0.05, resumed.timeline().timeMax());
            List<String> events = run(resumed, Integer.MAX_VALUE, 0);
            // the snapshot written at the first TimeMax is overwritten by the next one, as in C
            String next = events.stream().filter(e -> e.contains(": snapshot ")).findFirst().orElseThrow();
            assertTrue(next.contains(": snapshot " + last + " "), last + " / " + next);
            // the loop ends with the first step beyond TimeMax, which is no longer at TIMEBASE
            assertTrue(resumed.time() > 0.05 && resumed.time() < 0.08, "time " + resumed.time());
            assertTrue(resumed.tiCurrent() < TIMEBASE);
        });
    }

    /** Only the integer times change, also the odd ones, and only those of the particles that there are. */
    @Test
    void readjustHalvesOnlyTheIntegerTimes() throws Exception {
        Parameters params = fourBodyParams();
        BuildOptions options = fourBodyOptions();
        Parameters longer = params.withOverride(Param.TimeMax, "6");
        ThreadCommunicator.run(4, c -> {
            Simulation sim = Simulation.create(c, params, options, fourBodies(c, 2000), new CpuTimers());
            run(sim, SAVE_INSIDE_PM_STEP, 0);
            save(c, params, options, sim);
            SimulationState s = load(c, longer, options, mergedWith(longer));
            int n = s.particles.count();
            s.syncPoint = new SyncPoint.State(1003, 0.25, 0.125);
            s.pmSteps = new PmSteps.State(1001, 2007);
            for (int i = 0; i < n; i++) {
                s.particles.tiBegStep()[i] = 999;
                s.particles.tiEndStep()[i] = 1003;
            }
            s.readjustTimebase();
            assertEquals(new SyncPoint.State(250, 0.25, 0.125), s.syncPoint);
            assertEquals(new PmSteps.State(250, 501), s.pmSteps);
            for (int i = 0; i < n; i++) {
                assertEquals(249, s.particles.tiBegStep()[i]);
                assertEquals(250, s.particles.tiEndStep()[i]);
            }
            assertEquals(4 * sim.timeline().timebaseInterval(), s.timeline.timebaseInterval());
        });
    }

    /** Comoving: the drift tables are those of the new {@code TimeMax}, so only the start and the progress are checked. */
    @Test
    void extendedComovingRunGoesOn() throws Exception {
        Parameters params = example("lcdm_gas").withOverride(Param.OutputListFilename,
                TestResources.path("params/outputs_lcdm_gas.txt").toString());
        double timeMax = params.getDouble(Param.TimeMax);
        Parameters longer = params.withOverride(Param.TimeMax, Double.toString(1.5 * timeMax));
        BuildOptions options = BuildOptions.parse("PERIODIC\nPMGRID=32\n", "test");
        ThreadCommunicator.run(2, c -> {
            Simulation sim = Simulation.create(c, params, options, IcLoader.load(c, params), new CpuTimers());
            run(sim, 1, 0);
            save(c, params, options, sim);
            Simulation resumed = Simulation.resume(c, load(c, longer, options, mergedWith(longer)), options,
                    new CpuTimers(), null);
            assertEquals(sim.tiCurrent() / 2, resumed.tiCurrent());
            assertEquals(sim.pmSteps().endStep() / 2, resumed.pmSteps().endStep());
            assertEquals(2 * sim.timeline().timebaseInterval(), resumed.timeline().timebaseInterval());
            assertEquals(sim.time(), resumed.time());
            run(resumed, 3, 0);
            assertEquals(4, resumed.step());
            assertTrue(resumed.time() > sim.time());
        });
    }

    /**
     * {@code TypeOfOpeningCriterion} may be changed, with C's effects. 1 to 0: none, since {@code ErrTolTheta} is saved
     * as 0 and stays so. 0 to 1: the first force still uses the geometric criterion, and the later ones the relative.
     */
    @Test
    void openingCriterionChangedOnResume() throws Exception {
        assertResumedMatches(2, galaxy(), BuildOptions.none(), IcLoader::load, new Plan(3, 7, false),
                p -> p.withOverride(Param.TypeOfOpeningCriterion, "0"));

        Parameters geometric = galaxy().withOverride(Param.TypeOfOpeningCriterion, "0");
        BuildOptions options = BuildOptions.none();
        ThreadCommunicator.run(2, c -> {
            Simulation sim = Simulation.create(c, geometric, options, IcLoader.load(c, geometric), new CpuTimers());
            run(sim, 3, 0);
            save(c, geometric, options, sim);
            for (int last : new int[] {4, 5}) {
                Simulation[] resumed = new Simulation[2];
                for (int k = 0; k < 2; k++) {
                    String criterion = Integer.toString(k);
                    resumed[k] = Simulation.resume(c, load(c, geometric, options,
                            p -> p.withOverride(Param.TypeOfOpeningCriterion, criterion)), options, new CpuTimers(),
                            null);
                    run(resumed[k], last, 0);
                }
                if (last == 4) {
                    assertSameParticles(resumed[0].particles(), resumed[1].particles(), "first step");
                } else {
                    assertTrue(!Arrays.equals(resumed[0].particles().gravAccel(), resumed[1].particles().gravAccel()),
                            "the relative criterion from the second step on");
                }
            }
        });
    }

    /** What the header says and what the body holds must agree: here the header is that of the next step. */
    @Test
    void stepOfTheBodyMustBeThatOfTheHeader() throws Exception {
        Parameters params = galaxy();
        ThreadCommunicator.run(2, c -> {
            Simulation sim = Simulation.create(c, params, BuildOptions.none(), IcLoader.load(c, params),
                    new CpuTimers());
            run(sim, 1, 0);
            RestartFiles.write(c, params, RestartHeader.of(2, BuildOptions.none(), 3), sim::writeState);
        });
        String m = failure(2, params, IOException.class, "3", "0.8");
        assertTrue(m.contains("step 2") && m.contains("step 3"), m);
    }

    /** Changes what one rank has read. */
    private interface Damage {
        void apply(SimulationState s);
    }

    /**
     * Files of the same step but of different runs: each of {@code Time}, {@code Ti_Current} and the timeline is enough
     * to tell, here on ranks 1 and 2 of 3. Every rank fails with the message of the first one, and none hangs.
     */
    @Test
    void timesOfAllRanksMustBeThoseOfTaskZero() throws Exception {
        Parameters params = galaxy();
        BuildOptions options = BuildOptions.none();
        ThreadCommunicator.run(3, c -> {
            Simulation sim = Simulation.create(c, params, options, IcLoader.load(c, params), new CpuTimers());
            run(sim, 1, 0);
            save(c, params, options, sim);
        });
        List<Damage> damages = List.of(
                s -> s.syncPoint = new SyncPoint.State(s.syncPoint.tiCurrent(), Math.nextUp(s.syncPoint.time()),
                        s.syncPoint.timeStep()),
                s -> s.syncPoint = new SyncPoint.State(s.syncPoint.tiCurrent() + 1, s.syncPoint.time(),
                        s.syncPoint.timeStep()),
                s -> s.timeline = new Timeline(false, s.timeline.timeBegin(), 2 * s.timeline.timeMax(),
                        s.timeline.timebaseInterval()),
                s -> s.timeline = new Timeline(false, s.timeline.timeBegin(), s.timeline.timeMax(),
                        2 * s.timeline.timebaseInterval()));
        for (Damage d : damages) {
            List<String> messages = assertTimeoutPreemptively(Duration.ofSeconds(60),
                    () -> ThreadCommunicator.map(3, c -> {
                        SimulationState s = load(c, params, options, p -> p);
                        if (c.rank() > 0) {
                            d.apply(s);
                        }
                        return assertThrows(IOException.class,
                                () -> Simulation.resume(c, s, options, new CpuTimers(), null)).getMessage();
                    }));
            assertTrue(messages.get(0).startsWith("task 1: "), messages.get(0));
            assertTrue(messages.get(0).contains("not consistent with the one on task 0"), messages.get(0));
            assertEquals(List.of(messages.get(0), messages.get(0), messages.get(0)), messages);
        }
    }

    /** Factors whose capacities do not fit in a Java array. */
    @Test
    void hugeAllocFactorsFailClearly() throws Exception {
        Parameters params = galaxy();
        ThreadCommunicator.run(2, c -> {
            Simulation sim = Simulation.create(c, params, BuildOptions.none(), IcLoader.load(c, params),
                    new CpuTimers());
            run(sim, 0, 0);
            save(c, params, BuildOptions.none(), sim);
        });
        String m = failure(2, params, IOException.class, "1e9", "0.8");
        assertTrue(m.contains("PartAllocFactor is too large"), m);
        m = failure(2, params, IOException.class, "3", "1e9");
        assertTrue(m.contains("TreeAllocFactor or PartAllocFactor is too large"), m);
    }

    /**
     * With {@code CpuTimeBetRestartFile = 0} the state is saved after every step and once more after the loop, before
     * the last snapshot and with its number; none of this changes the run. As in C, the CPU time saved in the loop
     * does not include the step that has just been done, and the one saved at the end does.
     */
    @Test
    void periodicWriteEveryStep() throws Exception {
        Parameters params = galaxy();
        Parameters always = params.withOverride(Param.CpuTimeBetRestartFile, "0");
        BuildOptions options = BuildOptions.none();
        ThreadCommunicator.run(2, c -> {
            Simulation plain = Simulation.create(c, params, options, IcLoader.load(c, params), new CpuTimers());
            plain.run(SimulationListener.NONE);

            Simulation sim = Simulation.create(c, always, options, IcLoader.load(c, always), new CpuTimers());
            List<String> saves = new ArrayList<>();
            List<Double> totals = new ArrayList<>();
            List<Integer> counts = new ArrayList<>();
            StopControl.Action end = sim.run(new SimulationListener() {
                @Override
                public void restartDue() throws IOException {
                    saves.add("restart " + sim.step());
                    try {
                        save(c, always, options, sim);
                        SimulationState s = load(c, always, options, p -> p);
                        totals.add(s.cpuSeconds[Category.TOTAL.ordinal()]);
                        counts.add(s.snapshotFileCount);
                    } catch (Exception e) {
                        throw new IOException(e);
                    }
                }

                @Override
                public void snapshotDue(int number, int tiCurrent, double time) {
                    saves.add("snapshot " + number);
                }
            }, new StopControl(c, always, OptionalInt.empty(), null));
            assertEquals(StopControl.Action.NONE, end);
            int steps = sim.step();
            List<String> restarts = saves.stream().filter(s -> s.startsWith("restart")).toList();
            List<String> want = new ArrayList<>();
            for (int n = 1; n <= steps; n++) {
                want.add("restart " + n);
            }
            want.add("restart " + steps);
            assertEquals(want, restarts);
            assertEquals(List.of("restart " + steps, "restart " + steps, "snapshot " + counts.get(steps)),
                    saves.subList(saves.size() - 3, saves.size()));
            assertEquals(0, totals.get(0), "the first step is not in the total yet");
            assertTrue(totals.get(1) > 0);
            assertTrue(totals.get(steps) > totals.get(steps - 1), "the total is complete after the loop");
            assertEquals(sim.cpuTimers().get(Category.TOTAL), totals.get(steps));
            assertSameParticles(plain.particles(), sim.particles(), "rank " + c.rank());
        });
    }

    /**
     * The steps count in the clock of the job only once completed: with a limit of 0 and no start-up time, the first
     * step does not reach it and the second one does.
     */
    @Test
    void timeLimitCountsTheCompletedSteps() throws Exception {
        Parameters params = galaxy().withOverride(Param.TimeLimitCPU, "0");
        ThreadCommunicator.run(2, c -> {
            Simulation sim = Simulation.create(c, params, BuildOptions.none(), IcLoader.load(c, params),
                    new CpuTimers());
            assertEquals(StopControl.Action.TIME_LIMIT, sim.run(SimulationListener.NONE,
                    new StopControl(c, params, OptionalInt.empty(), null)));
            assertEquals(2, sim.step());
        });
    }

    @Test
    void reducedTimeMaxFailsOnEveryRank() throws Exception {
        Parameters params = galaxy();
        ThreadCommunicator.run(2, c -> {
            Simulation sim = Simulation.create(c, params, BuildOptions.none(), IcLoader.load(c, params),
                    new CpuTimers());
            run(sim, 0, 0);
            save(c, params, BuildOptions.none(), sim);
            SimulationState s = load(c, params, BuildOptions.none(),
                    mergedWith(params.withOverride(Param.TimeMax, "0.01")));
            String m = assertThrows(ParameterException.class,
                    () -> Simulation.resume(c, s, BuildOptions.none(), new CpuTimers(), null)).getMessage();
            assertTrue(m.startsWith("It is not allowed to reduce TimeMax"), m);
        });
    }
}
