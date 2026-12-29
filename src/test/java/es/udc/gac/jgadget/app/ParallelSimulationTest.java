// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.app;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.CommException;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.comm.SerialCommunicator;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.BuildOptions;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.cosmology.Timeline;
import es.udc.gac.jgadget.domain.DomainDecomposition;
import es.udc.gac.jgadget.gravity.GravitySolver;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.integrate.OutputSchedule;
import es.udc.gac.jgadget.integrate.SyncPoint;
import es.udc.gac.jgadget.io.IcLoader;
import es.udc.gac.jgadget.io.LoadedIcs;
import es.udc.gac.jgadget.io.SnapshotOutput;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.timing.CpuTimers;
import es.udc.gac.jgadget.units.Units;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.TreeSet;
import java.util.concurrent.ConcurrentHashMap;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * The parallel main loop on thread ranks: the collective {@link SyncPoint}, {@link GravitySolver}
 * and {@link Statistics}, and short {@code galaxy} runs compared by particle ID with np=1.
 */
class ParallelSimulationTest {

    /**
     * {@code TimeMax} of the short galaxy runs: 12 steps with
     * {@code MaxSizeTimestep 0.01}, among them steps where the tree is updated dynamically (checked
     * by the tests).
     */
    private static final double SHORT_TIME_MAX = 0.02;
    private static final int SHORT_STEPS = 12;
    /**
     * {@code BufferSize} of the tests in MB, to keep four thread ranks within the test heap. The
     * forces do not depend on it (they are bit-identical with tiny buffers).
     */
    private static final String BUFFER_MB = "4";
    private static final Duration TIMEOUT = Duration.ofSeconds(120);

    // ------------------------------------------------------------------ helpers

    private static Parameters galaxy(double timeMax) throws Exception {
        return ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/galaxy_littleendian.dat").toString())
                .withOverride(Param.BufferSize, BUFFER_MB)
                .withOverride(Param.TimeMax, Double.toString(timeMax))
                .withOverride(Param.TimeBetSnapshot, Double.toString(timeMax))
                .withOverride(Param.TimeBetStatistics, "0.005");
    }

    /** What one rank keeps of a run: per-ID state, its statistics and its counters. */
    private record RankRun(Map<Integer, double[]> byId, List<Statistics.SystemState> states, int steps,
            int decompositions, int dynamicUpdates, int afterCreate, int afterFirstForces) {}

    /**
     * Records the statistics and the decomposition count after the forces of step 0; snapshots
     * are not written (the snapshot hook is not overridden).
     */
    private static final class Recorder implements SimulationListener {
        final List<Statistics.SystemState> states = new ArrayList<>();
        final Simulation sim;
        int afterFirstForces = -1;

        Recorder(Simulation sim) {
            this.sim = sim;
        }

        @Override
        public void afterForces(int step, int tiCurrent, double time) {
            if (step == 0) {
                afterFirstForces = sim.decompositionCount();
            }
        }

        @Override
        public void energyStatistics(double time, Statistics.SystemState state) {
            states.add(state);
        }
    }

    private static final Map<Integer, List<RankRun>> RUNS = new HashMap<>();

    /** The short galaxy run with potential energy on {@code np} thread ranks (cached). */
    private static synchronized List<RankRun> shortRun(int np) throws Exception {
        List<RankRun> cached = RUNS.get(np);
        if (cached != null) {
            return cached;
        }
        Parameters params = galaxy(SHORT_TIME_MAX);
        BuildOptions options = BuildOptions.parse("UNEQUALSOFTENINGS\nCOMPUTE_POTENTIAL_ENERGY\n", "Config.sh");
        List<RankRun> runs = ThreadCommunicator.map(np, c -> {
            LoadedIcs ics = IcLoader.load(c, params);
            Simulation sim = Simulation.create(c, params, options, ics, new CpuTimers());
            int afterCreate = sim.decompositionCount();
            Recorder rec = new Recorder(sim);
            sim.run(rec);
            Particles p = sim.particles();
            Map<Integer, double[]> byId = new HashMap<>();
            for (int i = 0; i < p.count(); i++) {
                double[] s = new double[9];
                for (int k = 0; k < 3; k++) {
                    s[k] = p.pos()[3 * i + k];
                    s[3 + k] = p.vel()[3 * i + k];
                    s[6 + k] = p.gravAccel()[3 * i + k];
                }
                byId.put(p.id()[i], s);
            }
            return new RankRun(byId, rec.states, sim.step(), sim.decompositionCount(),
                    sim.dynamicTreeUpdateCount(), afterCreate, rec.afterFirstForces);
        });
        RUNS.put(np, runs);
        return runs;
    }

    /** Per-ID state merged over the ranks. */
    private static Map<Integer, double[]> merged(List<RankRun> runs) {
        Map<Integer, double[]> all = new HashMap<>();
        for (RankRun r : runs) {
            all.putAll(r.byId());
        }
        return all;
    }

    /** Largest per-particle relative error of the 3-vector at {@code off}, by ID. */
    private static double maxRelError(Map<Integer, double[]> ref, Map<Integer, double[]> got, int off) {
        assertEquals(ref.size(), got.size());
        double worst = 0;
        for (Map.Entry<Integer, double[]> e : ref.entrySet()) {
            double[] a = e.getValue();
            double[] b = got.get(e.getKey());
            assertNotNull(b, "ID " + e.getKey());
            double d = 0;
            double n = 0;
            for (int k = off; k < off + 3; k++) {
                d += (a[k] - b[k]) * (a[k] - b[k]);
                n += a[k] * a[k];
            }
            if (n > 0) {
                worst = Math.max(worst, Math.sqrt(d / n));
            }
        }
        return worst;
    }

    // ------------------------------------------------------------------ GravitySolver thresholds

    /** {@code n} random halo particles of mass 1 (IDs {@code firstId..}), all active at 0. */
    private static Particles randomParticles(int n, int capacity, int firstId, long seed) {
        Particles p = Particles.allocate(capacity, 0);
        p.setCounts(n, 0);
        Random rnd = new Random(seed);
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * i + k] = 10 * (rnd.nextDouble() - 0.5);
                p.vel()[3 * i + k] = rnd.nextDouble() - 0.5;
            }
            p.mass()[i] = 1.0;
            p.id()[i] = firstId + i;
            p.type()[i] = 1;
        }
        return p;
    }

    @Test
    void equalityHoleBothDirections() throws Exception {
        final int n = 100;
        Parameters params = ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.BufferSize, "1")
                // room for the top nodes of 100 random particles in a store of 75
                .withOverride(Param.TreeAllocFactor, "5");
        double freq = params.getDouble(Param.TreeDomainUpdateFrequency);
        // The hole is only exercised if the threshold is an exact integer.
        assertEquals(10.0, n * freq);
        ThreadCommunicator.run(2, TIMEOUT, c -> {
            int local = n / 2;
            for (int delta : new int[] {0, 1, -1}) {
                Particles p = randomParticles(local, Particles.maxPart(1.5, n, 2), 1 + c.rank() * local,
                        17 + c.rank());
                DomainDecomposition domain = new DomainDecomposition(c, params, n);
                GravitySolver s = new GravitySolver(c, domain, params, Units.from(params), Softening.create(params),
                        p, false, n, null);
                s.addForces(n);
                s.domainDecompositionCheck();
                s.computeAccelerations(0, 0.0);
                assertEquals(1, s.decompositionCount());

                // exactly TotNumPart * freq forces (+delta) since the last decomposition
                s.addForces(10 + delta);
                s.prepareForDrift(0.0);
                s.domainDecompositionCheck();
                String at = "delta " + delta;
                switch (delta) {
                    case 0 -> {
                        assertEquals(0, s.dynamicUpdateCount(), at);
                        assertEquals(1, s.decompositionCount(), at);
                    }
                    case 1 -> {
                        assertEquals(0, s.dynamicUpdateCount(), at);
                        assertEquals(2, s.decompositionCount(), at);
                    }
                    default -> {
                        assertEquals(1, s.dynamicUpdateCount(), at);
                        assertEquals(1, s.decompositionCount(), at);
                    }
                }
            }
        });
    }

    // ------------------------------------------------------------------ SyncPoint

    @Test
    void findNextWithEmptyRank() throws Exception {
        Parameters params = ParameterFile.parse(TestResources.path("params/galaxy.param"));
        Timeline t = Timeline.create(false, 0.0, 1.0);
        ThreadCommunicator.run(3, TIMEOUT, c -> {
            Particles p = Particles.allocate(4, 0);
            // poison: a rank without particles must not read these
            p.tiEndStep()[0] = 1;
            p.tiEndStep()[1] = 1;
            if (c.rank() == 0) {
                p.setCounts(3, 0);
                p.tiEndStep()[0] = 64;
                p.tiEndStep()[1] = 32;
                p.tiEndStep()[2] = 32;
            } else if (c.rank() == 2) {
                p.setCounts(1, 0);
                p.tiEndStep()[0] = 32;
            }
            SyncPoint sp = new SyncPoint(c, t, null, p, OutputSchedule.create(params, t));
            assertEquals(32, sp.findNext(p, p.count()));
            assertEquals(3L, sp.activeCount());
            assertFalse(sp.fullStep());

            // every particle at the minimum: a full step on every rank, the empty one included
            if (c.rank() == 0) {
                p.tiEndStep()[0] = 32;
            }
            assertEquals(32, sp.findNext(p, p.count()));
            assertEquals(4L, sp.activeCount());
            assertTrue(sp.fullStep());
        });
    }

    // ------------------------------------------------------------------ galaxy runs

    @Test
    void galaxyShortRunMatchesSingleRank() throws Exception {
        RankRun one = shortRun(1).get(0);
        assertEquals(SHORT_STEPS, one.steps());
        System.out.printf(Locale.ROOT, "np=1: %d steps, decompositions %d, dynamic updates %d%n", one.steps(),
                one.decompositions(), one.dynamicUpdates());
        assertTrue(one.dynamicUpdates() > 0, "no step with a dynamically updated tree");
        Map<Integer, double[]> ref = one.byId();
        for (int np : new int[] {2, 3}) {
            List<RankRun> runs = shortRun(np);
            Map<Integer, double[]> got = merged(runs);
            double pos = maxRelError(ref, got, 0);
            double vel = maxRelError(ref, got, 3);
            double acc = maxRelError(ref, got, 6);
            System.out.printf(Locale.ROOT, "np=%d: max rel error pos %.3g vel %.3g acc %.3g, decompositions %d,"
                    + " dynamic updates %d%n", np, pos, vel, acc, runs.get(0).decompositions(),
                    runs.get(0).dynamicUpdates());
            assertTrue(pos < 1e-10, "np=" + np + " pos " + pos);
            assertTrue(vel < 1e-10, "np=" + np + " vel " + vel);
            assertTrue(acc < 1e-10, "np=" + np + " acc " + acc);
            for (RankRun r : runs) {
                assertEquals(SHORT_STEPS, r.steps());
                assertEquals(runs.get(0).decompositions(), r.decompositions());
                assertEquals(runs.get(0).dynamicUpdates(), r.dynamicUpdates());
                assertTrue(r.dynamicUpdates() > 0);
            }
        }
    }

    // ------------------------------------------------------------------ gas runs

    /**
     * {@code TimeMax} of the short gassphere runs: 3/16, a power-of-two fraction of the reference TimeMax 3, so the
     * step grid is C's (its first system steps are 3/256): 16 steps after step 0.
     */
    private static final double GAS_TIME_MAX = 0.1875;

    /**
     * A short gassphere run on {@code np} thread ranks: per gas ID {pos[3], vel[3], entropy, density}, and the
     * number of steps.
     */
    private static List<Map.Entry<Integer, Map<Integer, double[]>>> gasRun(int np) throws Exception {
        Parameters params = ParameterFile.parse(TestResources.path("params/gassphere.param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/gassphere_littleendian.dat").toString())
                .withOverride(Param.TimeMax, Double.toString(GAS_TIME_MAX))
                .withOverride(Param.TimeBetSnapshot, Double.toString(GAS_TIME_MAX))
                .withOverride(Param.PartAllocFactor, "3")
                .withOverride(Param.BufferSize, BUFFER_MB);
        return ThreadCommunicator.map(np, c -> {
            LoadedIcs ics = IcLoader.load(c, params);
            Simulation sim = Simulation.create(c, params, BuildOptions.none(), ics, new CpuTimers());
            sim.run(SimulationListener.NONE);
            return Map.entry(sim.step(), gasById(sim.particles()));
        });
    }

    /** This rank's gas by ID: {pos[3], vel[3], entropy, density}; an ID held twice fails. */
    private static Map<Integer, double[]> gasById(Particles p) {
        Map<Integer, double[]> byId = new HashMap<>();
        for (int i = 0; i < p.gasCount(); i++) {
            double[] s = new double[8];
            for (int k = 0; k < 3; k++) {
                s[k] = p.pos()[3 * i + k];
                s[3 + k] = p.vel()[3 * i + k];
            }
            s[6] = p.entropy()[i];
            s[7] = p.density()[i];
            assertNull(byId.put(p.id()[i], s), "ID " + p.id()[i] + " twice on one rank");
        }
        return byId;
    }

    /** The ranks' per-ID maps merged; an ID held by two ranks fails (nothing may be overwritten). */
    private static Map<Integer, double[]> mergeDisjoint(List<Map<Integer, double[]>> ranks, String what) {
        Map<Integer, double[]> all = new HashMap<>();
        for (int r = 0; r < ranks.size(); r++) {
            for (Map.Entry<Integer, double[]> e : ranks.get(r).entrySet()) {
                assertNull(all.put(e.getKey(), e.getValue()),
                        what + ": ID " + e.getKey() + " on rank " + r + " and on an earlier rank");
            }
        }
        return all;
    }

    private static Integer first(Set<Integer> s) {
        return s.isEmpty() ? null : s.iterator().next();
    }

    /**
     * The gas of {@code got} equals that of {@code ref} by ID: the same ID set, relative 1e-9 on position and
     * velocity (per 3-vector) and on entropy and density.
     */
    private static void assertGasMatches(Map<Integer, double[]> ref, Map<Integer, double[]> got, String what) {
        assertTrue(ref.keySet().equals(got.keySet()), () -> {
            Set<Integer> missing = new TreeSet<>(ref.keySet());
            missing.removeAll(got.keySet());
            Set<Integer> extra = new TreeSet<>(got.keySet());
            extra.removeAll(ref.keySet());
            return what + ": ID sets differ, " + missing.size() + " missing (first " + first(missing) + "), "
                    + extra.size() + " extra (first " + first(extra) + ")";
        });
        double pos = maxRelError(ref, got, 0);
        double vel = maxRelError(ref, got, 3);
        double entropy = 0;
        double density = 0;
        for (Map.Entry<Integer, double[]> e : ref.entrySet()) {
            double[] a = e.getValue();
            double[] b = got.get(e.getKey());
            entropy = Math.max(entropy, Math.abs(a[6] - b[6]) / Math.abs(a[6]));
            density = Math.max(density, Math.abs(a[7] - b[7]) / Math.abs(a[7]));
        }
        System.out.printf(Locale.ROOT, "%s: max rel error pos %.3g vel %.3g entropy %.3g density %.3g%n", what, pos,
                vel, entropy, density);
        assertTrue(pos < 1e-9, what + " pos " + pos);
        assertTrue(vel < 1e-9, what + " vel " + vel);
        assertTrue(entropy < 1e-9, what + " entropy " + entropy);
        assertTrue(density < 1e-9, what + " density " + density);
    }

    /**
     * A gas run gives the same particles at np=2 and 3 as at np=1, by ID, after at least ten steps: the same ID set,
     * no ID on two ranks, relative 1e-9 on position and velocity (per 3-vector) and on entropy and density.
     */
    @Test
    void gasRunMatchesNp1AtNp2And3ForTenSteps() throws Exception {
        List<Map.Entry<Integer, Map<Integer, double[]>>> one = gasRun(1);
        int steps = one.get(0).getKey();
        assertTrue(steps >= 10, "steps: " + steps);
        Map<Integer, double[]> ref = one.get(0).getValue();
        for (int np : new int[] {2, 3}) {
            List<Map<Integer, double[]>> ranks = new ArrayList<>();
            for (Map.Entry<Integer, Map<Integer, double[]>> r : gasRun(np)) {
                assertEquals(steps, r.getKey(), "np=" + np);
                ranks.add(r.getValue());
            }
            assertGasMatches(ref, mergeDisjoint(ranks, "gas np=" + np), "gas np=" + np + " (" + steps + " steps)");
        }
    }

    /** {@code TimeMax} of the clump runs (galaxy.param units, TimeBegin 0). */
    private static final double CLUMP_TIME_MAX = 0.0003;

    /** What one rank keeps of a clump run. */
    private record ClumpRun(int steps, int stepBegins, Map<Integer, double[]> gas, List<Boolean> gasFreeAtForces, int driftChecks,
            int hydroChecks) {}

    /**
     * The clump-and-halo initial conditions (300 gas particles in a ball of radius 0.04 inside one octant of
     * 3000 halo particles) run on {@code np} thread ranks; every rank checks the drift and the hydro force of every
     * step with {@link SimulationTest.GasRunChecker} (one map shared by the ranks), records whether it holds no gas
     * at the forces of each step, and checks that its gas fields are finite at the end.
     */
    private static List<ClumpRun> clumpRun(int np, Parameters params) {
        Map<Integer, double[]> hydro = new ConcurrentHashMap<>();
        return ThreadCommunicator.map(np, c -> {
            LoadedIcs ics = IcLoader.load(c, params);
            Simulation sim = Simulation.create(c, params, BuildOptions.none(), ics, new CpuTimers());
            SimulationTest.GasRunChecker checker = new SimulationTest.GasRunChecker(sim, hydro);
            List<Boolean> gasFree = new ArrayList<>();
            sim.run(new SimulationListener() {
                @Override
                public void stepBegin(int step, double time, double timeStep) {
                    checker.stepBegin(step, time, timeStep);
                }

                @Override
                public void afterForces(int step, int tiCurrent, double time) {
                    checker.afterForces(step, tiCurrent, time);
                    gasFree.add(sim.particles().gasCount() == 0);
                }
            });
            Particles p = sim.particles();
            for (int i = 0; i < p.gasCount(); i++) {
                for (double[] a : new double[][] {p.pos(), p.vel(), p.gravAccel(), p.hydroAccel(), p.velPred()}) {
                    for (int k = 0; k < 3; k++) {
                        assertTrue(Double.isFinite(a[3 * i + k]), "id " + p.id()[i]);
                    }
                }
                for (double[] a : new double[][] {p.dtEntropy(), p.divVel(), p.curlVel(), p.dhsmlDensityFactor(),
                    p.maxSignalVel(), p.numNgb()}) {
                    assertTrue(Double.isFinite(a[i]), "id " + p.id()[i]);
                }
                for (double[] a : new double[][] {p.density(), p.hsml(), p.entropy(), p.pressure()}) {
                    assertTrue(Double.isFinite(a[i]) && a[i] > 0, "id " + p.id()[i] + ": " + a[i]);
                }
            }
            return new ClumpRun(sim.step(), checker.steps, gasById(p), gasFree, checker.driftChecks, checker.hydroChecks);
        });
    }

    /**
     * A gas run in which one rank holds no gas, over at least ten steps: the clump
     * at np=3, where at the forces of every step some rank holds no gas, yet takes part in every collective of the
     * density and the hydro force. The run ends (no deadlock) after as many steps as np=1; the gas drift and the hydro
     * force of every step are checked on every rank; the gas fields stay finite; and the gas equals np=1's by ID at
     * the tolerance of {@link #gasRunMatchesNp1AtNp2And3ForTenSteps}.
     */
    @Test
    void gasRunWithAGasFreeRankMatchesNp1(@TempDir Path dir) throws Exception {
        // PartAllocFactor 5: MaxPartSph = 5 * 300 / 3 = 500 lets one rank hold all the gas
        Parameters params = GasTestIcs.params(SimulationTest.writeClumpAndHalo(dir, 300,
                new double[] {0.05, 0.05, 0.05}, 0.04, 3000))
                .withOverride(Param.PartAllocFactor, "5")
                .withOverride(Param.TimeMax, Double.toString(CLUMP_TIME_MAX))
                .withOverride(Param.TimeBetSnapshot, Double.toString(CLUMP_TIME_MAX))
                .withOverride(Param.MaxSizeTimestep, Double.toString(CLUMP_TIME_MAX / 2));
        ClumpRun one = clumpRun(1, params).get(0);
        assertTrue(one.steps() >= 10, "steps: " + one.steps());
        assertEquals(300, one.gas().size());

        List<ClumpRun> three = clumpRun(3, params);
        List<Map<Integer, double[]>> ranks = new ArrayList<>();
        int driftChecks = 0;
        int hydroChecks = 0;
        int[] gasCounts = new int[three.size()];
        for (int r = 0; r < three.size(); r++) {
            ClumpRun run = three.get(r);
            assertEquals(one.steps(), run.steps(), "rank " + r);
            assertEquals(one.stepBegins(), run.stepBegins(), "rank " + r + ": steps begun");
            assertEquals(one.stepBegins(), run.gasFreeAtForces().size(), "rank " + r + ": force computations");
            ranks.add(run.gas());
            gasCounts[r] = run.gas().size();
            driftChecks += run.driftChecks();
            hydroChecks += run.hydroChecks();
        }
        int gasFreeSteps = 0;
        for (int s = 0; s < one.stepBegins(); s++) {
            boolean someRankWithoutGas = false;
            for (ClumpRun run : three) {
                someRankWithoutGas |= run.gasFreeAtForces().get(s);
            }
            assertTrue(someRankWithoutGas, "precondition: some rank must hold no gas at the forces of step " + s);
            gasFreeSteps++;
        }
        System.out.printf(Locale.ROOT, "clump np=3: %d steps (%d begun), a gas-free rank at the forces of %d of them, final gas"
                + " counts %s, drift checks %d, hydro checks %d%n", one.steps(), one.stepBegins(), gasFreeSteps,
                Arrays.toString(gasCounts), driftChecks, hydroChecks);
        // every gas particle is checked once per step after step 0, on whichever rank holds it
        assertEquals((one.stepBegins() - 1) * 300, driftChecks, "drift checks");
        assertTrue(hydroChecks > 0, "hydro checks: " + hydroChecks);
        assertGasMatches(one.gas(), mergeDisjoint(ranks, "clump np=3"), "clump np=3 (" + one.steps() + " steps)");
    }

    @Test
    void statisticsCountsDecompositionsLikeC() throws Exception {
        int ref = shortRun(1).get(0).decompositions();
        System.out.println("np=1: decompositions " + ref);
        for (int np : new int[] {1, 2, 3}) {
            for (RankRun r : shortRun(np)) {
                // one decomposition in init (init.c:135-137) and one more at step 0, before
                // the first force (counter 0 + TotNumPart > TotNumPart * TreeDomainUpdateFrequency)
                assertEquals(1, r.afterCreate(), "np=" + np + " after create");
                assertEquals(2, r.afterFirstForces(), "np=" + np + " after the forces of step 0");
                // the counter depends only on the global active counts, the same for every np
                assertEquals(ref, r.decompositions(), "np=" + np);
            }
        }
    }

    /** {@code |a - b| <= tol * scale}. */
    private static void near(double a, double b, double scale, double tol, String what) {
        assertTrue(Math.abs(a - b) <= tol * scale, what + ": " + a + " vs " + b + " (scale " + scale + ")");
    }

    @Test
    void energyAndMomentumMatchSingleRank() throws Exception {
        final double tol = 1e-12;
        List<Statistics.SystemState> ref = shortRun(1).get(0).states();
        assertTrue(ref.size() >= 5, "statistics " + ref.size());
        for (int np : new int[] {2, 3, 4}) {
            List<RankRun> runs = shortRun(np);
            for (RankRun r : runs) {
                // every rank receives the Bcast of rank 0's state
                assertEquals(ref.size(), r.states().size(), "np=" + np);
            }
            List<Statistics.SystemState> got = runs.get(0).states();
            for (int k = 0; k < ref.size(); k++) {
                Statistics.SystemState a = ref.get(k);
                Statistics.SystemState b = got.get(k);
                String at = "np=" + np + " statistics " + k;
                assertTrue(a.energyPot() != 0, at + ": no potential energy");
                near(a.mass(), b.mass(), a.mass(), tol, at + " mass");
                near(a.energyKin(), b.energyKin(), Math.abs(a.energyKin()), tol, at + " ekin");
                near(a.energyPot(), b.energyPot(), Math.abs(a.energyPot()), tol, at + " epot");
                near(a.energyTot(), b.energyTot(), Math.abs(a.energyKin()) + Math.abs(a.energyPot()), tol,
                        at + " etot");
                // Momentum, angular momentum and center of mass nearly cancel in galaxy: their error
                // is relative to the scale of the summands (sum of m|v|, ...) rather than to the sum.
                double pScale = momentumScale(a);
                for (int j = 0; j < 3; j++) {
                    near(a.momentum()[j], b.momentum()[j], pScale, tol, at + " momentum " + j);
                    near(a.angMomentum()[j], b.angMomentum()[j], Math.max(a.angMomentum()[3], pScale), tol,
                            at + " L " + j);
                    near(a.centerOfMass()[j], b.centerOfMass()[j], 1.0, tol, at + " cm " + j);
                }
                for (int t = 0; t < 6; t++) {
                    near(a.massComp()[t], b.massComp()[t], a.mass(), tol, at + " massComp " + t);
                    near(a.energyKinComp()[t], b.energyKinComp()[t], Math.abs(a.energyKin()), tol,
                            at + " ekinComp " + t);
                    near(a.energyPotComp()[t], b.energyPotComp()[t], Math.abs(a.energyPot()), tol,
                            at + " epotComp " + t);
                }
            }
        }
    }

    /** {@code sqrt(2 M Ekin)}: an upper bound of {@code sum m|v|}, the scale of the momentum sums. */
    private static double momentumScale(Statistics.SystemState s) {
        return Math.sqrt(2 * s.mass() * s.energyKin());
    }

    // ------------------------------------------------------------------ failures

    @Test
    void rankLocalFailureAborts() throws Exception {
        Parameters params = galaxy(SHORT_TIME_MAX).withOverride(Param.TreeAllocFactor, "0.001");
        long t0 = System.nanoTime();
        CommException e = assertThrows(CommException.class, () -> ThreadCommunicator.run(2,
                Duration.ofSeconds(20), c -> {
                    LoadedIcs ics = IcLoader.load(c, params);
                    Simulation.create(c, params, BuildOptions.none(), ics, new CpuTimers()).run(null);
                }));
        double seconds = (System.nanoTime() - t0) * 1e-9;
        Throwable cause = e;
        while (cause != null && !(cause instanceof RankLocalException)) {
            cause = cause.getCause();
        }
        assertNotNull(cause, "a RankLocalException aborted the world: " + e);
        assertTrue(cause.getMessage().contains("maximum number"), cause.getMessage());
        assertTrue(seconds < 20, "aborted after " + seconds + " s");
    }

    /**
     * A start from a snapshot file with converged smoothing lengths keeps them bit for bit on any number of ranks (so
     * they also survive the start-up exchange), and gives np=1's density and entropy, by ID.
     */
    @Test
    void snapshotStartKeepsTheHsmlOfTheFileAtEveryNp(@TempDir Path dir) throws Exception {
        Parameters icParams = GasTestIcs.params(GasTestIcs.write(dir)).withOverride(Param.OutputDir, dir.toString())
                .withOverride(Param.MaxNumNgbDeviation, "0.5");
        ThreadCommunicator.map(1, c -> {
            Simulation sim = Simulation.create(c, icParams, BuildOptions.none(), IcLoader.load(c, icParams),
                    new CpuTimers());
            Particles p = sim.particles();
            for (int i = 0; i < p.gasCount(); i++) {
                p.hsml()[i] *= 1.001;
            }
            SnapshotOutput.write(c, icParams, p, sim.icInfo(), 4, 0, 0.5, null, sim.timeline());
            return null;
        });
        String base = icParams.getString(Param.OutputDir) + icParams.getString(Param.SnapshotFileBase) + "_004";
        Parameters params = icParams.withOverride(Param.InitCondFile, base)
                .withOverride(Param.MaxNumNgbDeviation, "2");

        LoadedIcs file = IcLoader.load(new SerialCommunicator(), params, true);
        Map<Integer, Double> read = new HashMap<>();
        for (int i = 0; i < file.particles().gasCount(); i++) {
            read.put(file.particles().id()[i], file.particles().hsml()[i]);
        }
        assertEquals(GasTestIcs.N_GAS, read.size());

        Map<Integer, double[]> one = null;
        for (int np : new int[] {1, 2, 3}) {
            List<Map<Integer, double[]>> ranks = ThreadCommunicator.map(np, c -> {
                LoadedIcs ics = IcLoader.load(c, params, true);
                Parameters started = Simulation.startingAt(params, ics);
                Simulation sim = Simulation.create(c, started, BuildOptions.none(), ics, new CpuTimers());
                assertEquals(0.5, sim.time());
                Particles p = sim.particles();
                Map<Integer, double[]> m = new HashMap<>();
                for (int i = 0; i < p.gasCount(); i++) {
                    m.put(p.id()[i], new double[] {p.hsml()[i], p.density()[i], p.entropy()[i]});
                }
                return m;
            });
            Map<Integer, double[]> all = mergeDisjoint(ranks, "np=" + np);
            assertEquals(read.keySet(), all.keySet());
            one = np == 1 ? all : one;
            for (Map.Entry<Integer, double[]> e : all.entrySet()) {
                String what = "np=" + np + " ID " + e.getKey();
                double[] a = one.get(e.getKey());
                double[] b = e.getValue();
                assertEquals(read.get(e.getKey()), b[0], what + " hsml");
                assertEquals(a[1], b[1], 1e-12 * a[1], what + " density");
                assertEquals(a[2], b[2], 1e-12 * a[2], what + " entropy");
            }
        }
    }
}
