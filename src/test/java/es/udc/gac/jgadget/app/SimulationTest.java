// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.app;

import static es.udc.gac.jgadget.units.PhysicalConstants.TIMEBASE;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.SerialCommunicator;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.BuildOptions;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterException;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.cosmology.DriftKickTables;
import es.udc.gac.jgadget.gravity.BunchSizes;
import es.udc.gac.jgadget.gravity.tree.Octree;
import es.udc.gac.jgadget.integrate.PmSteps;
import es.udc.gac.jgadget.integrate.SyncPoint;
import es.udc.gac.jgadget.io.GadgetHeader;
import es.udc.gac.jgadget.io.IcLoader;
import es.udc.gac.jgadget.io.LoadedIcs;
import es.udc.gac.jgadget.io.SnapshotWriter;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.timing.CpuTimers;
import es.udc.gac.jgadget.units.PhysicalConstants;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.ThrowingSupplier;
import org.junit.jupiter.api.io.TempDir;

class SimulationTest {

    /** Period of the circular two-body orbit: separation 1, G = m = 1, speeds sqrt(0.5). */
    private static final double PERIOD = Math.PI * Math.sqrt(2.0);

    /**
     * galaxy.param with G = 1, small softenings (h = 0.028, so the force is exactly Newtonian at
     * separation 1) and the given end time and statistics interval.
     */
    private static Parameters orbitParams(double timeMax, double timeBetStatistics) throws Exception {
        return ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.GravityConstantInternal, "1")
                .withOverride(Param.SofteningHalo, "0.01")
                .withOverride(Param.SofteningHaloMaxPhys, "0.01")
                .withOverride(Param.SofteningDisk, "0.01")
                .withOverride(Param.SofteningDiskMaxPhys, "0.01")
                .withOverride(Param.ErrTolIntAccuracy, "0.005")
                .withOverride(Param.TimeMax, Double.toString(timeMax))
                .withOverride(Param.TimeBetSnapshot, Double.toString(timeMax / 2))
                .withOverride(Param.TimeBetStatistics, Double.toString(timeBetStatistics));
    }

    /** Synthetic initial conditions: the given halo particles (type 1) of mass 1. */
    private static LoadedIcs ics(double[][] pos, double[][] vel) {
        int n = pos.length;
        Particles p = Particles.allocate(n, 0);
        p.setCounts(n, 0);
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * i + k] = pos[i][k];
                p.vel()[3 * i + k] = vel[i][k];
            }
            p.mass()[i] = 1.0;
            p.id()[i] = i + 1;
            p.type()[i] = 1;
        }
        GadgetHeader h = new GadgetHeader();
        h.npart[1] = n;
        h.npartTotal[1] = n;
        return new LoadedIcs(h, p, new double[6], n, 0);
    }

    /** Two unit masses at separation 1 on a circular orbit about their center of mass. */
    private static LoadedIcs binary() {
        double v = Math.sqrt(0.5);
        return ics(new double[][] {{0.5, 0, 0}, {-0.5, 0, 0}}, new double[][] {{0, v, 0}, {0, -v, 0}});
    }

    /** Records every hook call. */
    private static final class Recorder implements SimulationListener {
        final List<Double> statTimes = new ArrayList<>();
        final List<Statistics.SystemState> states = new ArrayList<>();
        final List<Double> potentials = new ArrayList<>();
        final List<double[]> snapshots = new ArrayList<>();
        int steps;
        int forces;
        private final Particles particles;

        Recorder(Particles particles) {
            this.particles = particles;
        }

        @Override
        public void stepBegin(int step, double time, double timeStep) {
            assertEquals(steps, step);
            steps++;
        }

        @Override
        public void afterForces(int step, int tiCurrent, double time) {
            forces++;
        }

        @Override
        public void energyStatistics(double time, Statistics.SystemState state) {
            statTimes.add(time);
            states.add(state);
            potentials.add(directPotential(particles));
        }

        @Override
        public void snapshotDue(int number, int tiCurrent, double time) {
            snapshots.add(new double[] {number, tiCurrent, time});
        }
    }

    /** {@code -G m_i m_j / r} summed over pairs, G = 1 (softening negligible). */
    private static double directPotential(Particles p) {
        double e = 0;
        for (int i = 0; i < p.count(); i++) {
            for (int j = i + 1; j < p.count(); j++) {
                double dx = p.pos()[3 * i] - p.pos()[3 * j];
                double dy = p.pos()[3 * i + 1] - p.pos()[3 * j + 1];
                double dz = p.pos()[3 * i + 2] - p.pos()[3 * j + 2];
                e -= p.mass()[i] * p.mass()[j] / Math.sqrt(dx * dx + dy * dy + dz * dz);
            }
        }
        return e;
    }

    @Test
    void circularOrbitConservesEnergyAndAngularMomentum() throws Exception {
        LoadedIcs ics = binary();
        Simulation sim = Simulation.create(orbitParams(5 * PERIOD, PERIOD / 20), BuildOptions.none(), ics);
        Recorder rec = new Recorder(ics.particles());
        sim.run(rec);

        assertTrue(rec.states.size() > 90, "statistics count " + rec.states.size());
        Statistics.SystemState first = rec.states.get(0);
        assertEquals(0.0, rec.statTimes.get(0));
        assertEquals(2.0, first.mass());
        assertEquals(0.0, first.energyPot());
        double e0 = first.energyKin() + rec.potentials.get(0);
        double l0 = first.angMomentum()[3];
        assertEquals(-0.5, e0, 1e-3);
        assertEquals(Math.sqrt(0.5), l0, 1e-3);
        double maxEnergyDrift = 0;
        for (int k = 0; k < rec.states.size(); k++) {
            Statistics.SystemState s = rec.states.get(k);
            double e = s.energyKin() + rec.potentials.get(k);
            assertEquals(0.0, (e - e0) / e0, 1e-3, "energy at t=" + rec.statTimes.get(k));
            assertEquals(0.0, (s.angMomentum()[3] - l0) / l0, 1e-3, "L at t=" + rec.statTimes.get(k));
            maxEnergyDrift = Math.max(maxEnergyDrift, Math.abs((e - e0) / e0));
        }
        // With the velocities predicted to the current time (global.c) the drift is ~1e-9; with
        // the half-step velocities it would be ~1e-5.
        assertTrue(maxEnergyDrift < 1e-7, "energy drift " + maxEnergyDrift);
        // after 5 periods both bodies are back where they started
        Particles p = ics.particles();
        assertEquals(0.5, p.pos()[0], 1e-3);
        assertEquals(0.0, p.pos()[1], 1e-3);
        assertEquals(TIMEBASE, sim.tiCurrent());
        assertEquals(rec.steps, rec.forces);
        assertEquals(rec.steps, sim.step());
    }

    @Test
    void initConvertsVelocitiesForComoving() throws Exception {
        // the single-process create takes no periodic run; check_omega passing on these masses is covered by
        // periodicStep0ForcesAreFinite
        Parameters params = lcdmGasParams().withOverride(Param.PeriodicBoundariesOn, "0");
        Particles file = IcLoader.load(params).particles();
        LoadedIcs ics = IcLoader.load(params);
        asCollisionless(ics);
        Simulation sim = Simulation.create(params, BuildOptions.none(), ics);

        double a = params.getDouble(Param.TimeBegin);
        double fac = Math.sqrt(a) * a;
        Particles p = ics.particles();
        for (int k = 0; k < 3 * p.count(); k++) {
            assertEquals(file.vel()[k] * fac, p.vel()[k]);
            assertEquals(file.pos()[k], p.pos()[k]);
        }
        for (int i = 0; i < p.count(); i++) {
            assertEquals(0, p.tiBegStep()[i]);
            assertEquals(0, p.tiEndStep()[i]);
            assertEquals(1.0, p.gravCost()[i]);
        }
        assertEquals(a, sim.time());
        assertEquals(0.0, sim.timeStep());
        assertEquals(0, sim.tiCurrent());
    }

    /** These tests are about the collisionless start-up: treat the gas particles of lcdm_gas as plain ones. */
    private static void asCollisionless(LoadedIcs ics) {
        ics.particles().setCounts(ics.particles().count(), 0);
    }

    /**
     * Checks the gas state of a run from its hooks. At {@code stepBegin} of every step after step 0 (after the
     * drift, before the forces) every gas particle, active or not, must hold the drifted state of
     * {@code move_particles}: {@code VelPred = Vel + (GravAccel + HydroAccel) * dt} and
     * {@code Pressure = (Entropy + DtEntropy * dt) * Density^GAMMA} with
     * {@code dt = (Ti_Current - (Ti_begstep + Ti_endstep) / 2) * Timebase_interval} (non-comoving). Neither holds
     * if the gas drift does not run. At {@code afterForces} of every step after step 0, the hydro acceleration and
     * the signal velocity of every active gas particle must differ from the values it had after the previous force
     * computation (the hydro force runs every step, not only at step 0).
     */
    static final class GasRunChecker implements SimulationListener {
        private final Simulation sim;
        /** ID to {HydroAccel[3], MaxSignalVel} after the last force computation. */
        private final Map<Integer, double[]> hydro;
        int driftChecks;
        int hydroChecks;
        int steps;

        GasRunChecker(Simulation sim) {
            this(sim, new HashMap<>());
        }

        /**
         * With more than one rank the ranks share {@code hydro} (a concurrent map), so a particle that moved to
         * another rank in a decomposition is still compared with its values from the previous force computation.
         */
        GasRunChecker(Simulation sim, Map<Integer, double[]> hydro) {
            this.sim = sim;
            this.hydro = hydro;
        }

        @Override
        public void stepBegin(int step, double time, double timeStep) {
            steps++;
            if (step == 0) {
                return;
            }
            Particles p = sim.particles();
            double interval = sim.timeline().timebaseInterval();
            int ti = sim.tiCurrent();
            for (int i = 0; i < p.gasCount(); i++) {
                double dt = (ti - (p.tiBegStep()[i] + p.tiEndStep()[i]) / 2) * interval;
                for (int k = 0; k < 3; k++) {
                    double a = p.gravAccel()[3 * i + k] * dt + p.hydroAccel()[3 * i + k] * dt;
                    double expected = p.vel()[3 * i + k] + a;
                    double scale = Math.abs(p.vel()[3 * i + k]) + Math.abs(a) + 1e-300;
                    assertTrue(Math.abs(p.velPred()[3 * i + k] - expected) <= 1e-12 * scale,
                            "step " + step + " id " + p.id()[i] + " velPred[" + k + "] " + p.velPred()[3 * i + k]
                                    + " expected " + expected);
                }
                double pressure = (p.entropy()[i] + p.dtEntropy()[i] * dt)
                        * Math.pow(p.density()[i], PhysicalConstants.GAMMA);
                assertEquals(pressure, p.pressure()[i], 1e-12 * Math.abs(pressure),
                        "step " + step + " id " + p.id()[i] + " pressure");
                driftChecks++;
            }
        }

        @Override
        public void afterForces(int step, int tiCurrent, double time) {
            Particles p = sim.particles();
            for (int i = 0; i < p.gasCount(); i++) {
                if (p.tiEndStep()[i] != tiCurrent) {
                    continue;
                }
                double[] now = {p.hydroAccel()[3 * i], p.hydroAccel()[3 * i + 1], p.hydroAccel()[3 * i + 2],
                    p.maxSignalVel()[i]};
                double[] before = hydro.put(p.id()[i], now);
                if (step > 0) {
                    assertNotNull(before, "id " + p.id()[i]);
                    assertFalse(Arrays.equals(before, now),
                            "step " + step + " id " + p.id()[i] + ": hydro force not recomputed");
                    hydroChecks++;
                }
            }
        }
    }

    /**
     * A gas run ({@code gassphere} at np=1, TimeMax shortened to 0.02 and MaxSizeTimestep to 0.01, below
     * TimeMax - TimeBegin as C requires) ends at {@code Ti_Current = TIMEBASE}; every gas field is finite, the
     * density, smoothing length, entropy and pressure positive; every particle's step is a power of two on the
     * integer timeline, starts at a multiple of itself and does not end before the current time; the gas drift and
     * the hydro force of every step are checked by {@link GasRunChecker}.
     */
    @Test
    void gasRunAdvancesAndStaysFinite(@TempDir Path dir) throws Exception {
        Parameters params = gassphereParams(dir)
                .withOverride(Param.TimeMax, "0.02")
                .withOverride(Param.MaxSizeTimestep, "0.01");
        List<int[]> counts = ThreadCommunicator.map(1, c -> {
            LoadedIcs ics = IcLoader.load(c, params);
            Simulation sim = Simulation.create(c, params, BuildOptions.none(), ics, new CpuTimers());
            GasRunChecker checker = new GasRunChecker(sim);
            sim.run(checker);
            Particles p = sim.particles();
            assertEquals(TIMEBASE, sim.tiCurrent());
            assertEquals(0.02, sim.time(), 1e-15);
            for (int i = 0; i < p.count(); i++) {
                int beg = p.tiBegStep()[i];
                int end = p.tiEndStep()[i];
                int len = end - beg;
                assertTrue(len == 0 || (len > 0 && Integer.bitCount(len) == 1), "id " + p.id()[i] + " step " + len);
                assertTrue(len == 0 || beg % len == 0, "id " + p.id()[i] + " begins at " + beg + ", step " + len);
                assertTrue(end >= sim.tiCurrent(), "id " + p.id()[i] + " ends at " + end);
            }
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
            return new int[] {checker.steps, checker.driftChecks, checker.hydroChecks, p.gasCount()};
        });
        int[] n = counts.get(0);
        assertTrue(n[0] >= 3, "steps: " + n[0]);
        assertTrue(n[1] >= (n[0] - 1) * n[3], "drift checks: " + n[1]);
        assertTrue(n[2] > 0, "hydro checks: " + n[2]);
    }

    /** Per gas ID after {@code Simulation.create}: {density, hsml}. */
    private static Map<Integer, double[]> gasInit(int np, Parameters params) {
        List<Map<Integer, double[]>> ranks = ThreadCommunicator.map(np, c -> {
            LoadedIcs ics = IcLoader.load(c, params);
            Simulation sim = Simulation.create(c, params, BuildOptions.none(), ics, new CpuTimers());
            Particles p = sim.particles();
            Map<Integer, double[]> m = new HashMap<>();
            for (int i = 0; i < p.gasCount(); i++) {
                m.put(p.id()[i], new double[] {p.density()[i], p.hsml()[i]});
            }
            return m;
        });
        Map<Integer, double[]> all = new HashMap<>();
        for (Map<Integer, double[]> m : ranks) {
            all.putAll(m);
        }
        return all;
    }

    /**
     * {@code Simulation.create} runs the gas start-up of init.c:139-154 (gas-only tree, first guess, density): the
     * density and smoothing length of every gas particle are positive and equal np=1's at np=2 and 3, by ID, to
     * 1e-12 relative.
     */
    @Test
    void gasInitDensityMatchesNp1AtNp2And3(@TempDir Path dir) throws Exception {
        Parameters params = GasTestIcs.params(GasTestIcs.write(dir));
        Map<Integer, double[]> one = gasInit(1, params);
        assertEquals(GasTestIcs.N_GAS, one.size());
        for (double[] v : one.values()) {
            assertTrue(v[0] > 0 && v[1] > 0, "density " + v[0] + " hsml " + v[1]);
        }
        for (int np : new int[] {2, 3}) {
            Map<Integer, double[]> other = gasInit(np, params);
            assertEquals(one.keySet(), other.keySet());
            for (Map.Entry<Integer, double[]> e : one.entrySet()) {
                double[] a = e.getValue();
                double[] b = other.get(e.getKey());
                for (int k = 0; k < 2; k++) {
                    assertEquals(a[k], b[k], 1e-12 * Math.abs(a[k]), "np=" + np + " ID " + e.getKey() + " field " + k);
                }
            }
        }
    }

    /** Per ID: acc[3], then the gas fields velPred[3] - vel[3], hydroAccel[3], dtEntropy, hsml, density. */
    private static Map<Integer, double[]> step0(int np, Parameters params) {
        List<Map<Integer, double[]>> ranks = ThreadCommunicator.map(np, c -> {
            LoadedIcs ics = IcLoader.load(c, params);
            Simulation sim = Simulation.create(c, params, BuildOptions.none(), ics, new CpuTimers());
            sim.computeStep0Forces();
            assertEquals(0, sim.step());
            assertEquals(0, sim.tiCurrent());
            Particles p = sim.particles();
            Map<Integer, double[]> m = new HashMap<>();
            for (int i = 0; i < p.count(); i++) {
                double[] v = new double[12];
                for (int k = 0; k < 3; k++) {
                    v[k] = p.gravAccel()[3 * i + k];
                }
                if (i < p.gasCount()) {
                    assertEquals(0, p.type()[i]);
                    for (int k = 0; k < 3; k++) {
                        v[3 + k] = p.velPred()[3 * i + k] - p.vel()[3 * i + k];
                        v[6 + k] = p.hydroAccel()[3 * i + k];
                    }
                    v[9] = p.dtEntropy()[i];
                    v[10] = p.hsml()[i];
                    v[11] = p.density()[i];
                } else {
                    v[11] = Double.NaN; // not gas
                }
                m.put(p.id()[i], v);
            }
            return m;
        });
        Map<Integer, double[]> all = new HashMap<>();
        for (Map<Integer, double[]> m : ranks) {
            all.putAll(m);
        }
        return all;
    }

    /**
     * Step 0 up to its first force computation on gas plus halo: the start-up initialization of the gas fields
     * is that of init.c:112-154 (zero velPred offset; positive hsml and density from the start-up density; the
     * hydro fields are not zero any more, {@link #gasStep0HydroMatchesNp1AtNp2And3} covers them) and the
     * gravitational accelerations at np=2 equal np=1's, by ID, to the summation-order floor.
     */
    @Test
    void gasStep0GravityMatchesNp1AtNp2(@TempDir Path dir) throws Exception {
        Parameters params = GasTestIcs.params(GasTestIcs.write(dir));
        Map<Integer, double[]> one = step0(1, params);
        Map<Integer, double[]> two = step0(2, params);
        assertEquals(GasTestIcs.N_TOTAL, one.size());
        assertEquals(one.keySet(), two.keySet());
        double maxRel = 0;
        for (Map.Entry<Integer, double[]> e : one.entrySet()) {
            double[] a = e.getValue();
            double[] b = two.get(e.getKey());
            double norm = Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
            assertTrue(norm > 0, "ID " + e.getKey() + " has no acceleration");
            double dx = a[0] - b[0];
            double dy = a[1] - b[1];
            double dz = a[2] - b[2];
            maxRel = Math.max(maxRel, Math.sqrt(dx * dx + dy * dy + dz * dz) / norm);
            boolean gas = e.getKey() <= GasTestIcs.N_GAS;
            for (double[] v : new double[][] {a, b}) {
                if (gas) {
                    for (int k = 3; k < 6; k++) {
                        assertEquals(0.0, v[k], "ID " + e.getKey() + " field " + k);
                    }
                    // hsml and density come from the gas start-up density (init.c:139-154)
                    assertTrue(v[10] > 0, "ID " + e.getKey() + " hsml");
                    assertTrue(v[11] > 0, "ID " + e.getKey() + " density");
                } else {
                    assertTrue(Double.isNaN(v[11]), "ID " + e.getKey() + " should not be gas");
                }
            }
        }
        assertTrue(maxRel < 1e-12, "max relative acc difference np2 vs np1: " + maxRel);
    }

    /** Per gas ID after {@code computeStep0Forces}: density, hsml, numNgb, divVel, dhsml, pressure, entropy. */
    private static Map<Integer, double[]> gasStep0(int np, Parameters params) {
        List<Map<Integer, double[]>> ranks = ThreadCommunicator.map(np, c -> {
            LoadedIcs ics = IcLoader.load(c, params);
            Simulation sim = Simulation.create(c, params, BuildOptions.none(), ics, new CpuTimers());
            sim.computeStep0Forces();
            Particles p = sim.particles();
            Map<Integer, double[]> m = new HashMap<>();
            for (int i = 0; i < p.gasCount(); i++) {
                m.put(p.id()[i], new double[] {p.density()[i], p.hsml()[i], p.numNgb()[i], p.divVel()[i],
                    p.dhsmlDensityFactor()[i], p.pressure()[i], p.entropy()[i]});
            }
            return m;
        });
        Map<Integer, double[]> all = new HashMap<>();
        for (Map<Integer, double[]> m : ranks) {
            all.putAll(m);
        }
        return all;
    }

    /**
     * The gas part of step 0 (accel.c:60-76): after the gravity, {@code density()} runs again on the gravity tree.
     * Its pressure comes from the entropic function A ({@code P = A rho^GAMMA}, density.c:305-307; the start-up
     * pressure came from u), and density, hsml, numNgb, divVel, dhsml and pressure at np=2 and 3 equal np=1's, by
     * ID, to 1e-12 relative.
     */
    @Test
    void gasStep0DensityMatchesNp1AtNp2(@TempDir Path dir) throws Exception {
        Parameters params = GasTestIcs.params(GasTestIcs.write(dir));
        Map<Integer, double[]> one = gasStep0(1, params);
        assertEquals(GasTestIcs.N_GAS, one.size());
        for (Map.Entry<Integer, double[]> e : one.entrySet()) {
            double[] v = e.getValue();
            assertTrue(v[0] > 0 && v[1] > 0, "ID " + e.getKey());
            double expected = v[6] * Math.pow(v[0], PhysicalConstants.GAMMA);
            assertEquals(expected, v[5], 1e-12 * expected, "ID " + e.getKey() + ": pressure is not A rho^GAMMA");
        }
        for (int np : new int[] {2, 3}) {
            Map<Integer, double[]> other = gasStep0(np, params);
            assertEquals(one.keySet(), other.keySet());
            for (Map.Entry<Integer, double[]> e : one.entrySet()) {
                double[] a = e.getValue();
                double[] b = other.get(e.getKey());
                for (int k = 0; k < 6; k++) {
                    assertEquals(a[k], b[k], 1e-12 * Math.abs(a[k]), "np=" + np + " ID " + e.getKey() + " field " + k);
                }
            }
        }
    }

    /** Per gas ID after {@code computeStep0Forces}: hydroAccel[3], dtEntropy, maxSignalVel, density, hsml, numNgb. */
    private static Map<Integer, double[]> gasStep0Hydro(int np, Parameters params) {
        List<Map<Integer, double[]>> ranks = ThreadCommunicator.map(np, c -> {
            LoadedIcs ics = IcLoader.load(c, params);
            Simulation sim = Simulation.create(c, params, BuildOptions.none(), ics, new CpuTimers());
            sim.computeStep0Forces();
            Particles p = sim.particles();
            Map<Integer, double[]> m = new HashMap<>();
            for (int i = 0; i < p.gasCount(); i++) {
                m.put(p.id()[i], new double[] {p.hydroAccel()[3 * i], p.hydroAccel()[3 * i + 1],
                    p.hydroAccel()[3 * i + 2], p.dtEntropy()[i], p.maxSignalVel()[i], p.density()[i], p.hsml()[i],
                    p.numNgb()[i]});
            }
            return m;
        });
        Map<Integer, double[]> all = new HashMap<>();
        for (Map<Integer, double[]> m : ranks) {
            all.putAll(m);
        }
        return all;
    }

    /**
     * The hydro force of step 0 (accel.c:85-88, after density and {@code force_update_hmax}): at np=1 the fields are
     * actually computed (every particle has a positive signal velocity, the acceleration and the entropy rate are
     * not all zero), and at np=2 and 3 {@code hydroAccel}, {@code dtEntropy} and {@code maxSignalVel} equal np=1's,
     * by ID, to 1e-12 relative (the acceleration against the norm of the vector: the tree and the summation order
     * differ with the number of ranks).
     */
    @Test
    void gasStep0HydroMatchesNp1AtNp2And3(@TempDir Path dir) throws Exception {
        Parameters params = GasTestIcs.params(GasTestIcs.write(dir));
        Map<Integer, double[]> one = gasStep0Hydro(1, params);
        assertEquals(GasTestIcs.N_GAS, one.size());
        boolean anyAccel = false;
        boolean anyDtEntropy = false;
        for (Map.Entry<Integer, double[]> e : one.entrySet()) {
            double[] v = e.getValue();
            assertTrue(v[4] > 0, "ID " + e.getKey() + ": maxSignalVel " + v[4]);
            anyAccel |= v[0] != 0 || v[1] != 0 || v[2] != 0;
            anyDtEntropy |= v[3] != 0;
        }
        assertTrue(anyAccel, "hydroAccel is zero everywhere");
        assertTrue(anyDtEntropy, "dtEntropy is zero everywhere");
        for (int np : new int[] {2, 3}) {
            Map<Integer, double[]> other = gasStep0Hydro(np, params);
            assertEquals(one.keySet(), other.keySet());
            for (Map.Entry<Integer, double[]> e : one.entrySet()) {
                double[] a = e.getValue();
                double[] b = other.get(e.getKey());
                double norm = Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
                for (int k = 0; k < 3; k++) {
                    assertEquals(a[k], b[k], 1e-12 * norm, "np=" + np + " ID " + e.getKey() + " hydroAccel " + k);
                }
                assertEquals(a[3], b[3], 1e-12 * Math.abs(a[3]), "np=" + np + " ID " + e.getKey() + " dtEntropy");
                assertEquals(a[4], b[4], 1e-12 * Math.abs(a[4]), "np=" + np + " ID " + e.getKey() + " maxSignalVel");
            }
        }
    }

    /**
     * The hydro force reads the density results and does not change them: {@code Density}, {@code Hsml} and
     * {@code NumNgb} after step 0 are those of a step 0 that computes the density alone (recorded sums over the gas,
     * 1e-12 relative) and equal at np=2.
     */
    @Test
    void gasStep0HydroLeavesDensityResultsUnchanged(@TempDir Path dir) throws Exception {
        Parameters params = GasTestIcs.params(GasTestIcs.write(dir));
        for (int np : new int[] {1, 2}) {
            double[] sums = new double[4];
            for (Map.Entry<Integer, double[]> e : gasStep0Hydro(np, params).entrySet()) {
                double[] v = e.getValue();
                sums[0] += v[5];
                sums[1] += v[6];
                sums[2] += v[7];
                sums[3] += v[5] * e.getKey();
            }
            for (int k = 0; k < 4; k++) {
                assertEquals(DENSITY_ONLY_STEP0_SUMS[k], sums[k], 1e-12 * DENSITY_ONLY_STEP0_SUMS[k],
                        "np=" + np + " sum " + k);
            }
        }
    }

    /**
     * The hydro force is only called with gas: after step 0 of a gas-free run (here the binary) the HYDRO and
     * HYD_* timers are exactly 0, while with gas they have been charged by {@code HydroForce}.
     */
    @Test
    void hydroTimersAreChargedOnlyWithGas(@TempDir Path dir) throws Exception {
        CpuTimers galaxy = new CpuTimers();
        Simulation.create(orbitParams(1, 1), BuildOptions.none(), binary(), galaxy).computeStep0Forces();
        CpuTimers gas = new CpuTimers();
        Parameters params = GasTestIcs.params(GasTestIcs.write(dir));
        Simulation.create(params, BuildOptions.none(), IcLoader.load(new es.udc.gac.jgadget.comm.SerialCommunicator(),
                params), gas).computeStep0Forces();
        for (CpuTimers.Category cat : new CpuTimers.Category[] {CpuTimers.Category.HYDRO,
            CpuTimers.Category.HYD_COMP_WALK, CpuTimers.Category.HYD_COMM_SUMM, CpuTimers.Category.HYD_IMBALANCE}) {
            assertEquals(0.0, galaxy.get(cat), "gas-free " + cat);
        }
        assertTrue(gas.get(CpuTimers.Category.HYDRO) > 0, "HYDRO with gas");
        assertTrue(gas.get(CpuTimers.Category.HYD_COMP_WALK) > 0, "HYD_COMP_WALK with gas");
    }

    /** Sums of density, hsml, numNgb and ID-weighted density of the gas after a step 0 without the hydro force. */
    private static final double[] DENSITY_ONLY_STEP0_SUMS = {48.56253192457923, 168.20129233060905, 15138.038528865456,
        7473.9822286331255};

    /**
     * After step 0, {@code force_update_hmax} has raised the gravity tree's {@code hmax}: on every rank the root's
     * value covers the largest smoothing length of all the ranks' gas ({@code hmax} is an upper bound).
     */
    @Test
    void rootHmaxCoversMaxHsmlAfterStep0(@TempDir Path dir) throws Exception {
        Parameters params = GasTestIcs.params(GasTestIcs.write(dir));
        int np = 3;
        List<double[]> ranks = ThreadCommunicator.map(np, c -> {
            LoadedIcs ics = IcLoader.load(c, params);
            Simulation sim = Simulation.create(c, params, BuildOptions.none(), ics, new CpuTimers());
            sim.computeStep0Forces();
            Particles p = sim.particles();
            double maxHsml = 0;
            for (int i = 0; i < p.gasCount(); i++) {
                maxHsml = Math.max(maxHsml, p.hsml()[i]);
            }
            Octree tree = sim.gravity().tree();
            return new double[] {maxHsml, tree.hmax()[tree.rootNode() - tree.firstNode()]};
        });
        double globalMax = 0;
        for (double[] r : ranks) {
            globalMax = Math.max(globalMax, r[0]);
        }
        assertTrue(globalMax > 0);
        for (int r = 0; r < np; r++) {
            assertTrue(ranks.get(r)[1] >= globalMax, "rank " + r + ": root hmax " + ranks.get(r)[1]
                    + " < max hsml " + globalMax);
        }
    }

    /**
     * Writes {@code dir/clumpic_000}: {@code nGas} gas particles (IDs 1..nGas) in a ball of radius {@code r} about
     * {@code center} and {@code nHalo} halo particles spread uniformly over the unit cube (the DensityTest
     * clump-and-halo pattern), seeded.
     */
    static Path writeClumpAndHalo(Path dir, int nGas, double[] center, double r, int nHalo)
            throws Exception {
        int n = nGas + nHalo;
        Particles p = Particles.allocate(n, nGas);
        p.setCounts(n, nGas);
        Random rnd = new Random(77);
        for (int i = 0; i < n; i++) {
            p.id()[i] = i + 1;
            p.type()[i] = (byte) (i < nGas ? 0 : 1);
            p.mass()[i] = (i < nGas ? 1.0 : 2.0) / n * (1 + 0.1 * rnd.nextDouble());
            for (int k = 0; k < 3; k++) {
                p.vel()[3 * i + k] = 0.1 * rnd.nextGaussian();
            }
            if (i < nGas) {
                double x;
                double y;
                double z;
                do {
                    x = 2 * rnd.nextDouble() - 1;
                    y = 2 * rnd.nextDouble() - 1;
                    z = 2 * rnd.nextDouble() - 1;
                } while (x * x + y * y + z * z > 1);
                p.pos()[3 * i] = center[0] + r * x;
                p.pos()[3 * i + 1] = center[1] + r * y;
                p.pos()[3 * i + 2] = center[2] + r * z;
                p.entropy()[i] = 1 + 0.01 * p.id()[i];
            } else {
                for (int k = 0; k < 3; k++) {
                    p.pos()[3 * i + k] = rnd.nextDouble();
                }
            }
        }
        SnapshotWriter.write(dir, "clumpic", 0, 1, 1, new GadgetHeader(), p);
        return dir.resolve("clumpic_000");
    }

    /** One rank after {@code create} and {@code computeStep0Forces}: gas count, gas fields by ID, max hsml, hmax. */
    private record ClumpRank(int gasCount, Map<Integer, double[]> gas, double maxHsml, double rootHmax) {
    }

    private static List<ClumpRank> clumpStep0(int np, Parameters params) {
        return ThreadCommunicator.map(np, c -> {
            LoadedIcs ics = IcLoader.load(c, params);
            Simulation sim = Simulation.create(c, params, BuildOptions.none(), ics, new CpuTimers());
            sim.computeStep0Forces();
            Particles p = sim.particles();
            Map<Integer, double[]> m = new HashMap<>();
            double maxHsml = 0;
            for (int i = 0; i < p.gasCount(); i++) {
                m.put(p.id()[i], new double[] {p.density()[i], p.hsml()[i]});
                maxHsml = Math.max(maxHsml, p.hsml()[i]);
            }
            Octree tree = sim.gravity().tree();
            return new ClumpRank(p.gasCount(), m, maxHsml, tree.hmax()[tree.rootNode() - tree.firstNode()]);
        });
    }

    /**
     * All the gas in a small clump inside one octant of a uniform halo: at np=4 some rank holds no gas, yet it takes
     * part in every collective of the gas start-up (gas-only tree with zero gas, pseudo-particle update) and of
     * step 0. Density and hsml equal np=1's by ID to 1e-12 relative, and every rank's root hmax covers the global
     * max hsml.
     */
    @Test
    void rankWithoutGasTakesPartInGasStartUpAndStep0(@TempDir Path dir) throws Exception {
        // PartAllocFactor 5: MaxPartSph = 5 * 300 / 4 = 375 lets one rank hold all the gas
        Parameters params = GasTestIcs.params(writeClumpAndHalo(dir, 300, new double[] {0.05, 0.05, 0.05}, 0.04,
                3000)).withOverride(Param.PartAllocFactor, "5");
        List<ClumpRank> four = clumpStep0(4, params);
        int gasTotal = 0;
        boolean someRankWithoutGas = false;
        for (ClumpRank r : four) {
            gasTotal += r.gasCount();
            someRankWithoutGas |= r.gasCount() == 0;
        }
        assertEquals(300, gasTotal);
        int[] counts = four.stream().mapToInt(ClumpRank::gasCount).toArray();
        assertTrue(someRankWithoutGas, "precondition: some rank must hold no gas, counts "
                + Arrays.toString(counts));

        List<ClumpRank> one = clumpStep0(1, params);
        Map<Integer, double[]> ref = one.get(0).gas();
        Map<Integer, double[]> all = new HashMap<>();
        double globalMax = 0;
        for (ClumpRank r : four) {
            all.putAll(r.gas());
            globalMax = Math.max(globalMax, r.maxHsml());
        }
        assertEquals(300, ref.size());
        assertEquals(ref.keySet(), all.keySet());
        for (Map.Entry<Integer, double[]> e : ref.entrySet()) {
            double[] a = e.getValue();
            double[] b = all.get(e.getKey());
            assertTrue(a[0] > 0 && a[1] > 0, "ID " + e.getKey());
            for (int k = 0; k < 2; k++) {
                assertEquals(a[k], b[k], 1e-12 * Math.abs(a[k]), "ID " + e.getKey() + " field " + k);
            }
        }
        assertTrue(globalMax > 0);
        for (int r = 0; r < four.size(); r++) {
            assertTrue(four.get(r).rootHmax() >= globalMax, "rank " + r + ": root hmax " + four.get(r).rootHmax()
                    + " < max hsml " + globalMax);
        }
    }

    /**
     * {@code hasGas()} is the global gas count: true on every rank at np=4 even where a rank holds no gas (the
     * clump-and-halo setup), and false for a gas-free (galaxy) run.
     */
    @Test
    void hasGasIsGlobalOnARankWithoutGas(@TempDir Path dir) throws Exception {
        Parameters params = GasTestIcs.params(writeClumpAndHalo(dir, 300, new double[] {0.05, 0.05, 0.05}, 0.04,
                3000)).withOverride(Param.PartAllocFactor, "5");
        List<int[]> four = ThreadCommunicator.map(4, c -> {
            LoadedIcs ics = IcLoader.load(c, params);
            Simulation sim = Simulation.create(c, params, BuildOptions.none(), ics, new CpuTimers());
            return new int[] {sim.particles().gasCount(), sim.hasGas() ? 1 : 0};
        });
        boolean someRankWithoutGas = false;
        for (int r = 0; r < four.size(); r++) {
            someRankWithoutGas |= four.get(r)[0] == 0;
            assertEquals(1, four.get(r)[1], "rank " + r + " (gas " + four.get(r)[0] + ")");
        }
        assertTrue(someRankWithoutGas, "precondition: some rank must hold no gas");

        Parameters galaxy = orbitParams(1.0, 0.5);
        Simulation sim = Simulation.create(galaxy, BuildOptions.none(),
                ics(new double[][] {{0, 0, 0}, {1, 0, 0}}, new double[][] {{0, 0, 0}, {0, 0, 0}}));
        assertFalse(sim.hasGas());
    }

    /** gassphere.param reading the test copy of the gassphere initial conditions. */
    private static Parameters gassphereParams(Path dir) throws Exception {
        return ParameterFile.parse(TestResources.path("params/gassphere.param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/gassphere_littleendian.dat").toString())
                .withOverride(Param.OutputDir, dir.toString());
    }

    /** The {@code ngb iteration} lines of {@code text}. */
    private static List<String> ngbLines(String text) {
        List<String> lines = new ArrayList<>();
        for (String l : text.split("\n")) {
            if (l.startsWith("ngb iteration")) {
                lines.add(l);
            }
        }
        return lines;
    }

    /**
     * gassphere at np=1: the start-up density repeats for 1448/928/616/536/336/96 particles (C's sequence), and the
     * step-0 density starts from the converged smoothing lengths, so it needs no extra iteration (no
     * {@code ngb iteration} line). The step-0 density does print to the log: with every hsml doubled before step 0
     * it iterates.
     */
    @Test
    void gasStep0ReusesConvergedHsmlWithoutExtraIterations(@TempDir Path dir) throws Exception {
        Parameters params = gassphereParams(dir);
        for (boolean perturb : new boolean[] {false, true}) {
            List<String[]> logs = ThreadCommunicator.map(1, c -> {
                ByteArrayOutputStream bytes = new ByteArrayOutputStream();
                PrintStream log = new PrintStream(bytes, true, StandardCharsets.UTF_8);
                LoadedIcs ics = IcLoader.load(c, params);
                Simulation sim = Simulation.create(c, params, BuildOptions.none(), ics, new CpuTimers(), log);
                String init = bytes.toString(StandardCharsets.UTF_8);
                if (perturb) {
                    Particles p = sim.particles();
                    for (int i = 0; i < p.gasCount(); i++) {
                        p.hsml()[i] *= 2;
                    }
                }
                sim.computeStep0Forces();
                String all = bytes.toString(StandardCharsets.UTF_8);
                return new String[] {init, all.substring(init.length())};
            });
            String init = logs.get(0)[0];
            String step0 = logs.get(0)[1];
            assertEquals(List.of("ngb iteration 1: need to repeat for 0000001448 particles.",
                    "ngb iteration 2: need to repeat for 0000000928 particles.",
                    "ngb iteration 3: need to repeat for 0000000616 particles.",
                    "ngb iteration 4: need to repeat for 0000000536 particles.",
                    "ngb iteration 5: need to repeat for 0000000336 particles.",
                    "ngb iteration 6: need to repeat for 0000000096 particles."), ngbLines(init), init);
            // C order: the statistics of the start-up decomposition come before the start-up density lines
            assertTrue(init.indexOf("domain decomposition done.") >= 0
                    && init.indexOf("domain decomposition done.") < init.indexOf("ngb iteration"), init);
            if (perturb) {
                assertFalse(ngbLines(step0).isEmpty(), "perturbed hsml: the step-0 density should iterate");
            } else {
                assertEquals(List.of(), ngbLines(step0), step0);
            }
        }
    }

    @Test
    void checkOmegaRejectsInconsistentMass() throws Exception {
        Parameters params = lcdmGasParams().withOverride(Param.Omega0, "0.5").withOverride(Param.OmegaLambda, "0.5");
        LoadedIcs ics = IcLoader.load(params);
        // check_omega runs in periodic runs only, which need the create with a domain decomposition
        ParameterException e = assertThrows(ParameterException.class,
                () -> Simulation.create(new SerialCommunicator(), params, periodicPm(), ics, new CpuTimers()));
        assertTrue(e.getMessage().contains("Omega=0.5"), e.getMessage());
    }

    @Test
    void singleParticleRunsToTimeMax() throws Exception {
        Parameters params = orbitParams(0.1, 0.01);
        LoadedIcs ics = ics(new double[][] {{1, 2, 3}}, new double[][] {{1, 0, -2}});
        Simulation sim = Simulation.create(params, BuildOptions.none(), ics);
        Recorder rec = new Recorder(ics.particles());
        sim.run(rec);

        Particles p = ics.particles();
        assertEquals(TIMEBASE, sim.tiCurrent());
        assertEquals(0.1, sim.time(), 1e-15);
        assertEquals(1.1, p.pos()[0], 1e-12);
        assertEquals(2.0, p.pos()[1], 1e-12);
        assertEquals(2.8, p.pos()[2], 1e-12);
        assertEquals(1.0, p.vel()[0]);
        assertEquals(0.0, p.gravAccel()[0]);
        assertFalse(rec.states.isEmpty());
    }

    @Test
    void stopsAtTimeMax() throws Exception {
        double timeMax = 0.5;
        LoadedIcs ics = binary();
        Simulation sim = Simulation.create(orbitParams(timeMax, 1e-4), BuildOptions.none(), ics);
        Recorder rec = new Recorder(ics.particles());
        sim.run(rec);

        double last = rec.statTimes.get(rec.statTimes.size() - 1);
        assertTrue(last >= timeMax - sim.timeStep(), "last statistics at " + last);
        assertEquals(timeMax, last, 1e-15);
        assertEquals(TIMEBASE, sim.tiCurrent());

        // snapshots at 0, TimeMax/2 and TimeMax from the schedule, then the final one at TimeMax
        assertEquals(4, rec.snapshots.size());
        for (int k = 0; k < 4; k++) {
            assertEquals(k, (int) rec.snapshots.get(k)[0]);
        }
        assertEquals(0.0, rec.snapshots.get(0)[2]);
        assertEquals(TIMEBASE, (int) rec.snapshots.get(3)[1]);
        assertEquals(timeMax, rec.snapshots.get(3)[2], 1e-15);
    }

    @Test
    void computePotentialEnergyFillsEnergyPot(@TempDir Path tmp) throws Exception {
        Path config = tmp.resolve("Config.sh");
        Files.writeString(config, "UNEQUALSOFTENINGS\nCOMPUTE_POTENTIAL_ENERGY\n");
        LoadedIcs ics = binary();
        Simulation sim = Simulation.create(orbitParams(PERIOD, PERIOD / 20), BuildOptions.parse(config), ics);
        Recorder rec = new Recorder(ics.particles());
        sim.run(rec);

        assertTrue(rec.states.size() > 15, "statistics count " + rec.states.size());
        for (int k = 0; k < rec.states.size(); k++) {
            Statistics.SystemState s = rec.states.get(k);
            double direct = rec.potentials.get(k);
            String at = "t=" + rec.statTimes.get(k);
            assertEquals(direct, s.energyPot(), 1e-12 * Math.abs(direct), at);
            assertEquals(direct, s.energyPotComp()[1], 1e-12 * Math.abs(direct), at);
            assertEquals(s.energyKin() + s.energyPot(), s.energyTot(), 1e-15, at);
        }
    }

    /**
     * Eight unit masses (type 1) at rest, spread over a cube of side 20, in a store of 5000: with so few particles the
     * top tree of the decomposed path refines every occupied node to the deepest level, and the node budget
     * ({@code TreeAllocFactor * capacity}) must hold it.
     */
    private static LoadedIcs eightBodies() {
        return eightBodiesRank(0, 1);
    }

    /** Rank {@code rank} of {@code size} of {@link #eightBodies}: bodies {@code i} with {@code i % size == rank}. */
    private static LoadedIcs eightBodiesRank(int rank, int size) {
        int total = 8;
        Particles p = Particles.allocate(5000, 0);
        Random rnd = new Random(4321);
        int n = 0;
        for (int i = 0; i < total; i++) {
            double[] x = new double[3];
            for (int k = 0; k < 3; k++) {
                x[k] = 20 * (rnd.nextDouble() - 0.5);
            }
            if (i % size != rank) {
                continue;
            }
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * n + k] = x[k];
            }
            p.mass()[n] = 1.0;
            p.id()[n] = i + 1;
            p.type()[n] = 1;
            n++;
        }
        p.setCounts(n, 0);
        GadgetHeader h = new GadgetHeader();
        h.npart[1] = n;
        h.npartTotal[1] = total;
        return new LoadedIcs(h, p, new double[6], total, 0);
    }

    /** The union of the particles of several ranks (pos, vel, id) as one store. */
    private static Particles merge(List<Particles> parts) {
        int n = 0;
        for (Particles q : parts) {
            n += q.count();
        }
        Particles all = Particles.allocate(n, 0);
        all.setCounts(n, 0);
        int at = 0;
        for (Particles q : parts) {
            for (int i = 0; i < q.count(); i++, at++) {
                all.id()[at] = q.id()[i];
                for (int k = 0; k < 3; k++) {
                    all.pos()[3 * at + k] = q.pos()[3 * i + k];
                    all.vel()[3 * at + k] = q.vel()[3 * i + k];
                }
            }
        }
        return all;
    }

    /**
     * FNV-1a of the id, position and velocity bit patterns of every particle, in id order (the particles are reordered
     * by the decomposition), plus the step count and {@code Ti_Current}.
     */
    private static long checksum(Particles p, int steps, int tiCurrent) {
        Integer[] order = new Integer[p.count()];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (a, b) -> Long.compare(p.id()[a], p.id()[b]));
        long h = 0xcbf29ce484222325L;
        long[] words = new long[3];
        words[0] = steps;
        words[1] = tiCurrent;
        for (int w = 0; w < 2; w++) {
            h = (h ^ words[w]) * 0x100000001b3L;
        }
        for (int i : order) {
            h = (h ^ p.id()[i]) * 0x100000001b3L;
            for (int k = 0; k < 3; k++) {
                h = (h ^ Double.doubleToRawLongBits(p.pos()[3 * i + k])) * 0x100000001b3L;
                h = (h ^ Double.doubleToRawLongBits(p.vel()[3 * i + k])) * 0x100000001b3L;
            }
        }
        return h;
    }

    /** Checksums of a run without PMGRID, used as regression reference (see the test). */
    private static final long NO_PM_SERIAL = 3082155818183189472L;
    private static final long NO_PM_NP3 = 2898052820241763109L;

    /**
     * The path without PM gives bit for bit the recorded results: eight bodies run to TimeMax = 2, with the
     * single-process {@code create} (never decomposes) and with np = 3 (decomposed, merged by id). The constants are
     * checksums recorded from an earlier version of this code: a change in them means that the results without PM
     * have changed.
     */
    @Test
    void pmPathLeavesNoPmRunBitIdentical() throws Exception {
        Parameters params = orbitParams(2, 0.5).withOverride(Param.PartAllocFactor, "5");
        BuildOptions none = BuildOptions.none();
        LoadedIcs ics = eightBodies();
        Simulation serial = Simulation.create(params, none, ics);
        serial.run(SimulationListener.NONE);
        long serialSum = checksum(serial.particles(), serial.step(), serial.tiCurrent());

        List<Particles> parts = ThreadCommunicator.map(3, c -> {
            LoadedIcs mine = eightBodiesRank(c.rank(), c.size());
            Simulation sim = Simulation.create(c, params, none, mine, new CpuTimers(), null);
            sim.run(SimulationListener.NONE);
            return sim.particles();
        });
        long np3Sum = checksum(merge(parts), 0, 0);
        assertEquals(NO_PM_SERIAL, serialSum);
        assertEquals(NO_PM_NP3, np3Sum);
    }

    /**
     * The parameters of the PM runs of these tests: {@code MaxSizeTimestep} 0.5 (galaxy.param's 0.01 would make every
     * particle step a PM step, since the PM step is the power of two below it), and room for the empty-rank run.
     */
    private static Parameters pmRunParams() throws Exception {
        return orbitParams(2, 0.5).withOverride(Param.PartAllocFactor, "20")
                .withOverride(Param.MaxSizeTimestep, "0.5");
    }

    /** {@code PMGRID=8}, {@code ENLARGEREGION=1.2}, non-periodic: the small TreePM setup of these tests. */
    private static BuildOptions pm8() throws ParameterException {
        return BuildOptions.parse("PMGRID=8\nENLARGEREGION=1.2\n", "Config.sh");
    }

    /**
     * With PMGRID, {@link Simulation#create} prints the PM region on rank 0 ({@code pm_init_regionsize}) after the
     * start-up, and step 0 computes the long-range force.
     */
    @Test
    void pmGridComputesStep0AndPrintsTheRegion() throws Exception {
        Parameters params = orbitParams(1, 1);
        BuildOptions options = pm8();
        List<String> logs = ThreadCommunicator.map(1, c -> {
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            PrintStream log = new PrintStream(bytes, true, StandardCharsets.UTF_8);
            Simulation sim = Simulation.create(c, params, options, eightBodies(), new CpuTimers(), log);
            String created = bytes.toString(StandardCharsets.UTF_8);
            assertNotNull(sim.pmSteps());

            Simulation step0 = Simulation.create(c, params, options, eightBodies(), new CpuTimers(), null);
            step0.computeStep0Forces();
            Particles p = step0.particles();
            for (int i = 0; i < p.count(); i++) {
                double pm = Math.abs(p.gravPM()[3 * i]) + Math.abs(p.gravPM()[3 * i + 1])
                        + Math.abs(p.gravPM()[3 * i + 2]);
                assertTrue(pm > 0 && Double.isFinite(pm), "particle " + i);
            }
            return created;
        });
        String log = logs.get(0);
        int at = log.indexOf("\nAllowed region for isolated PM mesh (coarse):\n");
        assertTrue(at > log.indexOf("domain decomposition done."), log);
        assertTrue(log.endsWith("\n\n"), log);
    }

    /** Without PMGRID there is no PM step. */
    @Test
    void noPmStepsWithoutPmGrid() throws Exception {
        Simulation sim = Simulation.create(orbitParams(1, 1), BuildOptions.none(), binary());
        assertEquals(null, sim.pmSteps());
    }

    /**
     * Counts the steps, the PM steps (by {@link PmSteps#isPmStep}), the steps at which the long-range force was
     * recomputed (the sum of {@code gravPM} changed) and the energy of a run.
     */
    private static final class PmRecorder implements SimulationListener {
        final Simulation sim;
        int steps;
        int pmSteps;
        int gravPmChanges;
        /** The steps that are PM steps (the PM force is computed there) and the steps that decomposed the domain. */
        final List<Integer> pmStepNumbers = new ArrayList<>();
        final List<Integer> decomposedSteps = new ArrayList<>();
        double lastGravPmSum = Double.NaN;
        final List<Double> energies = new ArrayList<>();
        /** Statistics times at which the kinetic energy with the long-range kick differs from the one without. */
        int kineticDiffers;

        PmRecorder(Simulation sim) {
            this.sim = sim;
        }

        @Override
        public void afterForces(int step, int tiCurrent, double time) {
            steps++;
            if (sim.pmSteps().isPmStep(tiCurrent)) {
                pmSteps++;
                pmStepNumbers.add(step);
            }
            double sum = 0;
            for (int k = 0; k < 3 * sim.particles().count(); k++) {
                sum += sim.particles().gravPM()[k];
            }
            if (sum != lastGravPmSum) {
                gravPmChanges++;
            }
            lastGravPmSum = sum;
        }

        @Override
        public void domainDecomposition(int step) {
            decomposedSteps.add(step);
        }

        @Override
        public void energyStatistics(double time, Statistics.SystemState state) {
            energies.add(state.energyTot());
            Statistics.SystemState without = Statistics.compute(new SerialCommunicator(), sim.particles(),
                    sim.timeline(), sim.driftKickTables(), sim.tiCurrent(), null, null);
            if (without.energyKin() != state.energyKin()) {
                kineticDiffers++;
            }
        }
    }

    /**
     * A full run with PMGRID=8 (eight bodies, ENLARGEREGION=1.2, non-periodic, np = 1) runs to {@code TIMEBASE}
     * without exception, with finite positions and total energy, and with the long-range kick only at a fraction of
     * the steps.
     */
    @Test
    void fullRunWithPmGridRuns() throws Exception {
        Parameters params = pmRunParams();
        BuildOptions options = pm8();
        List<PmRecorder> recs = ThreadCommunicator.map(1, c -> {
            Simulation sim = Simulation.create(c, params, options, eightBodies(), new CpuTimers(), null);
            PmRecorder rec = new PmRecorder(sim);
            sim.run(rec);
            assertEquals(TIMEBASE, sim.tiCurrent());
            Particles p = sim.particles();
            for (int k = 0; k < 3 * p.count(); k++) {
                assertTrue(Double.isFinite(p.pos()[k]) && Double.isFinite(p.vel()[k]), "coordinate " + k);
            }
            return rec;
        });
        PmRecorder rec = recs.get(0);
        assertTrue(rec.energies.size() >= 4, "statistics " + rec.energies.size());
        for (double e : rec.energies) {
            assertTrue(Double.isFinite(e), "energy " + rec.energies);
        }
        assertTrue(rec.pmSteps >= 2, "PM steps " + rec.pmSteps);
        assertTrue(rec.pmSteps < rec.steps, "PM steps " + rec.pmSteps + " of " + rec.steps);
        // the long-range force is recomputed at the PM steps only (accel.c:35), not at every step
        assertEquals(rec.pmSteps, rec.gravPmChanges);
        // the statistics include the long-range kick of the velocities
        assertTrue(rec.kineticDiffers > 0, "kinetic energy with and without the PM kick never differs");
    }

    /**
     * The decomposition is forced at every PM-end step (domain.c:67-72), before the PM force, whatever the counter of
     * forces since the last decomposition says. With {@code TreeDomainUpdateFrequency} 1000 (8000 force updates for
     * eight bodies) the counter never triggers in this run, so a decomposition at a step can only come from a forcing:
     * the one of {@code domain_Decomposition} at the PM end itself (the forcing of the time stepper, timestep.c:76-80,
     * acts on the step after the kick, which is a PM end only if the PM step is one particle step long).
     */
    @Test
    void pmEndStepsForceTheDecomposition() throws Exception {
        Parameters params = pmRunParams().withOverride(Param.TreeDomainUpdateFrequency, "1000");
        BuildOptions options = pm8();
        List<PmRecorder> recs = ThreadCommunicator.map(1, c -> {
            Simulation sim = Simulation.create(c, params, options, eightBodies(), new CpuTimers(), null);
            PmRecorder rec = new PmRecorder(sim);
            sim.run(rec);
            return rec;
        });
        PmRecorder rec = recs.get(0);
        assertTrue(rec.pmStepNumbers.size() >= 3, "PM steps " + rec.pmStepNumbers);
        // precondition: the decomposition is not redone at every step
        assertTrue(rec.decomposedSteps.size() < rec.steps / 2,
                "decompositions " + rec.decomposedSteps.size() + " of " + rec.steps + " steps");
        // a PM step that follows another PM step directly would be decomposed by the forcing of the time stepper
        boolean separated = false;
        for (int k = 1; k < rec.pmStepNumbers.size(); k++) {
            separated |= rec.pmStepNumbers.get(k) > rec.pmStepNumbers.get(k - 1) + 1;
        }
        assertTrue(separated, "precondition: PM steps are several particle steps long " + rec.pmStepNumbers);
        for (int step : rec.pmStepNumbers) {
            assertTrue(rec.decomposedSteps.contains(step), "PM step " + step + " did not decompose: "
                    + rec.decomposedSteps);
        }
        // and only the PM ends decompose here (the kick-time forcing makes the step after a PM end decompose too)
        for (int step : rec.decomposedSteps) {
            assertTrue(rec.pmStepNumbers.contains(step) || rec.pmStepNumbers.contains(step - 1),
                    "decomposition at step " + step + " without a PM end before it: " + rec.decomposedSteps);
        }
    }

    /**
     * A comoving TreePM run (non-periodic, no gas) with a real time-step hierarchy: a tight heavy pair and six light
     * far bodies give several particle steps per PM step (77 steps, 15 PM ends at the time of writing). Every PM end is
     * a full step (run.c:176-180: {@code Flag_FullStep = 1}, which makes {@code advance_and_find_timesteps} recompute
     * {@code dt_displacement}).
     *
     * <p>The assertion pins an invariant of THIS run, not a rule of C. The forced flag and the clamp of {@code min_glob}
     * did not matter here: measured, every PM end was a full step and the run ends in a bit-identical state (same
     * checksum of ids, positions and velocities) with and without {@link SyncPoint#setPmSteps}. They can matter in
     * general, through the alignment rule of timestep.c:353-357, which holds for the particles and for the PM step: with
     * an old PM step of 8 ending at E = 16, a new {@code dt_displacement} that allows 32 and
     * {@code (TIMEBASE - 16) % 32 = 16}, the PM step stays at 8 and ends at 24, while a particle active at 16 with a
     * candidate step of 16 ({@code (TIMEBASE - 16) % 16 = 0}) goes to 16 and ends at 32. One such particle makes the PM
     * end at 24 not a natural full step (the forced flag then changes {@code dt_displacement}); if all particles are
     * like that, {@code min_glob = 32 > 24} and the clamp acts. The wiring is checked by identity in
     * {@link #syncPointSharesThePmSteps}; the clamp and the flag themselves by the unit tests of {@code SyncPoint}.
     */
    @Test
    void comovingPmRunWithAHierarchyHasFullStepsAtPmEnds() throws Exception {
        Parameters params = ParameterFile.parse(TestResources.path("params/lcdm_gas.param"))
                .withOverride(Param.PeriodicBoundariesOn, "0").withOverride(Param.OutputListOn, "0")
                .withOverride(Param.TimeBegin, "0.1").withOverride(Param.TimeMax, "0.6")
                .withOverride(Param.TimeOfFirstSnapshot, "0.1").withOverride(Param.TimeBetSnapshot, "1.5")
                .withOverride(Param.PartAllocFactor, "20").withOverride(Param.TimeBetStatistics, "10")
                .withOverride(Param.MaxSizeTimestep, "0.3");
        BuildOptions options = pm8();
        List<int[]> res = ThreadCommunicator.map(1, c -> {
            LoadedIcs ics = eightBodies();
            double[][] x = {{400, 0, 0}, {-400, 0, 0}, {8000, 3000, 0}, {-7000, 2000, 1000}, {0, 9000, -2000},
                {1000, -8000, 3000}, {-5000, -5000, 5000}, {6000, 6000, -6000}};
            for (int i = 0; i < ics.particles().count(); i++) {
                ics.particles().mass()[i] = i < 2 ? 3000 : 100;
                for (int k = 0; k < 3; k++) {
                    ics.particles().pos()[3 * i + k] = x[i][k];
                }
            }
            Simulation sim = Simulation.create(c, params, options, ics, new CpuTimers(), null);
            int[] n = new int[3];
            sim.run(new SimulationListener() {
                @Override
                public void afterForces(int step, int tiCurrent, double time) {
                    n[0]++;
                    if (sim.pmSteps().isPmStep(tiCurrent)) {
                        n[1]++;
                        if (!sim.fullStep()) {
                            n[2]++;
                        }
                    }
                }
            });
            assertEquals(TIMEBASE, sim.tiCurrent());
            return n;
        });
        int steps = res.get(0)[0];
        int pmEnds = res.get(0)[1];
        assertTrue(pmEnds >= 5 && steps >= 3 * pmEnds, "hierarchy: " + steps + " steps, " + pmEnds + " PM ends");
        assertEquals(0, res.get(0)[2], "PM ends that are not full steps");
    }

    /**
     * {@code All.CPU_PM} (accel.c:35-41): the time of {@code long_range_force} accumulates in the {@code PM} timer
     * after a PM step, and a run without PMGRID leaves it at zero.
     */
    @Test
    void cpuPmColumnAccumulates() throws Exception {
        Parameters params = orbitParams(1, 1);
        CpuTimers pmTimers = new CpuTimers();
        Simulation pm = Simulation.create(new SerialCommunicator(), params, pm8(),
                eightBodies(), pmTimers);
        assertEquals(0.0, pmTimers.get(CpuTimers.Category.PM), "nothing is charged before the first force");
        pm.computeStep0Forces();
        double afterStep0 = pmTimers.get(CpuTimers.Category.PM);
        assertTrue(afterStep0 > 0, "PM time " + afterStep0);
        // charged exactly once: the PM timer is the PM seconds of the only force computation so far
        assertEquals(pm.gravity().lastPmSeconds(), afterStep0);

        CpuTimers plainTimers = new CpuTimers();
        Simulation plain = Simulation.create(new SerialCommunicator(), params, BuildOptions.none(), eightBodies(),
                plainTimers);
        plain.computeStep0Forces();
        assertEquals(0.0, plainTimers.get(CpuTimers.Category.PM));
        assertTrue(plainTimers.get(CpuTimers.Category.GRAVITY) > 0);
    }

    /**
     * C's {@code CPU_Gravity} starts after {@code long_range_force} (accel.c:34-54): the PM time is in the PM column
     * only. With a 64-point PM mesh and eight bodies the long-range force takes orders of magnitude longer than the
     * tree, so a GRAVITY column that also held the PM time would be about as large as the PM column.
     */
    @Test
    void gravityColumnExcludesThePmTime() throws Exception {
        BuildOptions big = BuildOptions.parse("PMGRID=64\nENLARGEREGION=1.2\n", "Config.sh");
        CpuTimers timers = new CpuTimers();
        Simulation sim = Simulation.create(new SerialCommunicator(), orbitParams(1, 1), big, eightBodies(), timers);
        sim.computeStep0Forces();
        double pm = timers.get(CpuTimers.Category.PM);
        double gravity = timers.get(CpuTimers.Category.GRAVITY);
        assertTrue(pm > 0.01, "PM time " + pm);
        assertTrue(gravity < 0.5 * pm, "GRAVITY " + gravity + " must not include PM " + pm);
    }

    /**
     * The export buffers are sized as the C build: {@code BunchSizes.force(BufferSize, UNEQUALSOFTENINGS)}.
     */
    @Test
    void bunchSizeForceUsesUnequalSoftenings() throws Exception {
        Parameters params = orbitParams(1, 1);
        int mb = params.getInt(Param.BufferSize);
        BuildOptions unequal = BuildOptions.parse("UNEQUALSOFTENINGS\n", "Config.sh");
        Simulation a = Simulation.create(new SerialCommunicator(), params, unequal, eightBodies(), new CpuTimers());
        a.computeStep0Forces();
        assertEquals(BunchSizes.force(mb, true), a.gravity().exportBunchSize());
        Simulation b = Simulation.create(new SerialCommunicator(), params, BuildOptions.none(), eightBodies(),
                new CpuTimers());
        b.computeStep0Forces();
        assertEquals(BunchSizes.force(mb, false), b.gravity().exportBunchSize());
        assertTrue(BunchSizes.force(mb, false) > BunchSizes.force(mb, true));
    }

    /**
     * The region listener of the long-range force is connected to the log of rank 0: when a particle leaves the mesh
     * the new region is printed again, after the one of the start-up, and a run in which no particle leaves it
     * prints it once.
     */
    @Test
    void regionRetryReachesTheLog() throws Exception {
        Parameters params = pmRunParams();
        BuildOptions options = pm8();
        String marker = "Allowed region for isolated PM mesh (coarse):";
        int[] prints = new int[2];
        for (int k = 0; k < 2; k++) {
            final boolean flyOut = k == 1;
            String text = ThreadCommunicator.map(1, c -> {
                ByteArrayOutputStream bytes = new ByteArrayOutputStream();
                PrintStream log = new PrintStream(bytes, true, StandardCharsets.UTF_8);
                LoadedIcs ics = eightBodies();
                if (flyOut) {
                    ics.particles().vel()[0] = 30; // leaves the start-up mesh within the run
                }
                Simulation sim = Simulation.create(c, params, options, ics, new CpuTimers(), log);
                sim.run(SimulationListener.NONE);
                return bytes.toString(StandardCharsets.UTF_8);
            }).get(0);
            for (int at = text.indexOf(marker); at >= 0; at = text.indexOf(marker, at + 1)) {
                prints[k]++;
            }
        }
        assertEquals(1, prints[0], "no retry: only the start-up region");
        assertTrue(prints[1] >= 2, "a particle flying out must reprint the region: " + prints[1]);
    }

    /** The synchronization point and the solver share the simulation's PM steps (none without PMGRID). */
    @Test
    void syncPointSharesThePmSteps() throws Exception {
        Simulation pm = Simulation.create(orbitParams(1, 1), pm8(), eightBodies());
        assertNotNull(pm.pmSteps());
        assertSame(pm.pmSteps(), pm.syncPoint().pmSteps());
        Simulation none = Simulation.create(orbitParams(1, 1), BuildOptions.none(), binary());
        assertNull(none.syncPoint().pmSteps());
    }

    /**
     * The TreePM run is reproducible across the number of ranks: np = 1 and np = 3 end with the same positions to
     * 1e-9 relative (not bit for bit: the PM mesh sums and the tree walks depend on the decomposition).
     */
    @Test
    void pmRunIsReproducibleAcrossNp() throws Exception {
        Parameters params = pmRunParams();
        BuildOptions options = pm8();
        double[][] ref = null;
        for (int np : new int[] {1, 3}) {
            List<Particles> parts = ThreadCommunicator.map(np, c -> {
                Simulation sim = Simulation.create(c, params, options, eightBodiesRank(c.rank(), c.size()),
                        new CpuTimers(), null);
                sim.run(SimulationListener.NONE);
                assertEquals(TIMEBASE, sim.tiCurrent());
                return sim.particles();
            });
            Particles all = merge(parts);
            double[][] pos = new double[9][3];
            for (int i = 0; i < all.count(); i++) {
                for (int k = 0; k < 3; k++) {
                    pos[all.id()[i]][k] = all.pos()[3 * i + k];
                }
            }
            if (ref == null) {
                ref = pos;
                continue;
            }
            for (int id = 1; id <= 8; id++) {
                for (int k = 0; k < 3; k++) {
                    assertEquals(ref[id][k], pos[id][k], 1e-9 * 20, "id " + id + " axis " + k);
                }
            }
        }
    }

    /**
     * np = 4 with 4 particles, three of them closer than the finest cell of the Peano-Hilbert grid: the three share
     * one cell, which the decomposition cannot split, so at least one rank holds no particle during the whole TreePM
     * run (the PM mesh, the PM steps, the decompositions and the kicks must tolerate it). C's {@code MaxPart} is
     * {@code PartAllocFactor * (TotNumPart / NTask)}, so 3 particles on 4 ranks cannot even be allocated.
     */
    @Test
    void emptyRankDuringPmRun() throws Exception {
        Parameters params = pmRunParams();
        BuildOptions options = pm8();
        double[][] pos = {{1, 1, 1}, {1 + 1e-8, 1, 1}, {1, 1 + 1e-8, 1}, {-7, -5, 6}};
        List<int[]> res = ThreadCommunicator.map(4, c -> {
            // every rank reads its own body: rank r holds body r
            Particles p = Particles.allocate(5000, 0);
            p.setCounts(1, 0);
            System.arraycopy(pos[c.rank()], 0, p.pos(), 0, 3);
            p.mass()[0] = 1.0;
            p.id()[0] = c.rank() + 1;
            p.type()[0] = 1;
            GadgetHeader h = new GadgetHeader();
            h.npart[1] = 1;
            h.npartTotal[1] = 4;
            Simulation sim = Simulation.create(c, params, options, new LoadedIcs(h, p, new double[6], 4, 0),
                    new CpuTimers(), null);
            int[] emptyAtSomeStep = {sim.particles().count() == 0 ? 1 : 0};
            sim.run(new SimulationListener() {
                @Override
                public void afterForces(int step, int tiCurrent, double time) {
                    if (sim.particles().count() == 0) {
                        emptyAtSomeStep[0] = 1;
                    }
                }
            });
            assertEquals(TIMEBASE, sim.tiCurrent());
            Particles q = sim.particles();
            for (int k = 0; k < 3 * q.count(); k++) {
                assertTrue(Double.isFinite(q.pos()[k]) && Double.isFinite(q.vel()[k]), "coordinate " + k);
            }
            return new int[] {q.count(), emptyAtSomeStep[0]};
        });
        int total = 0;
        boolean someEmpty = false;
        for (int[] r : res) {
            total += r[0];
            someEmpty |= r[1] == 1;
        }
        assertEquals(4, total);
        assertTrue(someEmpty, "precondition: some rank must hold no particle");
    }

    /**
     * {@link Simulation#setMaxSteps}: the run ends after the kick of step {@code n} (steps are numbered from 0) and writes
     * no final snapshot; a limit beyond the natural end changes nothing.
     */
    @Test
    void stopAfterStepStopsAndWritesNoFinalSnapshot() throws Exception {
        Parameters params = orbitParams(2, 0.5);
        Simulation full = Simulation.create(params, BuildOptions.none(), eightBodies());
        Recorder fullRec = new Recorder(full.particles());
        full.run(fullRec);
        assertEquals(257, fullRec.steps);
        // the natural end writes the final snapshot, after the one of TimeBetSnapshot
        assertEquals(TIMEBASE, fullRec.snapshots.get(fullRec.snapshots.size() - 1)[1]);

        Simulation stopped = Simulation.create(params, BuildOptions.none(), eightBodies());
        stopped.setMaxSteps(9);
        Recorder rec = new Recorder(stopped.particles());
        stopped.run(rec);
        assertEquals(10, rec.steps, "steps 0..9");
        assertEquals(10, rec.forces);
        assertEquals(10, stopped.step());
        for (double[] snap : rec.snapshots) {
            assertTrue(snap[1] < stopped.tiCurrent(), "no snapshot at or after the stop: " + Arrays.toString(snap));
        }
        assertTrue(stopped.tiCurrent() < TIMEBASE);

        // the stop step is dumped before its kick: afterForces of step 9 is called, nothing after
        Simulation beyond = Simulation.create(params, BuildOptions.none(), eightBodies());
        beyond.setMaxSteps(100000);
        Recorder beyondRec = new Recorder(beyond.particles());
        beyond.run(beyondRec);
        assertEquals(257, beyondRec.steps);
        assertEquals(fullRec.snapshots.size(), beyondRec.snapshots.size());
        assertThrows(IllegalArgumentException.class, () -> full.setMaxSteps(-1));
    }

    /** A non-periodic TreePM run with gas is refused by {@link Simulation#run} (Main rejects it earlier). */
    @Test
    void nonPeriodicPmWithGasStillRejected(@TempDir Path dir) throws Exception {
        Parameters params = gassphereParams(dir);
        BuildOptions options = pm8();
        List<String> messages = ThreadCommunicator.map(1, c -> {
            LoadedIcs ics = IcLoader.load(c, params);
            Simulation sim = Simulation.create(c, params, options, ics, new CpuTimers(), null);
            IllegalStateException e = assertThrows(IllegalStateException.class,
                    () -> sim.run(SimulationListener.NONE));
            return e.getMessage();
        });
        assertEquals("PMGRID with gas is not supported yet", messages.get(0));
    }

    @Test
    void createRejectsPeriodicAndThePmPotential() throws Exception {
        Parameters params = orbitParams(1, 1);
        ParameterException periodic = assertThrows(ParameterException.class,
                () -> Simulation.create(params, BuildOptions.parse("PERIODIC\nPMGRID=8\n", "Config.sh"), binary()));
        assertEquals("PERIODIC is not supported yet", periodic.getMessage());
        ParameterException potential = assertThrows(ParameterException.class, () -> Simulation.create(params,
                BuildOptions.parse("PMGRID=8\nCOMPUTE_POTENTIAL_ENERGY\n", "Config.sh"), binary()));
        assertEquals("COMPUTE_POTENTIAL_ENERGY with PMGRID is not supported yet", potential.getMessage());
        Parameters box = lcdmGasParams();
        LoadedIcs ics = IcLoader.load(box);
        ParameterException periodicPotential = assertThrows(ParameterException.class,
                () -> Simulation.create(new SerialCommunicator(), box, BuildOptions.parse(
                        "PERIODIC\nPMGRID=8\nCOMPUTE_POTENTIAL_ENERGY\n", "Config.sh"), ics, new CpuTimers()));
        assertEquals("COMPUTE_POTENTIAL_ENERGY with PMGRID is not supported yet", periodicPotential.getMessage());
    }

    private static Parameters lcdmGasParams() throws Exception {
        return ParameterFile.parse(TestResources.path("params/lcdm_gas.param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/lcdm_gas_littleendian.dat").toString())
                .withOverride(Param.OutputListFilename,
                        TestResources.path("params/outputs_lcdm_gas.txt").toString());
    }

    private static BuildOptions periodicPm() throws ParameterException {
        return BuildOptions.parse("PERIODIC\nPMGRID=32\n", "Config.sh");
    }

    @Test
    void periodicWithoutPmgridRejected() throws Exception {
        Parameters params = lcdmGasParams();
        LoadedIcs ics = IcLoader.load(params);
        BuildOptions options = BuildOptions.parse("PERIODIC\n", "Config.sh");
        ParameterException e = assertThrows(ParameterException.class,
                () -> Simulation.create(new SerialCommunicator(), params, options, ics, new CpuTimers()));
        assertEquals("PERIODIC without PMGRID is not supported", e.getMessage());
    }

    /** The create without a domain decomposition never wraps the particles: no periodic run, however selected. */
    @Test
    void createWithoutDomainRejectsPeriodic() throws Exception {
        Parameters on = orbitParams(1, 1).withOverride(Param.PeriodicBoundariesOn, "1");
        Parameters off = orbitParams(1, 1);
        Parameters[] params = {on, on, off};
        BuildOptions[] options = {periodicPm(), BuildOptions.none(), periodicPm()};
        for (int k = 0; k < params.length; k++) {
            Parameters pr = params[k];
            BuildOptions o = options[k];
            ParameterException e = assertThrows(ParameterException.class, () -> Simulation.create(pr, o, binary()));
            assertEquals("PERIODIC is not supported yet", e.getMessage(), "case " + k);
        }
    }

    /** {@code Simulation.create} checks the options against the parameter file, as {@code Main}. */
    @Test
    void createRejectsInconsistentPeriodicSelection() throws Exception {
        Parameters params = lcdmGasParams();
        LoadedIcs ics = IcLoader.load(params);
        ParameterException on = assertThrows(ParameterException.class, () -> Simulation.create(
                new SerialCommunicator(), params, BuildOptions.none(), ics, new CpuTimers()));
        assertTrue(on.getMessage().contains("PeriodicBoundariesOn=0"), on.getMessage());
        Parameters open = params.withOverride(Param.PeriodicBoundariesOn, "0");
        ParameterException off = assertThrows(ParameterException.class, () -> Simulation.create(
                new SerialCommunicator(), open, periodicPm(), ics, new CpuTimers()));
        assertTrue(off.getMessage().contains("PeriodicBoundariesOn=1"), off.getMessage());
    }

    /** A periodic run without gas is refused by {@link Simulation#run}; its step-0 forces are still computed. */
    @Test
    void periodicWithoutGasRejected() throws Exception {
        Parameters params = pmRunParams().withOverride(Param.PeriodicBoundariesOn, "1")
                .withOverride(Param.BoxSize, "20");
        BuildOptions options = BuildOptions.parse("PERIODIC\nPMGRID=8\n", "Config.sh");
        List<String> messages = ThreadCommunicator.map(1, c -> {
            Simulation sim = Simulation.create(c, params, options, eightBodies(), new CpuTimers(), null);
            String message = assertThrows(IllegalStateException.class, () -> sim.run(null)).getMessage();
            sim.computeStep0Forces();
            return message;
        });
        assertEquals("PERIODIC without gas is not supported yet", messages.get(0));
    }

    /**
     * Checks a periodic comoving gas run from its hooks. At {@code stepBegin} of every step after step 0 (after the
     * drift, before the decomposition) {@code VelPred} of every gas particle, active or not, must be the velocity
     * predicted from the middle of its steps to the current time, the long-range one included:
     * {@code Vel + GravAccel * dt_grav + HydroAccel * dt_hydro + GravPM * dt_grav_pm} (timestep.c:383-401). It does not
     * hold if the drift of the gas leaves out {@code GravPM} ({@code GasDrift.enablePm}). After every decomposition
     * the positions must lie in {@code [0, BoxSize)}.
     */
    private static final class PeriodicGasChecker implements SimulationListener {
        private final Simulation sim;
        private final double box;
        int steps;
        int decompositions;
        /** Coordinates outside the box after a drift: they show that the wrapping has something to do. */
        int outside;
        int velPredChecks;
        /** Largest long-range term of the prediction, relative to the scale of the comparison. */
        double maxPmTerm;

        PeriodicGasChecker(Simulation sim, double box) {
            this.sim = sim;
            this.box = box;
        }

        @Override
        public void stepBegin(int step, double time, double timeStep) {
            assertEquals(steps, step);
            steps++;
            Particles p = sim.particles();
            for (int k = 0; k < 3 * p.count(); k++) {
                if (p.pos()[k] < 0 || p.pos()[k] >= box) {
                    outside++;
                }
            }
            if (step == 0) {
                return;
            }
            DriftKickTables t = sim.driftKickTables();
            int ti = sim.tiCurrent();
            double pmKick = sim.pmSteps().gravKickPm(ti);
            for (int i = 0; i < p.gasCount(); i++) {
                int beg = p.tiBegStep()[i];
                int mid = (beg + p.tiEndStep()[i]) / 2;
                double grav = t.gravKickFactor(beg, ti) - t.gravKickFactor(beg, mid);
                double hydro = t.hydroKickFactor(beg, ti) - t.hydroKickFactor(beg, mid);
                for (int k = 3 * i; k < 3 * i + 3; k++) {
                    double a = p.gravAccel()[k] * grav;
                    double h = p.hydroAccel()[k] * hydro;
                    double pm = p.gravPM()[k] * pmKick;
                    double scale = Math.abs(p.vel()[k]) + Math.abs(a) + Math.abs(h) + Math.abs(pm) + 1e-300;
                    assertEquals(p.vel()[k] + a + h + pm, p.velPred()[k], VEL_PRED_TOL * scale,
                            "step " + step + " id " + p.id()[i] + " velPred[" + (k - 3 * i) + "]");
                    maxPmTerm = Math.max(maxPmTerm, Math.abs(pm) / scale);
                    velPredChecks++;
                }
            }
        }

        @Override
        public void domainDecomposition(int step) {
            decompositions++;
            Particles p = sim.particles();
            for (int k = 0; k < 3 * p.count(); k++) {
                double x = p.pos()[k];
                assertTrue(x >= 0 && x < box, "step " + step + " id " + p.id()[k / 3] + " pos " + x);
            }
        }

        @Override
        public void afterForces(int step, int tiCurrent, double time) {
            assertFiniteState(sim.particles(), "step " + step);
        }
    }

    /** Relative tolerance of the prediction checked by {@link PeriodicGasChecker}: the rounding of the drift sums. */
    private static final double VEL_PRED_TOL = 1e-10;

    /** Every field of the state is finite, and the density, smoothing length, entropy and pressure are positive. */
    private static void assertFiniteState(Particles p, String what) {
        for (double[] a : new double[][] {p.pos(), p.vel(), p.gravAccel(), p.gravPM()}) {
            for (int k = 0; k < 3 * p.count(); k++) {
                assertTrue(Double.isFinite(a[k]), what + " id " + p.id()[k / 3]);
            }
        }
        for (double[] a : new double[][] {p.velPred(), p.hydroAccel()}) {
            for (int k = 0; k < 3 * p.gasCount(); k++) {
                assertTrue(Double.isFinite(a[k]), what + " gas id " + p.id()[k / 3]);
            }
        }
        for (int i = 0; i < p.gasCount(); i++) {
            assertTrue(Double.isFinite(p.dtEntropy()[i]), what + " id " + p.id()[i]);
            for (double[] a : new double[][] {p.density(), p.hsml(), p.entropy(), p.pressure()}) {
                assertTrue(Double.isFinite(a[i]) && a[i] > 0, what + " id " + p.id()[i] + ": " + a[i]);
            }
        }
    }

    /**
     * lcdm_gas with PERIODIC and PMGRID=32 runs steps 0 to 3 at np = 1 and 2: time advances, the state stays finite
     * and {@link PeriodicGasChecker} holds, with particles that really leave the box between decompositions.
     */
    @Test
    void periodicGasRunAdvancesSteps() throws Exception {
        Parameters params = lcdmGasParams();
        double box = params.getDouble(Param.BoxSize);
        for (int np = 1; np <= 2; np++) {
            List<PeriodicGasChecker> ranks = ThreadCommunicator.map(np, c -> {
                Simulation sim = Simulation.create(c, params, periodicPm(), IcLoader.load(c, params),
                        new CpuTimers());
                PeriodicGasChecker checker = new PeriodicGasChecker(sim, box);
                sim.setMaxSteps(3);
                sim.run(checker);
                assertEquals(4, sim.step(), "steps 0..3");
                assertTrue(sim.time() > params.getDouble(Param.TimeBegin), "time " + sim.time());
                assertFiniteState(sim.particles(), "end");
                return checker;
            });
            int outside = 0;
            for (PeriodicGasChecker r : ranks) {
                assertEquals(4, r.steps);
                assertTrue(r.decompositions >= 2, "np=" + np + " decompositions " + r.decompositions);
                assertTrue(r.velPredChecks > 0, "np=" + np);
                assertTrue(r.maxPmTerm > 1e4 * VEL_PRED_TOL, "np=" + np + " long-range term " + r.maxPmTerm);
                outside += r.outside;
            }
            assertTrue(outside > 0, "precondition: np=" + np + " no particle left the box");
        }
    }

    /**
     * lcdm_gas with PERIODIC and PMGRID=32: check_omega passes, step 0 ends, the particles lie in the box, every
     * force is finite and every gas particle has a positive density and smoothing length.
     */
    @Test
    void periodicStep0ForcesAreFinite() throws Exception {
        Parameters params = lcdmGasParams();
        double box = params.getDouble(Param.BoxSize);
        for (int np = 1; np <= 2; np++) {
            List<double[]> ranks = ThreadCommunicator.map(np, c -> {
                Simulation sim = Simulation.create(c, params, periodicPm(), IcLoader.load(c, params),
                        new CpuTimers());
                sim.computeStep0Forces();
                Particles p = sim.particles();
                double[] sums = new double[4]; // count, gas count, |gravPM|, |gravAccel|
                for (int i = 0; i < p.count(); i++) {
                    for (int k = 0; k < 3; k++) {
                        double x = p.pos()[3 * i + k];
                        assertTrue(x >= 0 && x <= box, "id " + p.id()[i] + " pos " + x);
                        assertTrue(Double.isFinite(p.gravAccel()[3 * i + k]), "id " + p.id()[i]);
                        assertTrue(Double.isFinite(p.gravPM()[3 * i + k]), "id " + p.id()[i]);
                        sums[2] += Math.abs(p.gravPM()[3 * i + k]);
                        sums[3] += Math.abs(p.gravAccel()[3 * i + k]);
                    }
                }
                for (int i = 0; i < p.gasCount(); i++) {
                    assertTrue(p.density()[i] > 0 && Double.isFinite(p.density()[i]), "id " + p.id()[i]);
                    assertTrue(p.hsml()[i] > 0 && Double.isFinite(p.hsml()[i]), "id " + p.id()[i]);
                    for (int k = 0; k < 3; k++) {
                        assertTrue(Double.isFinite(p.hydroAccel()[3 * i + k]), "id " + p.id()[i]);
                    }
                }
                sums[0] = p.count();
                sums[1] = p.gasCount();
                return sums;
            });
            double[] total = new double[4];
            for (double[] r : ranks) {
                for (int k = 0; k < total.length; k++) {
                    total[k] += r[k];
                }
            }
            assertTrue(total[0] > total[1] && total[1] > 0, "np=" + np + " " + Arrays.toString(total));
            assertTrue(total[2] > 0 && total[3] > 0, "np=" + np + " " + Arrays.toString(total));
        }
    }

    // ------------------------------------------------------------------ start from a snapshot (RestartFlag 2)

    /** Header times of the reference gassphere snapshots 005 and 010 (TimeMax 3, TimeBetSnapshot 0.2). */
    private static final double TIME_005 = 0.9999999962747097;
    private static final double TIME_010 = 1.9999999925494194;

    /** {@code ics} as if read from a snapshot (or from initial conditions), with the given header time. */
    private static LoadedIcs withStart(LoadedIcs ics, double time, boolean fromSnapshot) {
        ics.header().time = time;
        return new LoadedIcs(ics.header(), ics.particles(), ics.massTable(), ics.totNumPart(), ics.totNumGas(),
                fromSnapshot);
    }

    /** C: {@code atoi(InitCondFile + strlen(InitCondFile) - 3) + 1}. */
    @Test
    void firstSnapshotNumber() {
        assertEquals(6, Simulation.firstSnapshotNumber("snapshot_005"));
        assertEquals(1, Simulation.firstSnapshotNumber("snapshot_1000"));
        assertEquals(1, Simulation.firstSnapshotNumber("ic.dat"));
        assertEquals(-4, Simulation.firstSnapshotNumber("run-05"));
        assertEquals(8, Simulation.firstSnapshotNumber("7"));
        assertEquals(1, Simulation.firstSnapshotNumber(""));
        assertEquals(6, Simulation.firstSnapshotNumber("x 05"));
        assertEquals(6, Simulation.firstSnapshotNumber("x+05"));
        assertEquals(1, Simulation.firstSnapshotNumber("x- 5"));
        assertEquals(13, Simulation.firstSnapshotNumber("x12a"));
    }

    @Test
    void startingAtHeaderTime() throws Exception {
        Parameters params = orbitParams(3, 1);
        double time = 0.4999999925494194;
        Parameters started = Simulation.startingAt(params, withStart(binary(), time, true));
        assertEquals(Double.doubleToLongBits(time), Double.doubleToLongBits(started.getDouble(Param.TimeBegin)));
        // nothing else changes
        assertEquals(params.withOverride(Param.TimeBegin, Double.toString(time)), started);
        // initial conditions: the header time is not used, whatever it is
        for (double t : new double[] {time, 5, Double.NaN}) {
            assertSame(params, Simulation.startingAt(params, withStart(binary(), t, false)));
        }
    }

    @Test
    void startingAtRejectsTimesWithoutATimeline() throws Exception {
        Parameters newtonian = orbitParams(3, 1);
        Parameters comoving = newtonian.withOverride(Param.ComovingIntegrationOn, "1");
        for (double t : new double[] {Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, 3, 3.5}) {
            for (Parameters params : List.of(newtonian, comoving)) {
                assertStartRejected(params, t);
            }
        }
        assertStartRejected(comoving, 0);
        assertStartRejected(comoving, -0.5);
        // without a scale factor these are times like any other
        for (double t : new double[] {0, -0.5}) {
            assertEquals(t, Simulation.startingAt(newtonian, withStart(binary(), t, true)).getDouble(Param.TimeBegin));
        }
    }

    /** A caller that forgets {@code startingAt} would silently run from the TimeBegin of the parameter file. */
    @Test
    void createRefusesASnapshotOfAnotherTime() throws Exception {
        Parameters params = orbitParams(3, 1);
        for (double time : new double[] {TIME_005, Double.NaN}) {
            LoadedIcs ics = withStart(binary(), time, true);
            for (ThrowingSupplier<Simulation> create : List.<ThrowingSupplier<Simulation>>of(
                    () -> Simulation.create(params, BuildOptions.none(), ics),
                    () -> Simulation.create(new SerialCommunicator(), params, BuildOptions.none(), ics,
                            new CpuTimers()))) {
                IllegalArgumentException e = assertThrows(IllegalArgumentException.class, create::get);
                assertTrue(e.getMessage().contains("startingAt"), e.getMessage());
                assertTrue(e.getMessage().contains(Double.toString(time)), e.getMessage());
            }
        }
        // the header time of initial conditions is not looked at
        Simulation.create(params, BuildOptions.none(), withStart(binary(), TIME_005, false));
    }

    private static void assertStartRejected(Parameters params, double time) {
        ParameterException e = assertThrows(ParameterException.class,
                () -> Simulation.startingAt(params, withStart(binary(), time, true)), "time " + time);
        assertTrue(e.getMessage().contains(Double.toString(time)), e.getMessage());
        assertTrue(e.getMessage().contains("TimeMax = 3.0"), e.getMessage());
    }

    /**
     * The two-body orbit with the output times of gassphere (TimeMax 3, every 0.2 from 0), started at {@code time} as
     * from the snapshot {@code name}.
     */
    private static Simulation startedAt(String name, double time, boolean fromSnapshot) throws Exception {
        Parameters params = orbitParams(3, 1).withOverride(Param.TimeOfFirstSnapshot, "0")
                .withOverride(Param.TimeBetSnapshot, "0.2").withOverride(Param.InitCondFile, name);
        LoadedIcs ics = withStart(binary(), time, true);
        Parameters started = Simulation.startingAt(params, ics);
        return Simulation.create(started, BuildOptions.none(), withStart(ics, time, fromSnapshot));
    }

    /** From snapshot 005 the output at t = 1 falls on tick 0 and is skipped: the first one is 006, at t = 1.2. */
    @Test
    void snapshotStartSkipsTheOutputAtTickZero() throws Exception {
        assertEquals(0, startedAt("run/snapshot_005", TIME_005, false).syncPoint().tiNextOutput());

        Simulation sim = startedAt("run/snapshot_005", TIME_005, true);
        assertEquals(0, sim.tiCurrent());
        assertEquals(TIME_005, sim.time());
        Recorder rec = new Recorder(sim.particles());
        sim.run(rec);
        assertEquals(6, (int) rec.snapshots.get(0)[0]);
        assertEquals(1.2, rec.snapshots.get(0)[2], 1e-7);
        assertEquals(7, (int) rec.snapshots.get(1)[0]);
        assertEquals(1.4, rec.snapshots.get(1)[2], 1e-7);
        // the statistics start at the new TimeBegin
        assertEquals(TIME_005, rec.statTimes.get(0));
    }

    /** From snapshot 010 the output at t = 2 falls on tick 1, so it is written again at once, as 011, like C. */
    @Test
    void snapshotStartKeepsTheOutputAtTickOne() throws Exception {
        Simulation sim = startedAt("run/snapshot_010", TIME_010, true);
        assertEquals(1, sim.syncPoint().tiNextOutput());
        Recorder rec = new Recorder(sim.particles());
        sim.run(rec);
        assertEquals(11, (int) rec.snapshots.get(0)[0]);
        assertEquals(1, (int) rec.snapshots.get(0)[1]);
        assertEquals(12, (int) rec.snapshots.get(1)[0]);
        assertEquals(2.2, rec.snapshots.get(1)[2], 1e-7);
    }

    /** init.c:122: only RestartFlag 0 resets the smoothing length and the density; the rest is the same. */
    @Test
    void initParticlesKeepsTheHsmlAndDensityOfASnapshot(@TempDir Path dir) throws Exception {
        Parameters params = gassphereParams(dir);
        for (boolean fromSnapshot : new boolean[] {true, false}) {
            LoadedIcs ics = withStart(IcLoader.load(params), 0, fromSnapshot);
            Particles p = ics.particles();
            Arrays.fill(p.hsml(), 0.25);
            Arrays.fill(p.density(), 7);
            Arrays.fill(p.dtEntropy(), 3);
            Simulation.initParticles(ics, params);
            for (int i = 0; i < p.gasCount(); i++) {
                assertEquals(fromSnapshot ? 0.25 : 0, p.hsml()[i]);
                assertEquals(fromSnapshot ? 7 : -1, p.density()[i]);
                assertEquals(0, p.dtEntropy()[i]);
            }
        }
    }

    /** What {@link #gassphereStart} gives, by ID. */
    private record GasStart(Map<Integer, Double> readHsml, Map<Integer, Double> u, Particles after) {
    }

    /**
     * {@code Simulation.create} of gassphere with smoothing lengths that satisfy {@code DesNumNgb} without being those
     * that the first guess leads to, and a wrong density.
     */
    private static GasStart gassphereStart(Path dir, boolean fromSnapshot) throws Exception {
        Parameters params = gassphereParams(dir);
        Particles tight = Simulation.create(new SerialCommunicator(),
                params.withOverride(Param.MaxNumNgbDeviation, "0.5"), BuildOptions.none(), IcLoader.load(params),
                new CpuTimers()).particles();
        Map<Integer, Double> hsml = new HashMap<>();
        for (int i = 0; i < tight.gasCount(); i++) {
            hsml.put(tight.id()[i], 1.001 * tight.hsml()[i]);
        }
        LoadedIcs ics = withStart(IcLoader.load(params), 0, fromSnapshot);
        Particles p = ics.particles();
        Map<Integer, Double> u = new HashMap<>();
        for (int i = 0; i < p.gasCount(); i++) {
            p.hsml()[i] = hsml.get(p.id()[i]);
            p.density()[i] = 1e3;
            u.put(p.id()[i], p.entropy()[i]);
        }
        Simulation sim = Simulation.create(new SerialCommunicator(), params, BuildOptions.none(), ics,
                new CpuTimers());
        assertEquals(hsml.size(), sim.particles().gasCount());
        return new GasStart(hsml, u, sim.particles());
    }

    @Test
    void snapshotStartKeepsHsmlAsFirstGuess(@TempDir Path dir) throws Exception {
        for (boolean fromSnapshot : new boolean[] {true, false}) {
            GasStart s = gassphereStart(dir, fromSnapshot);
            int same = 0;
            for (int i = 0; i < s.after().gasCount(); i++) {
                same += s.after().hsml()[i] == s.readHsml().get(s.after().id()[i]) ? 1 : 0;
            }
            assertEquals(fromSnapshot ? s.after().gasCount() : 0, same, "unchanged hsml, " + fromSnapshot);
        }
    }

    /** With the density computed at the start, not the one read. The comoving case is in GasInitializerTest. */
    @Test
    void snapshotStartConvertsUToEntropy(@TempDir Path dir) throws Exception {
        GasStart s = gassphereStart(dir, true);
        Particles p = s.after();
        for (int i = 0; i < p.gasCount(); i++) {
            assertTrue(p.density()[i] > 0 && p.density()[i] != 1e3, "density " + p.density()[i]);
            double want = PhysicalConstants.GAMMA_MINUS1 * s.u().get(p.id()[i])
                    / Math.pow(p.density()[i], PhysicalConstants.GAMMA_MINUS1);
            assertEquals(want, p.entropy()[i], "ID " + p.id()[i]);
        }
    }
}
