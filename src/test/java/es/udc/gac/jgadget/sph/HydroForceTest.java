// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (hydra.c: hydro_force), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.sph;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.timing.CpuTimers;
import es.udc.gac.jgadget.units.PhysicalConstants;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Tests of {@link HydroForce}. Every run prepares the gas as {@code compute_accelerations} does before
 * {@code hydro_force}: a converging, rotating velocity field ({@link #prepare}) and steps of 2, 4 or 8 ending at
 * {@link #TI_CURRENT}, so that most pairs approach, the viscosity and its limiter act and {@code dtEntropy} is not
 * zero; then {@code density()} and {@code force_update_hmax} ({@link TreeSync#updateHmax}), as
 * {@code Simulation.driftAndComputeForces} does, and only then the hydro force.
 */
class HydroForceTest {

    private static final int TI_CURRENT = 16;
    private static final double TIMEBASE_INTERVAL = 1.0e-3;
    private static final double VISC = 0.8;
    private static final HydroFactors PLAIN = HydroFactors.at(0, false, null);
    /** Synthetic comoving factors (hubble_a2, fac_mu, fac_vsic_fix): fac_mu != 1 makes the f1 order observable. */
    private static final HydroFactors SYNTH = new HydroFactors(0.07, 0.8, 0.03, true);
    private static final String[] FIELDS = {"acc0", "acc1", "acc2", "dtEntropy", "maxSignalVel"};

    @TempDir
    static Path tmp;

    private static Particles gasIcs;
    private static Particles sphere;

    @BeforeAll
    static void load() throws Exception {
        gasIcs = GasSet.gasTestIcs(tmp);
        sphere = GasSet.gassphere();
    }

    /** One rank's outcome. */
    private record Out(Map<Integer, double[]> fields, int nGas, CpuTimers timers, long rounds, long exports,
            int positiveDtEntropy) {}

    /** What to do on a rank between {@code force_update_hmax} and the hydro force. */
    @FunctionalInterface
    private interface Hook {
        void apply(GasSet s);
    }

    private static final Hook NOTHING = s -> {};

    /** Step length 2, 4 or 8, by ID. */
    private static int stepOf(int id) {
        return 2 << (id % 3);
    }

    /**
     * A converging and rotating {@code velPred} {@code (-0.5x - y, x - 0.5y, -0.5z)} plus a perturbation fixed by the
     * ID (the same at every np), so that a few pairs recede; {@code tiEndStep = TI_CURRENT} and
     * {@code tiBegStep = TI_CURRENT - stepOf(ID)}.
     */
    private static void prepare(Particles p) {
        for (int i = 0; i < p.gasCount(); i++) {
            int id = p.id()[i];
            double x = p.pos()[3 * i];
            double y = p.pos()[3 * i + 1];
            double z = p.pos()[3 * i + 2];
            p.velPred()[3 * i] = -0.5 * x - y + 0.3 * Math.sin(1.7 * id);
            p.velPred()[3 * i + 1] = x - 0.5 * y + 0.3 * Math.sin(2.3 * id);
            p.velPred()[3 * i + 2] = -0.5 * z + 0.3 * Math.sin(3.1 * id);
            p.tiEndStep()[i] = TI_CURRENT;
            p.tiBegStep()[i] = TI_CURRENT - stepOf(id);
        }
    }

    /**
     * Builds the set on {@code np} thread ranks, prepares it, runs the density and {@code updateHmax}, then
     * {@code hook}, then one hydro force.
     *
     * @param bunchSize the export buffer in records, or 0 for {@code BufferSize}
     */
    private static List<Out> run(int np, Parameters params, Particles all, double h0, int bunchSize,
            HydroFactors factors, Hook hook) {
        return ThreadCommunicator.map(np, c -> {
            GasSet s = GasSet.build(c, params, all, h0);
            Particles p = s.p();
            prepare(p);
            new Density(c, params, p, () -> 0.0, null, null).compute(s.tree(), TI_CURRENT, TIMEBASE_INTERVAL);
            s.sync().updateHmax(p);
            for (int i = 0; i < p.gasCount(); i++) {
                assertTrue(p.pressure()[i] > 0, "pressure of ID " + p.id()[i]);
            }
            hook.apply(s);
            CpuTimers timers = new CpuTimers();
            HydroForce h = bunchSize == 0 ? new HydroForce(c, params, p, timers)
                    : HydroForce.withBunchSize(c, params, p, timers, bunchSize);
            h.compute(s.tree(), TI_CURRENT, TIMEBASE_INTERVAL, factors);
            int positive = 0;
            for (int i = 0; i < p.gasCount(); i++) {
                if (p.dtEntropy()[i] > 0) {
                    positive++;
                }
            }
            return new Out(fields(p), p.gasCount(), timers, h.lastExportRounds(), h.lastExports(), positive);
        });
    }

    private static Map<Integer, double[]> fields(Particles p) {
        Map<Integer, double[]> out = new HashMap<>();
        for (int i = 0; i < p.gasCount(); i++) {
            double[] a = p.hydroAccel();
            out.put(p.id()[i], new double[] {a[3 * i], a[3 * i + 1], a[3 * i + 2], p.dtEntropy()[i],
                p.maxSignalVel()[i]});
        }
        return out;
    }

    private static Map<Integer, double[]> merge(List<Out> outs) {
        Map<Integer, double[]> m = new HashMap<>();
        for (Out o : outs) {
            m.putAll(o.fields);
        }
        return m;
    }

    private static long exports(List<Out> outs) {
        long n = 0;
        for (Out o : outs) {
            n += o.exports;
        }
        return n;
    }

    /**
     * Relative closeness: the acceleration components against the larger norm of the two vectors (a component can
     * cancel to near zero), {@code dtEntropy} and {@code maxSignalVel} against their own magnitude.
     */
    private static void assertClose(Map<Integer, double[]> ref, Map<Integer, double[]> got, double rel) {
        assertEquals(ref.keySet(), got.keySet());
        for (Map.Entry<Integer, double[]> e : ref.entrySet()) {
            double[] a = e.getValue();
            double[] b = got.get(e.getKey());
            double accScale = Math.max(Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]),
                    Math.sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]));
            for (int k = 0; k < a.length; k++) {
                double scale = k < 3 ? accScale : Math.max(Math.abs(a[k]), Math.abs(b[k]));
                assertEquals(a[k], b[k], rel * scale, "ID " + e.getKey() + " " + FIELDS[k]);
            }
        }
    }

    private static void assertSame(Map<Integer, double[]> ref, Map<Integer, double[]> got) {
        assertEquals(ref.keySet(), got.keySet());
        for (Map.Entry<Integer, double[]> e : ref.entrySet()) {
            double[] a = e.getValue();
            double[] b = got.get(e.getKey());
            for (int k = 0; k < a.length; k++) {
                assertEquals(a[k], b[k], "ID " + e.getKey() + " " + FIELDS[k]);
            }
        }
    }

    /** The preconditions that make the comparisons meaningful: viscosity acts on most of the gas. */
    private static void assertViscous(List<Out> outs) {
        int n = 0;
        int positive = 0;
        for (Out o : outs) {
            n += o.nGas;
            positive += o.positiveDtEntropy;
        }
        assertTrue(positive > n / 2, "dtEntropy > 0 for only " + positive + " of " + n);
    }

    @Test
    void periodicBoxComesFromTheParameters() throws Exception {
        Parameters open = GasSet.params(50, 1);
        Parameters periodic = open.withOverride(Param.PeriodicBoundariesOn, "1").withOverride(Param.BoxSize, "100");
        // velocities by ID only, so that both sets move alike; set before the density
        List<Out> across = cubeRun(periodic, 0);
        List<Out> middle = cubeRun(open, 50);
        assertViscous(middle);
        assertClose(merge(middle), merge(across), 1e-11);
    }

    /** As {@link #run} at np 1 on {@link GasSet#cube}, with velocities that do not depend on the position. */
    private static List<Out> cubeRun(Parameters params, double centre) {
        Particles all = GasSet.cube(400, centre, 9);
        return ThreadCommunicator.map(1, c -> {
            GasSet s = GasSet.build(c, params, all, 0.6);
            Particles p = s.p();
            prepare(p);
            for (int i = 0; i < p.gasCount(); i++) {
                for (int k = 0; k < 3; k++) {
                    p.velPred()[3 * i + k] = Math.sin((1.7 + 0.6 * k) * p.id()[i]);
                }
            }
            new Density(c, params, p, () -> 0.0, null, null).compute(s.tree(), TI_CURRENT, TIMEBASE_INTERVAL);
            s.sync().updateHmax(p);
            HydroForce h = new HydroForce(c, params, p, null);
            h.compute(s.tree(), TI_CURRENT, TIMEBASE_INTERVAL, PLAIN);
            int positive = 0;
            for (int i = 0; i < p.gasCount(); i++) {
                if (p.dtEntropy()[i] > 0) {
                    positive++;
                }
            }
            return new Out(fields(p), p.gasCount(), null, h.lastExportRounds(), h.lastExports(), positive);
        });
    }

    @Test
    void matchesNp1AtNp2And3ByID() throws Exception {
        Parameters params = GasSet.params(50, 1);
        for (HydroFactors f : new HydroFactors[] {PLAIN, SYNTH}) {
            for (Particles all : new Particles[] {sphere, gasIcs}) {
                double h0 = all == sphere ? 0.2 : 0.3;
                List<Out> one = run(1, params, all, h0, 0, f, NOTHING);
                assertViscous(one);
                Map<Integer, double[]> ref = merge(one);
                assertEquals(all.gasCount(), ref.size());
                for (int np = 2; np <= 3; np++) {
                    List<Out> many = run(np, params, all, h0, 0, f, NOTHING);
                    assertTrue(exports(many) > 0, "np " + np + " must export");
                    assertClose(ref, merge(many), 1e-12);
                }
            }
        }
    }

    @Test
    void tinyBufferNeedsSeveralRoundsAndGivesTheSameResult() throws Exception {
        Parameters params = GasSet.params(50, 1);
        List<Out> big = run(3, params, sphere, 0.2, 0, SYNTH, NOTHING);
        List<Out> tiny = run(3, params, sphere, 0.2, 8, SYNTH, NOTHING);
        assertEquals(1, big.get(0).rounds);
        for (Out o : tiny) {
            assertTrue(o.rounds > 1, "rounds " + o.rounds);
        }
        assertSame(merge(big), merge(tiny));
    }

    @Test
    void rankWithoutGasStillParticipates() throws Exception {
        Parameters params = GasSet.params(50, 2);
        // after the decomposition at np 4: 183, 156, 61 and 0 gas particles
        Particles all = GasSet.clumpAndHalo(400, new double[] {0.5, 0.25, 0.25}, 0.1, 3000, 77);
        List<Out> one = run(1, params, all, 0.05, 0, SYNTH, NOTHING);
        List<Out> four = run(4, params, all, 0.05, 0, SYNTH, NOTHING);
        assertViscous(one);
        assertEquals(0, four.get(3).nGas, "gas on rank 3");
        int withGas = 0;
        for (int r = 0; r < 3; r++) {
            if (four.get(r).nGas > 0) {
                withGas++;
            }
        }
        assertEquals(3, withGas, "gas on ranks 0-2");
        assertTrue(exports(four) > 0);
        assertClose(merge(one), merge(four), 1e-12);
    }

    @Test
    void enlargedHmaxGivesBitIdenticalResults() throws Exception {
        Parameters params = GasSet.params(50, 1);
        List<Out> exact = run(3, params, sphere, 0.2, 0, SYNTH, NOTHING);
        List<Out> enlarged = run(3, params, sphere, 0.2, 0, SYNTH, s -> {
            double[] hmax = s.tree().hmax();
            for (int k = 0; k < hmax.length; k++) {
                hmax[k] *= 3;
            }
        });
        assertTrue(exports(enlarged) > exports(exact),
                "the enlarged hmax must reach more ranks: " + exports(enlarged) + " vs " + exports(exact));
        assertSame(merge(exact), merge(enlarged));
    }

    @Test
    void onlyActiveParticlesAreUpdated() throws Exception {
        Parameters params = GasSet.params(50, 1);
        // After the density (all active), every even ID gets a window of the same length that does not end now:
        // the limiter's imax(timestep_i, timestep_j) is unchanged, so the odd IDs must match the all-active run.
        Hook halfInactive = s -> {
            Particles p = s.p();
            for (int i = 0; i < p.gasCount(); i++) {
                int id = p.id()[i];
                if (id % 2 == 0) {
                    p.tiBegStep()[i] = TI_CURRENT - stepOf(id) + 1;
                    p.tiEndStep()[i] = TI_CURRENT + 1;
                    for (int k = 0; k < 3; k++) {
                        p.hydroAccel()[3 * i + k] = 1000 * (k + 1) + id;
                    }
                    p.dtEntropy()[i] = 4000 + id;
                    p.maxSignalVel()[i] = 5000 + id;
                }
            }
        };
        Map<Integer, double[]> all = merge(run(2, params, sphere, 0.2, 0, SYNTH, NOTHING));
        List<Out> half = run(2, params, sphere, 0.2, 0, SYNTH, halfInactive);
        assertTrue(exports(half) > 0);
        int odd = 0;
        for (Map.Entry<Integer, double[]> e : merge(half).entrySet()) {
            int id = e.getKey();
            double[] v = e.getValue();
            if (id % 2 == 0) {
                for (int k = 0; k < v.length; k++) {
                    assertEquals(1000 * (k + 1) + id, v[k], "inactive ID " + id + " " + FIELDS[k]);
                }
            } else {
                odd++;
                double[] a = all.get(id);
                for (int k = 0; k < v.length; k++) {
                    assertEquals(a[k], v[k], "active ID " + id + " " + FIELDS[k]);
                }
            }
        }
        assertTrue(odd > 0);
    }

    @Test
    void remoteMaxSignalVelIsMaxedNotSummed() throws Exception {
        // With bit-identical inputs at every np (the np 1 density fields copied by ID), the maximum is independent of
        // how the pairs are split between ranks: np 3 must give exactly the np 1 maxSignalVel.
        Parameters params = GasSet.params(50, 1);
        Map<Integer, double[]> dens = ThreadCommunicator.map(1, c -> {
            GasSet s = GasSet.build(c, params, sphere, 0.2);
            prepare(s.p());
            new Density(c, params, s.p(), () -> 0.0, null, null).compute(s.tree(), TI_CURRENT, TIMEBASE_INTERVAL);
            return GasSet.fields(s.p());
        }).get(0);
        Hook inject = s -> {
            Particles p = s.p();
            for (int i = 0; i < p.gasCount(); i++) {
                double[] v = dens.get(p.id()[i]);
                p.density()[i] = v[0];
                p.hsml()[i] = v[1];
                p.divVel()[i] = v[3];
                p.curlVel()[i] = v[4];
                p.dhsmlDensityFactor()[i] = v[5];
                p.pressure()[i] = v[6];
            }
            s.sync().updateHmax(p);
        };
        Map<Integer, double[]> one = merge(run(1, params, sphere, 0.2, 0, SYNTH, inject));
        List<Out> three = run(3, params, sphere, 0.2, 0, SYNTH, inject);
        assertTrue(exports(three) > 0);
        Map<Integer, double[]> m = merge(three);
        assertEquals(one.keySet(), m.keySet());
        for (Map.Entry<Integer, double[]> e : one.entrySet()) {
            assertEquals(e.getValue()[4], m.get(e.getKey())[4], "maxSignalVel of ID " + e.getKey());
        }
        assertClose(one, m, 1e-12);
    }

    @Test
    void timersChargedToHydroColumns() throws Exception {
        Parameters params = GasSet.params(50, 1);
        for (Out o : run(2, params, sphere, 0.2, 0, PLAIN, NOTHING)) {
            assertTrue(o.timers.get(CpuTimers.Category.HYDRO) > 0);
            assertTrue(o.timers.get(CpuTimers.Category.HYD_COMP_WALK) > 0);
            assertTrue(o.timers.get(CpuTimers.Category.HYDRO) >= o.timers.get(CpuTimers.Category.HYD_COMP_WALK));
            // hydro_force does not feed CPU_EnsureNgb
            assertEquals(0.0, o.timers.get(CpuTimers.Category.ENSURE_NGB));
        }
    }

    /** hydra.c:158-161 / 379-382: {@code /Hsml/fac_mu}, in this order. */
    private static double f1(Particles p, int i, double facMu) {
        double soundspeed = Math.sqrt(PhysicalConstants.GAMMA * p.pressure()[i] / p.density()[i]);
        return Math.abs(p.divVel()[i])
                / (Math.abs(p.divVel()[i]) + p.curlVel()[i] + 0.0001 * soundspeed / p.hsml()[i] / facMu);
    }

    /** The order of C's f2 applied to f1 (a mutation that must be detectable on this data). */
    private static double f1Swapped(Particles p, int i, double facMu) {
        double soundspeed = Math.sqrt(PhysicalConstants.GAMMA * p.pressure()[i] / p.density()[i]);
        return Math.abs(p.divVel()[i])
                / (Math.abs(p.divVel()[i]) + p.curlVel()[i] + 0.0001 * soundspeed / facMu / p.hsml()[i]);
    }

    /**
     * Replaces {@code DivVel} and {@code CurlVel} by values of the order of the {@code 0.0001 * soundspeed / hsml}
     * term, fixed by the ID, so that the rounding of that term reaches {@code F1} (with the density's values it is
     * lost in {@code |div| + curl}).
     */
    private static void smallDivergence(Particles p) {
        for (int i = 0; i < p.gasCount(); i++) {
            int id = p.id()[i];
            double term = 0.0001 * Math.sqrt(PhysicalConstants.GAMMA * p.pressure()[i] / p.density()[i])
                    / p.hsml()[i];
            double u = 0.618 * id - Math.floor(0.618 * id);
            double w = 0.37 * id - Math.floor(0.37 * id);
            p.divVel()[i] = (id % 2 == 0 ? 1 : -1) * term * (0.1 + u);
            p.curlVel()[i] = term * w;
        }
    }

    @Test
    void localResultsMatchTheEvaluatorWithClosedFormF1AndOneFinalFactor() throws Exception {
        Parameters params = GasSet.params(50, 1);
        ThreadCommunicator.run(1, c -> {
            GasSet s = GasSet.build(c, params, sphere, 0.2);
            Particles p = s.p();
            prepare(p);
            new Density(c, params, p, () -> 0.0, null, null).compute(s.tree(), TI_CURRENT, TIMEBASE_INTERVAL);
            s.sync().updateHmax(p);
            smallDivergence(p);
            new HydroForce(c, params, p, null).compute(s.tree(), TI_CURRENT, TIMEBASE_INTERVAL, SYNTH);

            HydroEvaluator ev = new HydroEvaluator(s.tree(), p, new NeighbourSearch(s.tree(), p), VISC,
                    TIMEBASE_INTERVAL);
            ev.setFactors(SYNTH);
            HydroEvaluator.Sums sums = new HydroEvaluator.Sums();
            HydroEvaluator.Sums swapped = new HydroEvaluator.Sums();
            boolean[] flags = new boolean[1];
            double[] pos = p.pos();
            double[] vp = p.velPred();
            int observable = 0;
            for (int i = 0; i < p.gasCount(); i++) {
                int ts = p.tiEndStep()[i] - p.tiBegStep()[i];
                ev.evaluate(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2], vp[3 * i], vp[3 * i + 1], vp[3 * i + 2],
                        p.hsml()[i], p.mass()[i], p.density()[i], p.pressure()[i], f1(p, i, SYNTH.facMu()),
                        p.dhsmlDensityFactor()[i], ts, flags, sums);
                double factor = PhysicalConstants.GAMMA_MINUS1
                        / (SYNTH.hubbleA2() * Math.pow(p.density()[i], PhysicalConstants.GAMMA_MINUS1));
                String id = "ID " + p.id()[i];
                assertEquals(sums.acc0, p.hydroAccel()[3 * i], id);
                assertEquals(sums.acc1, p.hydroAccel()[3 * i + 1], id);
                assertEquals(sums.acc2, p.hydroAccel()[3 * i + 2], id);
                assertEquals(sums.dtEntropy * factor, p.dtEntropy()[i], id);
                assertEquals(sums.maxSignalVel, p.maxSignalVel()[i], id);
                assertNotEquals(1.0, factor);

                ev.evaluate(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2], vp[3 * i], vp[3 * i + 1], vp[3 * i + 2],
                        p.hsml()[i], p.mass()[i], p.density()[i], p.pressure()[i], f1Swapped(p, i, SYNTH.facMu()),
                        p.dhsmlDensityFactor()[i], ts, flags, swapped);
                if (swapped.dtEntropy != sums.dtEntropy || swapped.acc0 != sums.acc0) {
                    observable++;
                }
            }
            assertTrue(observable > 0, "the f1 division order must change some result on this data");
        });
    }

    @Test
    void exportRecordCarriesTheSenderData() throws Exception {
        Parameters params = GasSet.params(50, 1);
        ThreadCommunicator.run(1, c -> {
            GasSet s = GasSet.build(c, params, sphere, 0.2);
            Particles p = s.p();
            prepare(p);
            new Density(c, params, p, () -> 0.0, null, null).compute(s.tree(), TI_CURRENT, TIMEBASE_INTERVAL);
            s.sync().updateHmax(p);
            smallDivergence(p);
            HydroForce h = new HydroForce(c, params, p, null);
            h.compute(s.tree(), TI_CURRENT, TIMEBASE_INTERVAL, SYNTH);
            byte[] b = new byte[HydroCodec.REQUEST_BYTES];
            HydroCodec.Request r = new HydroCodec.Request();
            int observable = 0;
            for (int i = 0; i < p.gasCount(); i++) {
                h.packRequest(i, b, 0);
                HydroCodec.unpackRequest(b, 0, r);
                String id = "ID " + p.id()[i];
                for (int k = 0; k < 3; k++) {
                    assertEquals(p.pos()[3 * i + k], r.pos[k], id);
                    assertEquals(p.velPred()[3 * i + k], r.vel[k], id + " VelPred");
                }
                assertEquals(p.hsml()[i], r.hsml, id);
                assertEquals(p.mass()[i], r.mass, id);
                assertEquals(p.density()[i], r.density, id);
                assertEquals(p.pressure()[i], r.pressure, id);
                assertEquals(f1(p, i, SYNTH.facMu()), r.f1, id + " F1");
                assertEquals(p.dhsmlDensityFactor()[i], r.dhsmlDensityFactor, id);
                assertEquals(stepOf(p.id()[i]), r.timestep, id + " Timestep");
                assertEquals(i, r.index, id);
                if (f1(p, i, SYNTH.facMu()) != f1Swapped(p, i, SYNTH.facMu())) {
                    observable++;
                }
            }
            assertTrue(observable > 0, "the f1 division order must be observable on this data");
            assertNotEquals(p.vel()[0], p.velPred()[0]);
        });
    }
}
