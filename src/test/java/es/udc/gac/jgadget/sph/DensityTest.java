// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (density.c: density), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.sph;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.comm.SerialCommunicator;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.timing.CpuTimers;
import es.udc.gac.jgadget.units.PhysicalConstants;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class DensityTest {

    private static final double TIMEBASE_INTERVAL = 1.0e-3;
    private static final Pattern LOG_LINE =
            Pattern.compile("ngb iteration (\\d+): need to repeat for (\\d{10}) particles\\.");
    private static final String FAIL_MSG = "failed to converge in neighbour iteration in density()";
    private static final String BRACKET_MSG = "neighbour iteration: no bracket (endrun 8188)";

    @TempDir
    static Path tmp;

    private static Particles gasIcs;
    private static Particles sphere;

    @BeforeAll
    static void load() throws Exception {
        gasIcs = GasSet.gasTestIcs(tmp);
        sphere = GasSet.gassphere();
    }

    /** One rank's outcome of a density run. */
    private record Out(Map<Integer, double[]> fields, long iterations, String log, String error, int nGas,
            CpuTimers timers, long rounds) {}

    /** What to change on the local particles between the build and {@code compute}. */
    @FunctionalInterface
    private interface Prepare {
        void apply(Particles p);
    }

    private static final Prepare NOTHING = p -> {};

    /**
     * Runs one {@code compute} on {@code np} thread ranks; a thrown {@code IllegalStateException} is recorded per
     * rank.
     *
     * @param bunchSize the export buffer in records, or 0 for {@code BufferSize}
     */
    private static List<Out> run(int np, Parameters params, Particles all, double h0, double minGasHsml,
            int bunchSize, Prepare prepare) {
        return ThreadCommunicator.map(np, c -> {
            GasSet s = GasSet.build(c, params, all, h0);
            prepare.apply(s.p());
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            PrintStream log = new PrintStream(bytes, true, StandardCharsets.UTF_8);
            CpuTimers timers = new CpuTimers();
            Density d = bunchSize == 0
                    ? new Density(c, params, s.p(), () -> minGasHsml, timers, log)
                    : Density.withBunchSize(c, params, s.p(), () -> minGasHsml, timers, log, bunchSize);
            String error = null;
            try {
                d.compute(s.tree(), 0, TIMEBASE_INTERVAL);
            } catch (IllegalStateException e) {
                error = e.getMessage();
            }
            log.flush();
            return new Out(GasSet.fields(s.p()), d.lastIterations(), bytes.toString(StandardCharsets.UTF_8), error,
                    s.p().gasCount(), timers, d.lastExportRounds());
        });
    }

    private static Map<Integer, double[]> merge(List<Out> outs) {
        Map<Integer, double[]> m = new HashMap<>();
        for (Out o : outs) {
            assertEquals(null, o.error, "unexpected failure");
            m.putAll(o.fields);
        }
        return m;
    }

    private static void assertClose(Map<Integer, double[]> ref, Map<Integer, double[]> got, double rel) {
        assertEquals(ref.keySet(), got.keySet());
        for (Map.Entry<Integer, double[]> e : ref.entrySet()) {
            double[] a = e.getValue();
            double[] b = got.get(e.getKey());
            for (int k = 0; k < a.length; k++) {
                double tol = rel * Math.max(Math.abs(a[k]), Math.abs(b[k]));
                assertEquals(a[k], b[k], tol, "ID " + e.getKey() + " " + GasSet.FIELD_NAMES[k]);
            }
        }
    }

    private static void assertSame(Map<Integer, double[]> ref, Map<Integer, double[]> got) {
        assertEquals(ref.keySet(), got.keySet());
        for (Map.Entry<Integer, double[]> e : ref.entrySet()) {
            double[] a = e.getValue();
            double[] b = got.get(e.getKey());
            for (int k = 0; k < a.length; k++) {
                assertEquals(a[k], b[k], "ID " + e.getKey() + " " + GasSet.FIELD_NAMES[k]);
            }
        }
    }

    /** {@link GasSet#clumpAndHalo} with the gas positions {@code extra} appended to the gas block. */
    private static Particles withExtraGas(Particles base, double[][] extra) {
        int nGas = base.gasCount() + extra.length;
        int n = base.count() + extra.length;
        Particles p = Particles.allocate(n, nGas);
        p.setCounts(n, nGas);
        for (int i = 0; i < n; i++) {
            int src;
            if (i < base.gasCount()) {
                src = i;
            } else if (i < nGas) {
                src = -1;
            } else {
                src = i - extra.length;
            }
            if (src >= 0) {
                System.arraycopy(base.pos(), 3 * src, p.pos(), 3 * i, 3);
                System.arraycopy(base.vel(), 3 * src, p.vel(), 3 * i, 3);
                p.mass()[i] = base.mass()[src];
                p.type()[i] = base.type()[src];
                if (i < nGas) {
                    p.entropy()[i] = base.entropy()[src];
                }
            } else {
                System.arraycopy(extra[i - base.gasCount()], 0, p.pos(), 3 * i, 3);
                p.mass()[i] = 1.0e-3;
                p.type()[i] = 0;
                p.entropy()[i] = 1;
            }
            p.id()[i] = i + 1;
        }
        return p;
    }

    @Test
    void allParticlesConvergeIntoTheBandSerial() throws Exception {
        Parameters params = GasSet.params(50, 2);
        List<Out> outs = ThreadCommunicator.map(1, c -> {
            GasSet s = GasSet.build(c, params, gasIcs, 0.3);
            Particles p = s.p();
            Density d = new Density(c, params, p, () -> 0.0, null, null);
            d.compute(s.tree(), 0, TIMEBASE_INTERVAL);
            long first = d.lastIterations();
            assertTrue(first > 0, "the start guess must need repeats");
            for (int i = 0; i < p.gasCount(); i++) {
                assertTrue(p.numNgb()[i] >= 48 && p.numNgb()[i] <= 52, "ID " + p.id()[i] + " ngb " + p.numNgb()[i]);
            }
            Map<Integer, double[]> after1 = GasSet.fields(p);
            // Second call at the converged hsml: Left/Right reset, no repeat, same values.
            d.compute(s.tree(), 0, TIMEBASE_INTERVAL);
            assertEquals(0, d.lastIterations());
            for (int i = 0; i < p.gasCount(); i++) {
                assertEquals(0.0, p.left()[i]);
                assertEquals(0.0, p.right()[i]);
            }
            assertSame(after1, GasSet.fields(p));
            return new Out(after1, first, "", null, p.gasCount(), null, 0);
        });
        assertEquals(gasIcs.gasCount(), outs.get(0).fields.size());
    }

    @Test
    void matchesBruteForceDensityAtFinalHsml() throws Exception {
        Parameters params = GasSet.params(50, 2);
        ThreadCommunicator.run(1, c -> {
            GasSet s = GasSet.build(c, params, gasIcs, 0.3);
            Particles p = s.p();
            new Density(c, params, p, () -> 0.0, null, null).compute(s.tree(), 0, TIMEBASE_INTERVAL);
            double[] pos = p.pos();
            double[] vp = p.velPred();
            for (int t = 0; t < p.gasCount(); t += p.gasCount() / 20) {
                double h = p.hsml()[t];
                double hinv = 1.0 / h;
                double hinv3 = hinv * hinv * hinv;
                double hinv4 = hinv3 * hinv;
                double rho = 0;
                double ngb = 0;
                double dh = 0;
                double div = 0;
                double[] rot = new double[3];
                double divScale = 0;
                double[] rotScale = new double[3];
                for (int j = 0; j < p.gasCount(); j++) {
                    double dx = pos[3 * t] - pos[3 * j];
                    double dy = pos[3 * t + 1] - pos[3 * j + 1];
                    double dz = pos[3 * t + 2] - pos[3 * j + 2];
                    double r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 >= h * h) {
                        continue;
                    }
                    double r = Math.sqrt(r2);
                    double u = r * hinv;
                    double wk = Kernel.wk(u, hinv3);
                    double dwk = Kernel.dwk(u, hinv4);
                    double m = p.mass()[j];
                    rho += m * wk;
                    ngb += Kernel.NORM_COEFF * wk / hinv3;
                    dh += -m * (Kernel.NUMDIMS * hinv * wk + u * dwk);
                    if (r > 0) {
                        double fac = m * dwk / r;
                        double dvx = vp[3 * t] - vp[3 * j];
                        double dvy = vp[3 * t + 1] - vp[3 * j + 1];
                        double dvz = vp[3 * t + 2] - vp[3 * j + 2];
                        double d = fac * (dx * dvx + dy * dvy + dz * dvz);
                        div -= d;
                        divScale += Math.abs(d);
                        double[] rc = {fac * (dz * dvy - dy * dvz), fac * (dx * dvz - dz * dvx),
                            fac * (dy * dvx - dx * dvy)};
                        for (int k = 0; k < 3; k++) {
                            rot[k] += rc[k];
                            rotScale[k] += Math.abs(rc[k]);
                        }
                    }
                }
                String id = "ID " + p.id()[t];
                assertEquals(rho, p.density()[t], 1e-13 * rho, id + " rho");
                assertEquals(ngb, p.numNgb()[t], 1e-13 * ngb, id + " ngb");
                assertEquals(div / rho, p.divVel()[t], 1e-13 * divScale / rho, id + " div");
                for (int k = 0; k < 3; k++) {
                    assertEquals(rot[k], p.rot()[3 * t + k], 1e-13 * rotScale[k], id + " rot" + k);
                }
                double curl = Math.sqrt(rot[0] * rot[0] + rot[1] * rot[1] + rot[2] * rot[2]) / rho;
                assertEquals(curl, p.curlVel()[t], 1e-12 * (rotScale[0] + rotScale[1] + rotScale[2]) / rho,
                        id + " curl");
                double factor = 1 / (1 + h * dh / (Kernel.NUMDIMS * rho));
                assertEquals(factor, p.dhsmlDensityFactor()[t], 1e-12 * Math.abs(factor), id + " dhsml");
                assertTrue(div != 0 && rot[2] != 0);
            }
        });
    }

    @Test
    void periodicBoxComesFromTheParameters() throws Exception {
        Parameters open = GasSet.params(50, 1);
        Parameters periodic = open.withOverride(Param.PeriodicBoundariesOn, "1").withOverride(Param.BoxSize, "100");
        Map<Integer, double[]> across = merge(run(1, periodic, GasSet.cube(400, 0, 9), 0.6, 0.0, 0, NOTHING));
        Map<Integer, double[]> middle = merge(run(1, open, GasSet.cube(400, 50, 9), 0.6, 0.0, 0, NOTHING));
        // velPred of GasSet depends on the position, so only the fields independent of it are compared
        assertEquals(middle.keySet(), across.keySet());
        for (Map.Entry<Integer, double[]> e : middle.entrySet()) {
            for (int k : new int[] {0, 1, 2, 5, 6}) {
                assertEquals(e.getValue()[k], across.get(e.getKey())[k], 1e-12 * Math.abs(e.getValue()[k]),
                        "ID " + e.getKey() + " " + GasSet.FIELD_NAMES[k]);
            }
        }
    }

    @Test
    void np3EqualsNp1AtRoundOff() throws Exception {
        Parameters params = GasSet.params(50, 1);
        for (Particles all : new Particles[] {sphere, gasIcs}) {
            List<Out> one = run(1, params, all, 0.2, 0.0, 0, NOTHING);
            List<Out> three = run(3, params, all, 0.2, 0.0, 0, NOTHING);
            assertTrue(one.get(0).iterations > 0);
            assertClose(merge(one), merge(three), 1e-12);
            assertEquals(one.get(0).iterations, three.get(0).iterations);
            assertEquals(one.get(0).log, three.get(0).log, "per-iteration repeat counts");
            for (Out o : three) {
                assertEquals(one.get(0).iterations, o.iterations, "every rank counts the same iterations");
            }
        }
    }

    @Test
    void tinyBufferGivesSameResult() throws Exception {
        Parameters params = GasSet.params(50, 1);
        List<Out> big = run(3, params, sphere, 0.2, 0.0, 0, NOTHING);
        List<Out> tiny = run(3, params, sphere, 0.2, 0.0, 3 + 3, NOTHING);
        assertSame(merge(big), merge(tiny));
        assertEquals(big.get(0).log, tiny.get(0).log);
        assertTrue(tiny.get(0).rounds > 10 * big.get(0).rounds,
                "the tiny buffer must force many export rounds: " + tiny.get(0).rounds + " vs " + big.get(0).rounds);
    }

    /** Gas counts per rank after the decomposition, for a clump centred at {@code center}. */
    private static void rankHoldingAllGas(double[] center, int expectedRank) throws Exception {
        Parameters params = GasSet.params(50, 2);
        Particles all = GasSet.clumpAndHalo(300, center, 0.04, 3000, 77);
        List<Out> one = run(1, params, all, 0.01, 0.0, 0, NOTHING);
        List<Out> four = run(4, params, all, 0.01, 0.0, 0, NOTHING);
        for (int r = 0; r < 4; r++) {
            assertEquals(r == expectedRank ? 300 : 0, four.get(r).nGas, "gas on rank " + r);
        }
        assertClose(merge(one), merge(four), 1e-12);
        assertEquals(one.get(0).log, four.get(0).log);
    }

    @Test
    void rankWithoutGasAndRankWithAllGas() throws Exception {
        rankHoldingAllGas(new double[] {0.05, 0.05, 0.05}, 0);
        rankHoldingAllGas(new double[] {0.05, 0.05, 0.95}, 3);
    }

    @Test
    void isolatedParticleConvergesOrFailsOnEveryRank() throws Exception {
        // A clump of 300 gas in the unit ball, one gas particle at distance 50: growth by 1.26, then bisection.
        Parameters params = GasSet.params(50, 2);
        Particles clump = withExtraGas(GasSet.clumpAndHalo(300, new double[] {0, 0, 0}, 1.0, 200, 5),
                new double[][] {{50, 0, 0}});
        List<Out> outs = run(2, params, clump, 0.3, 0.0, 0, NOTHING);
        Map<Integer, double[]> m = merge(outs);
        double[] far = m.get(301);
        assertNotNull(far);
        assertTrue(far[2] >= 48 && far[2] <= 52, "isolated ngb " + far[2]);
        assertTrue(far[1] > 49, "isolated hsml " + far[1]);
        assertTrue(outs.get(0).iterations <= Density.MAXITER);

        // Two gas particles 50 apart: weighted ngb <= 2 * NORM_COEFF * K1 = 21.3 < 25 for every h, so the target
        // of 50 is unreachable and h grows by 1.26 until MAXITER (no bracket ever forms).
        Particles two = GasSet.clumpAndHalo(2, new double[] {0.5, 0.5, 0.5}, 0.0, 200, 6);
        two.pos()[0] = -25;
        two.pos()[3] = 25;
        List<Out> failed = run(2, params, two, 0.3, 0.0, 0, NOTHING);
        for (Out o : failed) {
            assertEquals(FAIL_MSG, o.error);
        }
        assertTrue(failed.get(0).log.contains(
                String.format(Locale.ROOT, "ngb iteration %d: need to repeat for %d%09d particles.\n",
                        Density.MAXITER + 1, 0, 2)));
        assertEquals(Density.MAXITER + 1, failed.get(0).iterations);
    }

    @Test
    void noBracketFailsOnEveryRank() throws Exception {
        // hsml = 0 finds no neighbour (not even itself): ngb = 0 < target, Left = max(0, 0) = 0 = Right (endrun 8188).
        Parameters params = GasSet.params(50, 2);
        List<Out> outs = run(2, params, gasIcs, 0.3, 0.0, 0, p -> {
            for (int i = 0; i < p.gasCount(); i++) {
                if (p.id()[i] == 7) {
                    p.hsml()[i] = 0;
                }
            }
        });
        for (Out o : outs) {
            assertEquals(BRACKET_MSG, o.error);
        }
    }

    @Test
    void minGasHsmlClampBinds() throws Exception {
        Parameters params = GasSet.params(50, 1);
        Map<Integer, double[]> m = merge(run(2, params, sphere, 0.5, 0.5, 0, NOTHING));
        int atClamp = 0;
        for (Map.Entry<Integer, double[]> e : m.entrySet()) {
            double h = e.getValue()[1];
            assertTrue(h >= 0.5, "ID " + e.getKey() + " hsml " + h);
            if (h == 0.5) {
                atClamp++;
                assertTrue(e.getValue()[2] > 51, "only crowded particles stay at the clamp");
            }
        }
        assertTrue(atClamp > 0, "the clamp must bind");
    }

    @Test
    void minGasHsmlFollowsTheSupplier() throws Exception {
        Parameters params = GasSet.params(50, 1);
        GasSet s = GasSet.build(new SerialCommunicator(), params, sphere, 0.5);
        double[] floor = {0.5};
        Density d = new Density(new SerialCommunicator(), params, s.p(), () -> floor[0], null, null);
        d.compute(s.tree(), 0, TIMEBASE_INTERVAL);
        double[] hsml = s.p().hsml();
        List<Integer> clamped = new ArrayList<>();
        for (int i = 0; i < s.p().gasCount(); i++) {
            assertTrue(hsml[i] >= 0.5);
            if (hsml[i] == 0.5) {
                clamped.add(i);
            }
        }
        assertTrue(!clamped.isEmpty(), "the first floor must bind");

        floor[0] = 0.4;
        d.compute(s.tree(), 0, TIMEBASE_INTERVAL);
        for (int i : clamped) {
            assertTrue(hsml[i] < 0.5, "hsml " + hsml[i] + " still at the old floor");
        }
        int atClamp = 0;
        for (int i = 0; i < s.p().gasCount(); i++) {
            assertTrue(hsml[i] >= 0.4);
            if (hsml[i] == 0.4) {
                atClamp++;
            }
        }
        assertTrue(atClamp > 0, "the second floor must bind");
    }

    @Test
    void inactiveGasIsLeftAlone() throws Exception {
        Parameters params = GasSet.params(50, 2);
        Prepare halfInactive = p -> {
            for (int i = 0; i < p.gasCount(); i++) {
                if (p.id()[i] % 2 == 0) {
                    p.tiEndStep()[i] = 4;
                    p.tiBegStep()[i] = 0;
                    p.density()[i] = 1000 + p.id()[i];
                    p.hsml()[i] = 2000 + p.id()[i];
                    p.numNgb()[i] = 3000 + p.id()[i];
                    p.divVel()[i] = 4000 + p.id()[i];
                    p.curlVel()[i] = 5000 + p.id()[i];
                    p.dhsmlDensityFactor()[i] = 6000 + p.id()[i];
                    p.pressure()[i] = 7000 + p.id()[i];
                    p.left()[i] = 1;
                    p.right()[i] = 2;
                }
            }
        };
        List<Out> outs = ThreadCommunicator.map(2, c -> {
            GasSet s = GasSet.build(c, params, gasIcs, 0.3);
            Particles p = s.p();
            halfInactive.apply(p);
            new Density(c, params, p, () -> 0.0, null, null).compute(s.tree(), 0, TIMEBASE_INTERVAL);
            for (int i = 0; i < p.gasCount(); i++) {
                int id = p.id()[i];
                if (id % 2 == 0) {
                    assertEquals(4, p.tiEndStep()[i]);
                    // C resets Left and Right of every gas particle (density.c:91-97).
                    assertEquals(0.0, p.left()[i]);
                    assertEquals(0.0, p.right()[i]);
                }
            }
            return new Out(GasSet.fields(p), 0, "", null, p.gasCount(), null, 0);
        });
        Map<Integer, double[]> m = merge(outs);
        Map<Integer, double[]> allActive = merge(run(2, params, gasIcs, 0.3, 0.0, 0, NOTHING));
        for (Map.Entry<Integer, double[]> e : m.entrySet()) {
            int id = e.getKey();
            double[] v = e.getValue();
            if (id % 2 == 0) {
                for (int k = 0; k < v.length; k++) {
                    assertEquals(1000 * (k + 1) + id, v[k], "inactive ID " + id + " " + GasSet.FIELD_NAMES[k]);
                }
            } else {
                // The h iteration of a particle does not depend on the others' activity.
                assertTrue(Arrays.equals(allActive.get(id), v), "active ID " + id);
            }
        }
    }

    @Test
    void logLinesMatchCFormat() throws Exception {
        Parameters params = GasSet.params(50, 2);
        List<Out> outs = run(2, params, gasIcs, 0.3, 0.0, 0, NOTHING);
        assertEquals("", outs.get(1).log, "only rank 0 prints");
        String log = outs.get(0).log;
        assertFalse(log.contains("\r"));
        assertTrue(log.endsWith("\n"));
        String[] lines = log.split("\n");
        assertEquals(outs.get(0).iterations, lines.length);
        for (int k = 0; k < lines.length; k++) {
            Matcher mt = LOG_LINE.matcher(lines[k]);
            assertTrue(mt.matches(), lines[k]);
            assertEquals(k + 1, Integer.parseInt(mt.group(1)));
            long ntot = Long.parseLong(mt.group(2));
            assertTrue(ntot > 0 && ntot <= gasIcs.gasCount());
            assertEquals(String.format(Locale.ROOT, "ngb iteration %d: need to repeat for %d%09d particles.", k + 1,
                    ntot / 1000000000L, ntot % 1000000000L), lines[k]);
            assertTrue(lines[k].contains(" 0000000"), "leading zeros of %d%09d: " + lines[k]);
        }
    }

    @Test
    void timersAreCharged() throws Exception {
        Parameters params = GasSet.params(50, 2);
        List<Out> outs = run(2, params, gasIcs, 0.3, 0.0, 0, NOTHING);
        for (Out o : outs) {
            assertTrue(o.timers.get(CpuTimers.Category.HYDRO) > 0);
            assertTrue(o.timers.get(CpuTimers.Category.HYD_COMP_WALK) > 0);
            assertTrue(o.timers.get(CpuTimers.Category.ENSURE_NGB) > 0);
            assertTrue(o.timers.get(CpuTimers.Category.HYDRO) >= o.timers.get(CpuTimers.Category.ENSURE_NGB));
        }
    }

    // ---- White-box: final operations (density.c:291-311) and the h update (density.c:314-387) ----

    private static Particles one() {
        Particles p = Particles.allocate(1, 1);
        p.setCounts(1, 1);
        p.mass()[0] = 1;
        return p;
    }

    @Test
    void finalOperationsConvertTheAccumulators() {
        Particles p = one();
        p.hsml()[0] = 0.7;
        p.density()[0] = 2.5;
        p.dhsmlDensityFactor()[0] = -1.3; // the raw dhsml sum
        p.divVel()[0] = 0.9;
        p.rot()[0] = 0.3;
        p.rot()[1] = -0.4;
        p.rot()[2] = 1.2;
        p.entropy()[0] = 3.0;
        p.dtEntropy()[0] = 0.25;
        p.tiBegStep()[0] = 2;
        p.tiEndStep()[0] = 5;
        Density.finalOperations(p, 0, 4, 0.125);
        assertEquals(1 / (1 + 0.7 * -1.3 / (3 * 2.5)), p.dhsmlDensityFactor()[0]);
        assertEquals(Math.sqrt(0.3 * 0.3 + 0.4 * 0.4 + 1.2 * 1.2) / 2.5, p.curlVel()[0]);
        assertEquals(0.9 / 2.5, p.divVel()[0]);
        // Integer midpoint (2 + 5) / 2 = 3, so dt_entr = (4 - 3) * 0.125, not (4 - 3.5) * 0.125.
        assertEquals((3.0 + 0.25 * 0.125) * Math.pow(2.5, PhysicalConstants.GAMMA), p.pressure()[0]);
    }

    private static Density serial(Particles p, double des, double dev, double minGasHsml) throws Exception {
        return new Density(new SerialCommunicator(), GasSet.params(des, dev), p, () -> minGasHsml, null, null);
    }

    @Test
    void hUpdateFollowsC() throws Exception {
        Particles p = one();
        Density d = serial(p, 50, 2, 0.0);

        // Too few, no bracket: Left = h, h *= 1.26.
        p.hsml()[0] = 1.0;
        p.numNgb()[0] = 10;
        assertEquals(Density.REPEAT, d.updateHsml(0, 0));
        assertEquals(1.0, p.left()[0]);
        assertEquals(1.26, p.hsml()[0]);

        // Too many, Left set: Right = h, bisection in volume.
        p.numNgb()[0] = 90;
        assertEquals(Density.REPEAT, d.updateHsml(0, 1));
        assertEquals(1.26, p.right()[0]);
        assertEquals(Math.pow(0.5 * (Math.pow(1.0, 3) + Math.pow(1.26, 3)), 1.0 / 3), p.hsml()[0]);

        // Too many again with h < Right: Right = min(Right, h).
        double h = p.hsml()[0];
        assertEquals(Density.REPEAT, d.updateHsml(0, 2));
        assertEquals(h, p.right()[0]);

        // Tight bracket: accepted without touching h.
        p.left()[0] = 1.0;
        p.right()[0] = 1.0009;
        p.hsml()[0] = 1.0005;
        assertEquals(Density.CONVERGED, d.updateHsml(0, 3));
        assertEquals(1.0005, p.hsml()[0]);

        // In the band: converged.
        p.left()[0] = 0;
        p.right()[0] = 0;
        p.numNgb()[0] = 51.5;
        assertEquals(Density.CONVERGED, d.updateHsml(0, 0));

        // One-sided Newton (|ngb - des| < 0.5 des) with Right only.
        p.hsml()[0] = 2.0;
        p.numNgb()[0] = 60;
        p.dhsmlDensityFactor()[0] = 0.8;
        assertEquals(Density.REPEAT, d.updateHsml(0, 0));
        assertEquals(2.0, p.right()[0]);
        assertEquals(2.0 * (1 - (60 - 50.0) / (3 * 60.0) * 0.8), p.hsml()[0]);

        // Far too many with Right only: h /= 1.26.
        p.left()[0] = 0;
        p.right()[0] = 0;
        p.hsml()[0] = 2.0;
        p.numNgb()[0] = 200;
        assertEquals(Density.REPEAT, d.updateHsml(0, 0));
        assertEquals(2.0 / 1.26, p.hsml()[0]);

        // Left = Right = 0 after the update: endrun(8188).
        p.left()[0] = 0;
        p.right()[0] = 0;
        p.hsml()[0] = 0;
        p.numNgb()[0] = 0;
        assertEquals(Density.NO_BRACKET, d.updateHsml(0, 0));
    }

    @Test
    void hUpdateClampsAndStopsAtMinGasHsml() throws Exception {
        Particles p = one();
        Density d = serial(p, 50, 2, 0.5);
        p.hsml()[0] = 0.55;
        p.numNgb()[0] = 500;
        assertEquals(Density.REPEAT, d.updateHsml(0, 0));
        assertEquals(0.5, p.hsml()[0], "0.55 / 1.26 is clamped");
        // Too many but h <= 1.01 * MinGasHsml: accepted.
        assertEquals(Density.CONVERGED, d.updateHsml(0, 1));
        // Too few is never accepted by the clamp.
        p.numNgb()[0] = 10;
        assertEquals(Density.REPEAT, d.updateHsml(0, 2));
    }
}
