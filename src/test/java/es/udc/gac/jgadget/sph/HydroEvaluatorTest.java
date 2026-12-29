// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (hydra.c: hydro_force, hydro_evaluate), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.sph;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.cosmology.Cosmology;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.gravity.tree.Octree;
import es.udc.gac.jgadget.gravity.tree.TopLevel;
import es.udc.gac.jgadget.particles.Particles;
import java.util.Random;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/**
 * Tests of {@link HydroEvaluator}. The expected values of the two-particle tests were computed independently of the
 * implementation by a Python transcription of hydra.c:353-555 (IEEE doubles, correctly rounded {@code sqrt}), for the
 * pair below; {@link #cPair} is the same transcription in Java, used where many values are compared.
 *
 * <pre>
 * target i: pos (0,0,0), vel (0,0,0), h_i = 1, m = 1, rho = 2, P = 1.5, DhsmlDensityFactor 0.9,
 *           f1 = |0.3| / (|0.3| + 0.2 + 0.0001*soundspeed_i/1/1) (DivVel 0.3, CurlVel 0.2) = 0.5998658659146433
 * neighbour j: pos (0.3,0.2,-0.1), h_j = 0.6, m = 2, rho = 3, P = 2.5, DhsmlDensityFactor 1.1, DivVel -0.7, CurlVel 0.4
 * dx = pos_i - pos_j = (-0.3,-0.2,0.1), r2 = 0.14, r = 0.3742: u_i = r < 0.5, u_j = r/0.6 = 0.624 > 0.5 (both kernel
 * branches); the target itself is also a candidate, with r = 0, and is skipped.
 *
 * soundspeed_i = sqrt(GAMMA*P_i/rho_i); p_over_rho2_i = P_i/(rho_i*rho_i)*Dhsml_i
 * p_over_rho2_j = P_j/(rho_j*rho_j); soundspeed_j = sqrt(GAMMA*p_over_rho2_j*rho_j)   (before the Dhsml_j scaling)
 * vdotr = dx.(vel_i - vel_j); vdotr2 = vdotr (+ hubble_a2*r2 if comoving)
 * dwk_x = hinv4*u*(K3*u - K4) (u < 0.5) or hinv4*K6*(1-u)^2, hinv4 = hinv*hinv*hinv*hinv, hinv = 1/h_x
 * maxSignalVel = max(0, soundspeed_i + soundspeed_j)
 * if vdotr2 < 0: mu_ij = fac_mu*vdotr2/r; vsig = soundspeed_i + soundspeed_j - 3*mu_ij; maxSignalVel = max(., vsig)
 *     rho_ij = 0.5*(rho_i + rho_j); f2 = |div_j|/(|div_j| + curl_j + 0.0001*soundspeed_j/fac_mu/h_j)
 *     visc = 0.25*ArtBulkViscConst*vsig*(-mu_ij)/rho_ij*(f1 + f2)
 *     dt = imax(timestep, Ti_end_j - Ti_beg_j)*Timebase_interval
 *     if dt > 0 and dwk_i + dwk_j < 0: visc = dmin(visc, 0.5*fac_vsic_fix*vdotr2/(0.5*(m_i+m_j)*(dwk_i+dwk_j)*r*dt))
 * else visc = 0
 * p_over_rho2_j *= Dhsml_j; hfc_visc = 0.5*m_j*visc*(dwk_i+dwk_j)/r
 * hfc = hfc_visc + m_j*(p_over_rho2_i*dwk_i + p_over_rho2_j*dwk_j)/r
 * acc -= hfc*dx; dtEntropy += 0.5*hfc_visc*vdotr2
 * </pre>
 *
 * ArtBulkViscConst = 0.8 and Timebase_interval = 1 throughout.
 *
 * <p>Intermediate values of the pair (Python, same formulas): r2 = 0.14, r = 0.37416573867739417,
 * soundspeed_i = sqrt(5/3*1.5/2) = 1.118033988749895, soundspeed_j = sqrt(5/3*(2.5/9)*3) = 1.1785113019775793,
 * dwk_i (h_i = 1, u = r) = -5.016535448993223, dwk_j (h_j = 0.6, u = r/0.6) = -16.70180932218625;
 * approaching (vel_j = (-1,-0.5,0.2)): vdotr = -0.42, mu_ij = -1.1224972160321824, vsig = maxSignalVel =
 * 5.6640369388240215, f2 = 0.7/(0.7 + 0.4 + 0.0001*soundspeed_j/1/0.6) = 0.6362500260838448.
 * Limited (dt = 8): visc = 0.5*vdotr2/(0.5*3*(dwk_i+dwk_j)*r*8), which makes
 * dtEntropy = 0.5*(0.5*2*visc*(dwk_i+dwk_j)/r)*vdotr2 = 0.25*vdotr2^2/(1.5*8*r2) = 0.25*0.1764/1.68 = 0.02625.
 * With h_i = 0.3 < r < h_j only the h_j term remains: dwk_i = 0.
 * Synthetic factors (hubble_a2, fac_mu, fac_vsic_fix) = (0.07, 0.8, 0.03), comoving: vdotr2 = -0.42 + 0.07*0.14
 * = -0.4102, mu_ij = 0.8*vdotr2/r = -0.877044491459812, vsig = 4.92767876510691,
 * f2 = 0.7/(0.7 + 0.4 + 0.0001*soundspeed_j/0.8/0.6) = 0.6362216298520182; limited (dt = 8):
 * dtEntropy = 0.25*0.03*vdotr2^2/(1.5*8*r2) = 0.0075*0.16826404/1.68 = 0.00075117875.
 */
class HydroEvaluatorTest {

    private static final double GAMMA = 5.0 / 3;
    private static final double VISC = 0.8;
    private static final double TIMEBASE = 1.0;
    private static final double F1 = 0.5998658659146433;

    private static Softening softening;

    @BeforeAll
    static void load() throws Exception {
        // non-zero SofteningGas, so that coincident gas particles do not exhaust the tree nodes
        softening = Softening.create(GasSet.params(50, 1));
    }

    /** n gas particles, all fields zero. */
    private static Particles gas(int n) {
        Particles p = Particles.allocate(n, n);
        p.setCounts(n, n);
        for (int i = 0; i < n; i++) {
            p.id()[i] = i + 1;
            p.type()[i] = 0;
        }
        return p;
    }

    private static void set(Particles p, int i, double[] pos, double[] vel, double h, double m, double rho,
            double pressure, double dhsmlFactor, double div, double curl) {
        for (int k = 0; k < 3; k++) {
            p.pos()[3 * i + k] = pos[k];
            p.velPred()[3 * i + k] = vel[k];
        }
        p.hsml()[i] = h;
        p.mass()[i] = m;
        p.density()[i] = rho;
        p.pressure()[i] = pressure;
        p.dhsmlDensityFactor()[i] = dhsmlFactor;
        p.divVel()[i] = div;
        p.curlVel()[i] = curl;
    }

    /** The documented pair; the neighbour has velocity {@code vj} and Dhsml factor {@code dhsmlJ}. */
    private static Particles pair(double[] vj, double dhsmlJ) {
        Particles p = gas(2);
        set(p, 0, new double[] {0, 0, 0}, new double[] {0, 0, 0}, 1.0, 1.0, 2.0, 1.5, 0.9, 0.3, 0.2);
        set(p, 1, new double[] {0.3, 0.2, -0.1}, vj, 0.6, 2.0, 3.0, 2.5, dhsmlJ, -0.7, 0.4);
        return p;
    }

    private static final double[] APPROACHING = {-1, -0.5, 0.2};
    private static final double[] RECEDING = {1, 0.5, -0.2};

    /**
     * Builds the tree after every Hsml is set (the build computes hmax from it). A coincident pair is split down to
     * 1e-3 of the softening, so a few particles need many nodes: TreeAllocFactor 20.
     */
    private static HydroEvaluator evaluator(Particles p) {
        Octree t = Octree.build(p, softening, p.count(), 20, TopLevel.single(p, p.count()));
        return new HydroEvaluator(t, p, new NeighbourSearch(t, p), VISC, TIMEBASE);
    }

    /** Evaluates local particle {@code i} with its stored data and the given f1 and timestep. */
    private static HydroEvaluator.Sums evalLocal(HydroEvaluator ev, Particles p, int i, double f1, int timestep) {
        HydroEvaluator.Sums s = new HydroEvaluator.Sums();
        ev.evaluate(p.pos()[3 * i], p.pos()[3 * i + 1], p.pos()[3 * i + 2], p.velPred()[3 * i],
                p.velPred()[3 * i + 1], p.velPred()[3 * i + 2], p.hsml()[i], p.mass()[i], p.density()[i],
                p.pressure()[i], f1, p.dhsmlDensityFactor()[i], timestep, new boolean[1], s);
        return s;
    }

    private static void assertRel(double expected, double actual) {
        assertEquals(expected, actual, Math.abs(expected) * 1e-15);
    }

    private static void assertSums(double[] expected, HydroEvaluator.Sums s) {
        assertRel(expected[0], s.acc0);
        assertRel(expected[1], s.acc1);
        assertRel(expected[2], s.acc2);
        assertRel(expected[3], s.dtEntropy);
        assertRel(expected[4], s.maxSignalVel);
    }

    private static void assertSumsExact(double[] expected, HydroEvaluator.Sums s) {
        assertEquals(expected[0], s.acc0);
        assertEquals(expected[1], s.acc1);
        assertEquals(expected[2], s.acc2);
        assertEquals(expected[3], s.dtEntropy);
        assertEquals(expected[4], s.maxSignalVel);
    }

    @Test
    void approachingPairMatchesHandArithmetic() {
        // vdotr = (-0.3)(1) + (-0.2)(0.5) + (0.1)(-0.2) = -0.42 < 0: viscosity; dt = imax(0, 0)*1 = 0: no limiter
        Particles p = pair(APPROACHING, 1.1);
        HydroEvaluator.Sums s = evalLocal(evaluator(p), p, 0, F1, 0);
        assertSums(new double[] {-21.846748482292316, -14.56449898819488, 7.28224949409744, 7.663771129154579,
            5.6640369388240215}, s);
        // vsig = soundspeed_i + soundspeed_j - 3*mu_ij exceeds soundspeed_i + soundspeed_j
        assertTrue(s.maxSignalVel > Math.sqrt(GAMMA * 1.5 / 2.0) + Math.sqrt(GAMMA * 2.5 / 3.0));
    }

    @Test
    void recedingPairHasNoViscosity() {
        // vdotr = +0.42 >= 0: visc = 0, so hfc is the pressure term only and dtEntropy is exactly 0
        Particles p = pair(RECEDING, 1.1);
        HydroEvaluator.Sums s = evalLocal(evaluator(p), p, 0, F1, 0);
        assertSums(new double[] {-10.898504012071491, -7.265669341380995, 3.6328346706904977, 0.0,
            2.296545290727474}, s);
        assertEquals(0.0, s.dtEntropy);
    }

    @Test
    void soundspeedJUsesTheUnscaledPressureTerm() {
        // receding, so maxSignalVel = soundspeed_i + soundspeed_j, with soundspeed_j from P_j/(rho_j*rho_j) before
        // the scaling by DhsmlDensityFactor_j = 0.5 (scaled first, it would be smaller by sqrt(0.5))
        Particles p = pair(RECEDING, 0.5);
        HydroEvaluator.Sums s = evalLocal(evaluator(p), p, 0, F1, 0);
        double soundspeedI = Math.sqrt(GAMMA * 1.5 / 2.0);
        double pOverRho2J = 2.5 / (3.0 * 3.0);
        double soundspeedJ = Math.sqrt(GAMMA * pOverRho2J * 3.0);
        assertEquals(soundspeedI + soundspeedJ, s.maxSignalVel);
        assertSumsExact(cPair(p, 0, 1, F1, 0, HydroFactors.at(1.0, false, null)), s);
    }

    @Test
    void viscosityLimiterActsOnlyWithPositiveTimestep() {
        Particles p = pair(APPROACHING, 1.1);
        HydroEvaluator ev = evaluator(p);
        // timestep 0 and Ti_end_j - Ti_beg_j = 0: dt = 0, the unlimited viscosity (same as the approaching test)
        HydroEvaluator.Sums free = evalLocal(ev, p, 0, F1, 0);
        assertRel(7.663771129154579, free.dtEntropy);
        // timestep 4 and Ti_end_j - Ti_beg_j = 8: dt = imax(4, 8)*1 = 8, dwk_i + dwk_j < 0, and the limited value
        // 0.5*fac_vsic_fix*vdotr2/(0.5*(m+m_j)*(dwk_i+dwk_j)*r*dt) is below visc, so it replaces it
        p.tiBegStep()[1] = 0;
        p.tiEndStep()[1] = 8;
        HydroEvaluator.Sums limited = evalLocal(ev, p, 0, F1, 4);
        assertSums(new double[] {-10.936004012071491, -7.290669341380995, 3.6453346706904974, 0.026250000000000002,
            5.6640369388240215}, limited);
        assertTrue(limited.dtEntropy < free.dtEntropy);
        // maxSignalVel does not depend on the limiter
        assertEquals(free.maxSignalVel, limited.maxSignalVel);
        // timestep 8 and Ti_end_j - Ti_beg_j = 0: dt = imax(8, 0)*1 = 8 comes from the target, same limited result
        p.tiEndStep()[1] = 0;
        assertSums(new double[] {-10.936004012071491, -7.290669341380995, 3.6453346706904974, 0.026250000000000002,
            5.6640369388240215}, evalLocal(ev, p, 0, F1, 8));
    }

    @Test
    void pairInsideOnlyTheNeighbourKernel() {
        // h_i = 0.3 <= r = 0.374 < h_j = 0.6: found only through r2 < h_j*h_j, with dwk_i = 0, so
        // hfc_visc = 0.5*m_j*visc*dwk_j/r and hfc = hfc_visc + m_j*p_over_rho2_j*dwk_j/r
        Particles p = pair(APPROACHING, 1.1);
        p.hsml()[0] = 0.3;
        HydroEvaluator.Sums s = evalLocal(evaluator(p), p, 0, F1, 0);
        assertSums(new double[] {-16.602937629989302, -11.068625086659535, 5.534312543329768, 5.893581920564772,
            5.6640369388240215}, s);
    }

    @Test
    void distinctSyntheticFactorsEachEnterTheirOwnTerm() {
        // GAMMA = 5/3 makes fac_mu = 1 and fac_vsic_fix == hubble_a2 bit for bit, so swaps between them are
        // invisible with real factors: hubble_a2 = 0.07 enters vdotr2, fac_mu = 0.8 mu_ij and f2, fac_vsic_fix = 0.03
        // the limiter (values in the class comment)
        HydroFactors f = new HydroFactors(0.07, 0.8, 0.03, true);
        Particles p = pair(APPROACHING, 1.1);
        HydroEvaluator ev = evaluator(p);
        ev.setFactors(f);
        assertSums(new double[] {-18.340461311258057, -12.226974207505371, 6.113487103752686, 5.087818140210549,
            4.92767876510691}, evalLocal(ev, p, 0, F1, 0));
        assertSums(new double[] {-10.89960276207149, -7.266401841380994, 3.633200920690497, 0.0007511787500000001,
            4.92767876510691}, evalLocal(ev, p, 0, F1, 8));
    }

    @Test
    void coincidentParticlesGiveFiniteResults() {
        // particles 0 and 1 at the same point (r = 0 with each other and with themselves), particle 2 in range
        Particles p = gas(3);
        set(p, 0, new double[] {0.5, 0.5, 0.5}, new double[] {0, 0, 0}, 0.2, 1.0, 2.0, 1.5, 0.9, 0.3, 0.2);
        set(p, 1, new double[] {0.5, 0.5, 0.5}, new double[] {3, -1, 2}, 0.25, 1.5, 1.0, 40.0, 1.2, 0.1, 0.3);
        set(p, 2, new double[] {0.6, 0.55, 0.45}, new double[] {-1, -0.5, 0.2}, 0.15, 2.0, 3.0, 2.5, 1.1, -0.7, 0.4);
        Particles without = gas(2);
        set(without, 0, new double[] {0.5, 0.5, 0.5}, new double[] {0, 0, 0}, 0.2, 1.0, 2.0, 1.5, 0.9, 0.3, 0.2);
        set(without, 1, new double[] {0.6, 0.55, 0.45}, new double[] {-1, -0.5, 0.2}, 0.15, 2.0, 3.0, 2.5, 1.1, -0.7,
                0.4);

        HydroEvaluator.Sums s = evalLocal(evaluator(p), p, 0, F1, 0);
        HydroEvaluator.Sums ref = evalLocal(evaluator(without), without, 0, F1, 0);
        assertTrue(Double.isFinite(s.acc0) && Double.isFinite(s.acc1) && Double.isFinite(s.acc2));
        assertTrue(Double.isFinite(s.dtEntropy) && Double.isFinite(s.maxSignalVel));
        assertTrue(s.acc0 != 0 && s.dtEntropy != 0);
        // the r = 0 pair contributes nothing: not even to maxSignalVel (particle 1 has the largest sound speed)
        assertSumsExact(new double[] {ref.acc0, ref.acc1, ref.acc2, ref.dtEntropy, ref.maxSignalVel}, s);
        assertSumsExact(cPair(p, 0, 2, F1, 0, HydroFactors.at(1.0, false, null)), s);

        // the coincident partner as target: also finite
        HydroEvaluator.Sums t = evalLocal(evaluator(p), p, 1, 0.5, 0);
        assertTrue(Double.isFinite(t.acc0) && Double.isFinite(t.acc1) && Double.isFinite(t.acc2)
                && Double.isFinite(t.dtEntropy));
    }

    @Test
    void importedEqualsLocalForSameData() {
        Random rnd = new Random(11);
        int n = 300;
        Particles p = gas(n);
        for (int i = 0; i < n; i++) {
            double[] pos = {rnd.nextDouble(), rnd.nextDouble(), rnd.nextDouble()};
            double[] vel = {rnd.nextDouble() - 0.5, rnd.nextDouble() - 0.5, rnd.nextDouble() - 0.5};
            set(p, i, pos, vel, 0.08 + 0.1 * rnd.nextDouble(), 0.5 + rnd.nextDouble(), 1 + rnd.nextDouble(),
                    0.5 + rnd.nextDouble(), 0.8 + 0.4 * rnd.nextDouble(), rnd.nextDouble() - 0.5,
                    rnd.nextDouble());
            p.tiBegStep()[i] = 0;
            p.tiEndStep()[i] = 1 << rnd.nextInt(4);
        }
        HydroEvaluator ev = evaluator(p);
        ev.setFactors(HydroFactors.at(0.5, true, new Cosmology(0.3, 0.7, 0.1)));
        int t = 17;
        int timestep = p.tiEndStep()[t] - p.tiBegStep()[t];
        HydroEvaluator.Sums a = evalLocal(ev, p, t, 0.4, timestep);

        byte[] buf = new byte[HydroCodec.REQUEST_BYTES];
        double[] pos = {p.pos()[3 * t], p.pos()[3 * t + 1], p.pos()[3 * t + 2]};
        double[] vel = {p.velPred()[3 * t], p.velPred()[3 * t + 1], p.velPred()[3 * t + 2]};
        HydroCodec.packRequest(pos, vel, p.hsml()[t], p.mass()[t], p.density()[t], p.pressure()[t], 0.4,
                p.dhsmlDensityFactor()[t], timestep, t, buf, 0);
        HydroCodec.Request rq = new HydroCodec.Request();
        HydroCodec.unpackRequest(buf, 0, rq);
        HydroEvaluator.Sums b = new HydroEvaluator.Sums();
        ev.evaluate(rq.pos[0], rq.pos[1], rq.pos[2], rq.vel[0], rq.vel[1], rq.vel[2], rq.hsml, rq.mass, rq.density,
                rq.pressure, rq.f1, rq.dhsmlDensityFactor, rq.timestep, null, b);
        assertTrue(a.maxSignalVel > 0 && a.dtEntropy != 0 && a.acc0 != 0);
        assertSumsExact(new double[] {a.acc0, a.acc1, a.acc2, a.dtEntropy, a.maxSignalVel}, b);
    }

    @Test
    void periodicPairEqualsShiftedPair() {
        for (int axis = 0; axis < 3; axis++) {
            // across the boundary of a box of 100 (dx = +-98 before the wrap) and the same pair in its middle
            Particles p = wrapPair(axis, 99, 1);
            Particles q = wrapPair(axis, 49, 51);
            HydroEvaluator periodic = boxEvaluator(p, 100);
            HydroEvaluator shifted = boxEvaluator(q, 0);
            for (int target = 0; target < 2; target++) {
                HydroEvaluator.Sums a = evalLocal(periodic, p, target, F1, 0);
                HydroEvaluator.Sums b = evalLocal(shifted, q, target, F1, 0);
                double[] expected = {b.acc0, b.acc1, b.acc2, b.dtEntropy, b.maxSignalVel};
                double[] actual = {a.acc0, a.acc1, a.acc2, a.dtEntropy, a.maxSignalVel};
                for (int k = 0; k < expected.length; k++) {
                    assertTrue(expected[k] != 0, "reference " + k);
                    assertEquals(expected[k], actual[k], Math.abs(expected[k]) * 1e-13,
                            "axis " + axis + " target " + target + " sum " + k);
                }
            }
        }
    }

    /** An approaching pair separated mainly along {@code axis}, at {@code x0} and {@code x1} on that axis. */
    private static Particles wrapPair(int axis, double x0, double x1) {
        Particles p = gas(2);
        set(p, 0, rotated(axis, x0, 10, 10), rotated(axis, 1, 0.25, 0.125), 4.0, 1.0, 2.0, 1.5, 0.9, 0.3, 0.2);
        set(p, 1, rotated(axis, x1, 10.5, 9.75), rotated(axis, -1, -0.5, 0.5), 4.0, 2.0, 3.0, 2.5, 1.1, -0.7, 0.4);
        return p;
    }

    private static double[] rotated(int axis, double x, double y, double z) {
        double[] v = new double[3];
        v[axis] = x;
        v[(axis + 1) % 3] = y;
        v[(axis + 2) % 3] = z;
        return v;
    }

    private static HydroEvaluator boxEvaluator(Particles p, double box) {
        Octree t = Octree.build(p, softening, p.count(), 20, TopLevel.single(p, p.count()));
        return new HydroEvaluator(t, p, new NeighbourSearch(t, p, box), VISC, TIMEBASE, box);
    }

    @Test
    void comovingFactorsAtHalfScaleFactor() {
        HydroFactors flat = HydroFactors.at(0.5, false, null);
        assertEquals(new HydroFactors(1.0, 1.0, 1.0, false), flat);

        // a = 0.5, Omega0 = 0.3, OmegaLambda = 0.7, Hubble = 0.1 (hydra.c:78-91)
        double a = 0.5;
        double hubbleA = 0.1 * Math.sqrt(0.3 / (a * a * a) + (1 - 0.3 - 0.7) / (a * a) + 0.7);
        HydroFactors f = HydroFactors.at(a, true, new Cosmology(0.3, 0.7, 0.1));
        assertTrue(f.comoving());
        assertEquals(a * a * hubbleA, f.hubbleA2());
        assertEquals(Math.pow(a, 3 * (GAMMA - 1) / 2) / a, f.facMu());
        assertEquals(hubbleA * Math.pow(a, 3 * (GAMMA - 1)), f.facVsicFix());
        // values of the independent Python transcription
        assertEquals(0.04401704215414752, f.hubbleA2());
        assertEquals(1.0, f.facMu());
        assertEquals(0.04401704215414752, f.facVsicFix());

        // vdotr2 = vdotr + hubble_a2*r2 = -0.42 + 0.044*0.14; unlimited, then limited (fac_vsic_fix enters)
        Particles p = pair(APPROACHING, 1.1);
        HydroEvaluator ev = evaluator(p);
        ev.setFactors(f);
        assertSums(new double[] {-21.59200865917997, -14.394672439453315, 7.197336219726657, 7.375624082516222,
            5.61462793154802}, evalLocal(ev, p, 0, F1, 0));
        p.tiEndStep()[1] = 8;
        assertSums(new double[] {-10.900130432402273, -7.266753621601516, 3.633376810800758, 0.0011217898486856291,
            5.61462793154802}, evalLocal(ev, p, 0, F1, 4));
        // dt from the target step: imax(8, 0) = 8
        p.tiEndStep()[1] = 0;
        assertSums(new double[] {-10.900130432402273, -7.266753621601516, 3.633376810800758, 0.0011217898486856291,
            5.61462793154802}, evalLocal(ev, p, 0, F1, 8));
    }

    @Test
    void f2DividesByFacMuThenHsml() {
        // f2 = |div_j|/(|div_j| + curl_j + 0.0001*soundspeed_j/fac_mu/h_j): with a tiny DivVel the last term
        // dominates the denominator, so f2 keeps the relative rounding of that term; with f1 = 0 it is not lost in
        // f1 + f2, and dtEntropy = 0.5*hfc_visc*vdotr2 carries it (no pressure term). The two division orders
        // round differently for some fac_mu, which the exact comparison sees. fac_mu is exactly 1 for
        // GAMMA = 5/3 (pow(a, 1.0)/a), so synthetic factors are used.
        Particles p = pair(APPROACHING, 1.1);
        p.divVel()[1] = 1e-7;
        p.curlVel()[1] = 0;
        HydroEvaluator ev = evaluator(p);
        for (int q = 0; q < 40; q++) {
            HydroFactors f = new HydroFactors(1.0, 0.3 + 0.037 * q, 1.0, false);
            ev.setFactors(f);
            assertSumsExact(cPair(p, 0, 1, 0.0, 0, f), evalLocal(ev, p, 0, 0.0, 0));
        }
    }

    @Test
    void sumsAreOverwrittenByEveryCall() {
        // the caller's scratch is reset by each call, not accumulated (maxSignalVel starts at 0)
        Particles p = pair(APPROACHING, 1.1);
        HydroEvaluator ev = evaluator(p);
        HydroEvaluator.Sums s = new HydroEvaluator.Sums();
        for (int k = 0; k < 2; k++) {
            ev.evaluate(0, 0, 0, 0, 0, 0, 1.0, 1.0, 2.0, 1.5, F1, 0.9, 0, null, s);
        }
        assertRel(-21.846748482292316, s.acc0);
        assertRel(5.6640369388240215, s.maxSignalVel);
        assertFalse(Double.isNaN(s.dtEntropy));
        assertNotEquals(0.0, s.acc2);
    }

    /**
     * The C transcription for target {@code i} (local data) and the single contributing neighbour {@code j}:
     * {@code {acc0, acc1, acc2, dtEntropy, maxSignalVel}}.
     */
    private static double[] cPair(Particles p, int i, int j, double f1, int timestep, HydroFactors fac) {
        final double k3 = 45.836623610466;
        final double k4 = 30.557749073644;
        final double k6 = -15.278874536822;
        double[] pos = p.pos();
        double[] vel = p.velPred();
        double hI = p.hsml()[i];
        double mass = p.mass()[i];
        double rho = p.density()[i];
        double pressure = p.pressure()[i];
        double soundspeedI = Math.sqrt(GAMMA * pressure / rho);
        double acc0 = 0;
        double acc1 = 0;
        double acc2 = 0;
        double dtEntropy = 0;
        double maxSignalVel = 0;
        double pOverRho2I = pressure / (rho * rho) * p.dhsmlDensityFactor()[i];
        double hI2 = hI * hI;
        double dx = pos[3 * i] - pos[3 * j];
        double dy = pos[3 * i + 1] - pos[3 * j + 1];
        double dz = pos[3 * i + 2] - pos[3 * j + 2];
        double r2 = dx * dx + dy * dy + dz * dz;
        double hJ = p.hsml()[j];
        if (r2 < hI2 || r2 < hJ * hJ) {
            double r = Math.sqrt(r2);
            if (r > 0) {
                double rhoJ = p.density()[j];
                double pOverRho2J = p.pressure()[j] / (rhoJ * rhoJ);
                double soundspeedJ = Math.sqrt(GAMMA * pOverRho2J * rhoJ);
                double dvx = vel[3 * i] - vel[3 * j];
                double dvy = vel[3 * i + 1] - vel[3 * j + 1];
                double dvz = vel[3 * i + 2] - vel[3 * j + 2];
                double vdotr = dx * dvx + dy * dvy + dz * dvz;
                double vdotr2 = fac.comoving() ? vdotr + fac.hubbleA2() * r2 : vdotr;
                double dwkI = 0;
                double dwkJ = 0;
                if (r2 < hI2) {
                    double hinv = 1.0 / hI;
                    double hinv4 = hinv * hinv * hinv * hinv;
                    double u = r * hinv;
                    dwkI = u < 0.5 ? hinv4 * u * (k3 * u - k4) : hinv4 * k6 * (1.0 - u) * (1.0 - u);
                }
                if (r2 < hJ * hJ) {
                    double hinv = 1.0 / hJ;
                    double hinv4 = hinv * hinv * hinv * hinv;
                    double u = r * hinv;
                    dwkJ = u < 0.5 ? hinv4 * u * (k3 * u - k4) : hinv4 * k6 * (1.0 - u) * (1.0 - u);
                }
                if (soundspeedI + soundspeedJ > maxSignalVel) {
                    maxSignalVel = soundspeedI + soundspeedJ;
                }
                double visc;
                if (vdotr2 < 0) {
                    double muIj = fac.facMu() * vdotr2 / r;
                    double vsig = soundspeedI + soundspeedJ - 3 * muIj;
                    if (vsig > maxSignalVel) {
                        maxSignalVel = vsig;
                    }
                    double rhoIj = 0.5 * (rho + rhoJ);
                    double divJ = p.divVel()[j];
                    double f2 = Math.abs(divJ)
                            / (Math.abs(divJ) + p.curlVel()[j] + 0.0001 * soundspeedJ / fac.facMu() / hJ);
                    visc = 0.25 * VISC * vsig * (-muIj) / rhoIj * (f1 + f2);
                    double dt = Math.max(timestep, p.tiEndStep()[j] - p.tiBegStep()[j]) * TIMEBASE;
                    if (dt > 0 && (dwkI + dwkJ) < 0) {
                        double lim = 0.5 * fac.facVsicFix() * vdotr2
                                / (0.5 * (mass + p.mass()[j]) * (dwkI + dwkJ) * r * dt);
                        visc = visc < lim ? visc : lim;
                    }
                } else {
                    visc = 0;
                }
                pOverRho2J *= p.dhsmlDensityFactor()[j];
                double hfcVisc = 0.5 * p.mass()[j] * visc * (dwkI + dwkJ) / r;
                double hfc = hfcVisc + p.mass()[j] * (pOverRho2I * dwkI + pOverRho2J * dwkJ) / r;
                acc0 -= hfc * dx;
                acc1 -= hfc * dy;
                acc2 -= hfc * dz;
                dtEntropy += 0.5 * hfcVisc * vdotr2;
            }
        }
        return new double[] {acc0, acc1, acc2, dtEntropy, maxSignalVel};
    }
}
