// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.sph;

import static es.udc.gac.jgadget.units.PhysicalConstants.TIMEBASE;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.cosmology.Cosmology;
import es.udc.gac.jgadget.cosmology.DriftKickTables;
import es.udc.gac.jgadget.cosmology.Timeline;
import es.udc.gac.jgadget.particles.Particles;
import org.junit.jupiter.api.Test;

/**
 * {@code GasDrift} against predict.c:56-75. The expected values of the Newtonian tests were computed
 * with Python's {@code math.exp} and {@code **} from the C formulas, not with the code under test.
 */
class GasDriftTest {

    private static final double MIN_HSML = 0.01;
    private static final double PRESSURE_ACTIVE = 1.3491959878596307;
    /** Newtonian [0, 1]: the interval is exactly 2^-28 and the times below are exact. */
    private static final Timeline NEWTON = Timeline.create(false, 0.0, 1.0);

    private static void assertRel(double expected, double actual) {
        assertEquals(expected, actual, Math.abs(expected) * 1e-15);
    }

    /** {@code n} gas particles (and nothing else) with the values of the hand-computed case. */
    private static Particles gas(int n) {
        Particles p = Particles.allocate(n + 1, n);
        p.setCounts(n + 1, n);
        for (int i = 0; i < n; i++) {
            p.type()[i] = 0;
            double[] g = {1.5, -2.0, 0.25};
            double[] h = {0.5, 4.0, -1.0};
            double[] v = {1.0, 2.0, 3.0};
            for (int k = 0; k < 3; k++) {
                p.gravAccel()[3 * i + k] = g[k];
                p.hydroAccel()[3 * i + k] = h[k];
                p.velPred()[3 * i + k] = v[k];
            }
            p.density()[i] = 2.0;
            p.divVel()[i] = 2.0;
            p.hsml()[i] = 0.3;
            p.entropy()[i] = 1.5;
            p.dtEntropy()[i] = 2.0;
            p.pressure()[i] = -999.0;
            // (tiBeg + tiEnd) is odd: 150000001 / 2 truncates to 75000000
            p.tiBegStep()[i] = 50000001;
            p.tiEndStep()[i] = 100000000;
        }
        return p;
    }

    @Test
    void matchesHandArithmetic() {
        Particles p = gas(1);
        int ti0 = 1 << 26;
        int ti1 = 3 << 26;
        new GasDrift(p, NEWTON, null, () -> MIN_HSML).drift(ti0, ti1, 0.5);

        // dt = (ti1 - ti0) * 2^-28 = 0.5 ; dt_entr = (ti1 - 75000000) * 2^-28
        assertRel(2.0, p.velPred()[0]);
        assertRel(3.0, p.velPred()[1]);
        assertRel(2.625, p.velPred()[2]);
        assertRel(0.7357588823428847, p.density()[0]);
        assertRel(0.4186837275256873, p.hsml()[0]);
        assertRel(1.4638515355263597, p.pressure()[0]);
    }

    @Test
    void hsmlFloorApplies() {
        Particles p = gas(1);
        p.divVel()[0] = -30.0;
        // unfloored: 0.3 * exp(0.333333333333 * -30 * 0.5) = 0.002021384099735746 < 0.01
        new GasDrift(p, NEWTON, null, () -> MIN_HSML).drift(1 << 26, 3 << 26, 0.5);
        assertEquals(MIN_HSML, p.hsml()[0]);
    }

    @Test
    void zeroLengthDriftStillRecomputesPressureAndFloor() {
        Particles p = gas(1);
        p.hsml()[0] = 0.001;
        p.tiBegStep()[0] = 100000001;
        p.tiEndStep()[0] = 200000000;
        int ti = 1 << 27;
        new GasDrift(p, NEWTON, null, () -> MIN_HSML).drift(ti, ti, 0.0);

        assertEquals(MIN_HSML, p.hsml()[0]);
        // dt_entr = (2^27 - 150000000) * 2^-28 = -0.05879354476928711
        assertRel(4.388887416641776, p.pressure()[0]);
        assertEquals(2.0, p.density()[0]);
        assertEquals(1.0, p.velPred()[0]);
        assertEquals(2.0, p.velPred()[1]);
        assertEquals(3.0, p.velPred()[2]);
    }

    @Test
    void minGasHsmlFollowsTheSupplier() {
        Particles p = gas(1);
        p.hsml()[0] = 0.001;
        double[] floor = {MIN_HSML};
        GasDrift drift = new GasDrift(p, NEWTON, null, () -> floor[0]);
        int ti = 1 << 27;

        drift.drift(ti, ti, 0.0);
        assertEquals(MIN_HSML, p.hsml()[0]);

        floor[0] = 2 * MIN_HSML;
        drift.drift(ti, ti, 0.0);
        assertEquals(2 * MIN_HSML, p.hsml()[0]);
    }

    @Test
    void inactiveParticlesDriftToo() {
        Particles p = gas(2);
        int ti1 = 3 << 26;
        // particle 0 ends its step at ti1 (active); particle 1 does not (it keeps the default 100000000)
        p.tiBegStep()[0] = 0;
        p.tiEndStep()[0] = ti1;
        new GasDrift(p, NEWTON, null, () -> MIN_HSML).drift(1 << 26, ti1, 0.5);

        for (int i = 0; i < 2; i++) {
            assertRel(0.7357588823428847, p.density()[i]);
            assertRel(0.4186837275256873, p.hsml()[i]);
            assertRel(2.625, p.velPred()[3 * i + 2]);
        }
        // dt_entr of particle 0 = (ti1 - ti1 / 2) * 2^-28 = 0.375
        assertRel(PRESSURE_ACTIVE, p.pressure()[0]);
        assertRel(1.4638515355263597, p.pressure()[1]);
    }

    @Test
    void comovingUsesTheKickFactors() {
        Cosmology eds = new Cosmology(1.0, 0.0, 0.100000001545942);
        Timeline tl = Timeline.create(true, 0.1, 1.0);
        DriftKickTables tables = DriftKickTables.create(eds, tl, 1.4);
        int ti0 = TIMEBASE / 4;
        int ti1 = TIMEBASE / 2;
        double dtDrift = tables.driftFactor(ti0, ti1);
        double grav = tables.gravKickFactor(ti0, ti1);
        double hydro = tables.hydroKickFactor(ti0, ti1);
        // the three factors are different, so a swap or a reuse of dtDrift would show
        assertTrue(Math.abs(grav / hydro - 1) > 1e-2);
        assertTrue(Math.abs(grav / dtDrift - 1) > 1e-2);
        assertTrue(Math.abs(hydro / dtDrift - 1) > 1e-2);

        Particles p = gas(1);
        p.divVel()[0] = 0.01;
        new GasDrift(p, tl, tables, () -> MIN_HSML).drift(ti0, ti1, dtDrift);

        double[] g = {1.5, -2.0, 0.25};
        double[] h = {0.5, 4.0, -1.0};
        double[] v = {1.0, 2.0, 3.0};
        for (int k = 0; k < 3; k++) {
            assertRel(v[k] + g[k] * grav + h[k] * hydro, p.velPred()[k]);
        }
        assertRel(2.0 * Math.exp(-0.01 * dtDrift), p.density()[0]);
        assertNotEquals(v[0] + (g[0] + h[0]) * dtDrift, p.velPred()[0]);
    }

    @Test
    void driftAddsGravPmToVelPred() {
        Cosmology eds = new Cosmology(1.0, 0.0, 0.100000001545942);
        Timeline tl = Timeline.create(true, 0.1, 1.0);
        DriftKickTables tables = DriftKickTables.create(eds, tl, 1.4);
        int ti0 = TIMEBASE / 4;
        int ti1 = TIMEBASE / 2;
        double dtDrift = tables.driftFactor(ti0, ti1);
        double grav = tables.gravKickFactor(ti0, ti1);
        double hydro = tables.hydroKickFactor(ti0, ti1);
        double[] g = {1.5, -2.0, 0.25};
        double[] h = {0.5, 4.0, -1.0};
        double[] v = {1.0, 2.0, 3.0};
        double[] pm = {0.7, 0.3, -5.0};

        // without enablePm GravPM is ignored, bit for bit
        Particles off = gas(1);
        System.arraycopy(pm, 0, off.gravPM(), 0, 3);
        new GasDrift(off, tl, tables, () -> MIN_HSML).drift(ti0, ti1, dtDrift);

        Particles on = gas(1);
        System.arraycopy(pm, 0, on.gravPM(), 0, 3);
        GasDrift drift = new GasDrift(on, tl, tables, () -> MIN_HSML);
        drift.enablePm();
        drift.drift(ti0, ti1, dtDrift);

        for (int k = 0; k < 3; k++) {
            double expected = v[k];
            expected += g[k] * grav + h[k] * hydro;
            assertEquals(expected, off.velPred()[k], 0.0);
            assertRel(v[k] + ((g[k] + pm[k]) * grav + h[k] * hydro), on.velPred()[k]);
        }
    }
}
