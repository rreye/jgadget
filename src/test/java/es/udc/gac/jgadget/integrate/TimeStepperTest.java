// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.integrate;

import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA;
import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA_MINUS1;
import static es.udc.gac.jgadget.units.PhysicalConstants.TIMEBASE;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.cosmology.Cosmology;
import es.udc.gac.jgadget.cosmology.DriftKickTables;
import es.udc.gac.jgadget.cosmology.Timeline;
import es.udc.gac.jgadget.gravity.Softening;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.units.Units;
import java.util.ArrayList;
import java.util.List;
import java.util.function.DoubleSupplier;
import org.junit.jupiter.api.Test;

class TimeStepperTest {

    /** Newtonian timeline [0, 1]: the interval is exactly 2^-28. */
    private static final Timeline UNIT = Timeline.create(false, 0.0, 1.0);

    /** galaxy.param (ErrTolIntAccuracy 0.025, halo softening 1.0) with the given overrides. */
    private static Parameters params(double maxStep, double minStep) throws Exception {
        return ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.MaxSizeTimestep, Double.toString(maxStep))
                .withOverride(Param.MinSizeTimestep, Double.toString(minStep));
    }

    /** One halo particle (type 1) at rest at the origin with acceleration (ax, ay, az). */
    private static Particles one(double ax, double ay, double az) {
        Particles p = Particles.allocate(1, 0);
        p.setCounts(1, 0);
        p.mass()[0] = 1.0;
        p.id()[0] = 1;
        p.type()[0] = 1;
        p.gravAccel()[0] = ax;
        p.gravAccel()[1] = ay;
        p.gravAccel()[2] = az;
        return p;
    }

    private static TimeStepper newtonian(Parameters params, Particles p) {
        return new TimeStepper(params, UNIT, Softening.create(params), null, null, p);
    }

    @Test
    void timestepFollowsAccelerationCriterion() throws Exception {
        Parameters params = params(1.0, 0.0);
        Particles p = one(0.0, 4.0, 0.0);
        TimeStepper ts = newtonian(params, p);

        double dt = Math.sqrt(2 * 0.025 * 1.0 / 4.0);
        int expected = (int) (dt / UNIT.timebaseInterval());
        assertEquals(expected, ts.timestep(0));

        ts.advanceAndFindTimesteps(0);
        int pow2 = Integer.highestOneBit(expected);
        assertEquals(0, p.tiBegStep()[0]);
        assertEquals(pow2, p.tiEndStep()[0]);
    }

    @Test
    void zeroAccelerationUsesTinyAcceleration() throws Exception {
        Parameters params = params(0.01, 0.0);
        Particles p = one(0.0, 0.0, 0.0);
        TimeStepper ts = newtonian(params, p);

        assertEquals((int) (0.01 / UNIT.timebaseInterval()), ts.timestep(0));
        ts.advanceAndFindTimesteps(0);
        assertEquals(0.0, p.vel()[0]);
        assertEquals(0.0, p.vel()[1]);
        assertEquals(0.0, p.vel()[2]);
    }

    @Test
    void synchronizationOnlyGrowsWhenAligned() throws Exception {
        // a = 0 and MaxSizeTimestep = 2^-17: the particle wants a step of exactly 2s = 2^11,
        // twice its old step s.
        int s = 1 << 10;
        Parameters params = params(Math.scalb(1.0, -17), 0.0);

        // Old step [2s, 3s]: (TIMEBASE - 3s) % 2s == s != 0, so the step stays at s.
        Particles p = one(0.0, 0.0, 0.0);
        p.tiBegStep()[0] = 2 * s;
        p.tiEndStep()[0] = 3 * s;
        newtonian(params, p).advanceAndFindTimesteps(3 * s);
        assertEquals(3 * s, p.tiBegStep()[0]);
        assertEquals(4 * s, p.tiEndStep()[0]);

        // Old step [3s, 4s]: 4s is a multiple of 2s, so the step doubles.
        Particles q = one(0.0, 0.0, 0.0);
        q.tiBegStep()[0] = 3 * s;
        q.tiEndStep()[0] = 4 * s;
        newtonian(params, q).advanceAndFindTimesteps(4 * s);
        assertEquals(4 * s, q.tiBegStep()[0]);
        assertEquals(6 * s, q.tiEndStep()[0]);
    }

    @Test
    void kickMatchesAnalyticFreeFall() throws Exception {
        // MaxSizeTimestep 1/8 caps every step at exactly TIMEBASE/8.
        Parameters params = params(0.125, 0.0).withOverride(Param.ErrTolIntAccuracy, "1000");
        double[] a = {1.5, -2.0, 0.25};
        double[] x0 = {1.0, 2.0, -3.0};
        Particles p = one(a[0], a[1], a[2]);
        for (int k = 0; k < 3; k++) {
            p.pos()[k] = x0[k];
        }
        TimeStepper ts = newtonian(params, p);
        double interval = UNIT.timebaseInterval();

        int ti = 0;
        int steps = 0;
        while (true) {
            ts.advanceAndFindTimesteps(ti);
            if (ti == TIMEBASE) {
                break;
            }
            int next = p.tiEndStep()[0];
            assertEquals(TIMEBASE / 8, next - ti);
            double dt = (next - ti) * interval;
            for (int k = 0; k < 3; k++) {
                p.pos()[k] += p.vel()[k] * dt;
            }
            ti = next;
            steps++;
        }
        assertEquals(8, steps);
        assertEquals(TIMEBASE, p.tiBegStep()[0]);
        assertEquals(TIMEBASE, p.tiEndStep()[0]);
        double t = 1.0;
        for (int k = 0; k < 3; k++) {
            assertEquals(a[k] * t, p.vel()[k], 1e-12);
            assertEquals(x0[k] + 0.5 * a[k] * t * t, p.pos()[k], 1e-12);
        }
    }

    @Test
    void messagesAreLocaleIndependent() throws Exception {
        java.util.Locale saved = java.util.Locale.getDefault();
        java.util.Locale.setDefault(new java.util.Locale("es", "ES"));
        try {
            // endrun 818: dt capped at MaxSizeTimestep = 1.0 = TimeMax - TimeBegin gives ti_step = TIMEBASE
            TimeStepper big = newtonian(params(1.0, 0.0), one(0.0, 1e-10, 0.0));
            RankLocalException e818 = assertThrows(RankLocalException.class, () -> big.timestep(0));
            assertTrue(e818.getMessage().contains("endrun 818"), e818.getMessage());
            assertTrue(!java.util.regex.Pattern.compile("\\d,\\d").matcher(e818.getMessage()).find(),
                    e818.getMessage());

            TimeStepper small = newtonian(params(0.01, 1.0), one(0.0, 4.0, 0.0));
            RankLocalException e888 = assertThrows(RankLocalException.class, () -> small.timestep(0));
            assertTrue(e888.getMessage().contains("endrun 888"), e888.getMessage());
            assertTrue(!java.util.regex.Pattern.compile("\\d,\\d").matcher(e888.getMessage()).find(),
                    e888.getMessage());
        } finally {
            java.util.Locale.setDefault(saved);
        }
    }

    @Test
    void belowMinTimestepFails() throws Exception {
        Parameters params = params(0.01, 1.0);
        TimeStepper ts = newtonian(params, one(0.0, 4.0, 0.0));
        RankLocalException e = assertThrows(RankLocalException.class, () -> ts.timestep(0));
        assertTrue(e.getMessage().contains("MinSizeTimestep"), e.getMessage());
        assertThrows(RankLocalException.class, () -> ts.advanceAndFindTimesteps(0));
    }

    @Test
    void comovingKickUsesTable() throws Exception {
        double h = 0.100000001545942;
        Cosmology eds = new Cosmology(1.0, 0.0, h);
        Timeline tl = Timeline.create(true, 0.1, 1.0);
        DriftKickTables tables = DriftKickTables.create(eds, tl, GAMMA);
        Parameters params = params(0.01, 0.0);
        double[] a = {0.3, -0.2, 0.1};
        Particles p = one(a[0], a[1], a[2]);
        // A particle in the middle of the run, ending its step [s, 2s] now.
        int s = 1 << 16;
        p.tiBegStep()[0] = s;
        p.tiEndStep()[0] = 2 * s;
        Softening soft = Softening.create(params);
        soft.update(tl.time(2 * s), true);
        TimeStepper ts = new TimeStepper(params, tl, soft, eds, tables, p);

        ts.advanceAndFindTimesteps(2 * s);
        int newStep = p.tiEndStep()[0] - p.tiBegStep()[0];
        assertEquals(2 * s, p.tiBegStep()[0]);
        assertTrue(newStep > 0);
        double factor = tables.gravKickFactor(s + s / 2, 2 * s + newStep / 2);
        for (int k = 0; k < 3; k++) {
            assertEquals(a[k] * factor, p.vel()[k], 1e-12);
        }
    }

    @Test
    void nodeKickerReceivesParticleKick() throws Exception {
        Parameters params = params(0.125, 0.0).withOverride(Param.ErrTolIntAccuracy, "1000");
        Particles p = Particles.allocate(2, 0);
        p.setCounts(2, 0);
        for (int i = 0; i < 2; i++) {
            p.mass()[i] = 1.0;
            p.id()[i] = i + 1;
            p.type()[i] = 1;
            p.gravAccel()[3 * i] = 2.0;
            p.gravAccel()[3 * i + 1] = -1.0;
            p.gravAccel()[3 * i + 2] = 4.0;
        }
        int s = TIMEBASE / 8;
        // Particle 0 ends its step now; particle 1 is inactive.
        p.tiBegStep()[0] = 0;
        p.tiEndStep()[0] = s;
        p.tiBegStep()[1] = 0;
        p.tiEndStep()[1] = 2 * s;

        TimeStepper ts = newtonian(params, p);
        double[] got = new double[4];
        int[] calls = new int[1];
        ts.setNodeKicker((i, dvx, dvy, dvz) -> {
            calls[0]++;
            got[0] = i;
            got[1] = dvx;
            got[2] = dvy;
            got[3] = dvz;
        });
        ts.advanceAndFindTimesteps(s);

        // Combined kick from the middle of the old step to the middle of the new one.
        double dt = ((s + s / 2) - s / 2) * UNIT.timebaseInterval();
        assertEquals(1, calls[0]);
        assertEquals(0, (int) got[0]);
        assertEquals(2.0 * dt, got[1], 0.0);
        assertEquals(-1.0 * dt, got[2], 0.0);
        assertEquals(4.0 * dt, got[3], 0.0);
        assertEquals(2.0 * dt, p.vel()[0], 0.0);
        assertEquals(0.0, p.vel()[3]);
    }

    // ---- gas (timestep.c:254-325 and 448-497) ----

    /** {@link #params} with a gas softening of 1 (galaxy.param has 0, which gives ti_step 0). */
    private static Parameters gasParams(double maxStep, double minStep) throws Exception {
        return params(maxStep, minStep)
                .withOverride(Param.SofteningGas, "1.0")
                .withOverride(Param.SofteningGasMaxPhys, "1.0");
    }

    /**
     * One gas particle (type 0, index 0, gasCount 1) at rest with gravity {@code g}, hydro
     * acceleration {@code h}, {@code Hsml = 1} and {@code MaxSignalVel = 0} (no Courant limit).
     */
    private static Particles gas(double[] g, double[] h) {
        Particles p = Particles.allocate(1, 1);
        p.setCounts(1, 1);
        p.mass()[0] = 1.0;
        p.id()[0] = 1;
        p.type()[0] = 0;
        for (int k = 0; k < 3; k++) {
            p.gravAccel()[k] = g[k];
            p.hydroAccel()[k] = h[k];
        }
        p.hsml()[0] = 1.0;
        p.maxSignalVel()[0] = 0.0;
        p.density()[0] = 1.0;
        p.entropy()[0] = 1.0;
        return p;
    }

    @Test
    void courantLimitsTheStep() throws Exception {
        Parameters params = gasParams(1.0, 0.0); // CourantFac 0.15
        Particles p = gas(new double[] {0.0, 1e-6, 0.0}, new double[3]);
        p.hsml()[0] = 0.01;
        p.maxSignalVel()[0] = 10.0;
        TimeStepper ts = newtonian(params, p);

        double dtGrav = Math.sqrt(2 * 0.025 * 1.0 / 1e-6);
        double dtCourant = 2 * 0.15 * 0.01 / 10.0;
        assertTrue(dtCourant < dtGrav);
        int expected = (int) (dtCourant / UNIT.timebaseInterval());
        assertEquals(expected, ts.timestep(0));

        ts.advanceAndFindTimesteps(0);
        assertEquals(Integer.highestOneBit(expected), p.tiEndStep()[0]);
    }

    @Test
    void zeroMaxSignalVelDoesNotLimitOrThrow() throws Exception {
        Parameters params = gasParams(1.0, 0.0);
        Particles p = gas(new double[] {0.0, 4.0, 0.0}, new double[3]);
        TimeStepper ts = newtonian(params, p);

        // Hsml / 0 is +Inf: the Courant limit never wins; the gravity criterion alone decides.
        int expected = (int) (Math.sqrt(2 * 0.025 * 1.0 / 4.0) / UNIT.timebaseInterval());
        assertEquals(expected, ts.timestep(0));
        // Hsml = 0 as well gives 0/0 = NaN, which C's "if (dt_courant < dt)" also ignores.
        p.hsml()[0] = 0.0;
        assertEquals(expected, ts.timestep(0));
        ts.advanceAndFindTimesteps(0);
        assertEquals(Integer.highestOneBit(expected), p.tiEndStep()[0]);
    }

    @Test
    void hydroAccelEntersTheGravityCriterion() throws Exception {
        Parameters params = gasParams(1.0, 0.0);
        Particles p = gas(new double[] {0.0, 4.0, 0.0}, new double[] {0.0, -1.0, 3.0});
        TimeStepper ts = newtonian(params, p);

        // |g + h| = |(0, 3, 3)| = sqrt(18), not |g| = 4
        double ac = Math.sqrt(18.0);
        int expected = (int) (Math.sqrt(2 * 0.025 * 1.0 / ac) / UNIT.timebaseInterval());
        assertNotEquals((int) (Math.sqrt(2 * 0.025 * 1.0 / 4.0) / UNIT.timebaseInterval()), expected);
        assertEquals(expected, ts.timestep(0));
    }

    /**
     * A gas particle ending its step [0, s] at s, s = TIMEBASE/8, step capped at s: the kick is
     * dt = s * 2^-28 = 1/8 and the second half kick dt2 = 1/16, both exact.
     */
    private static Particles gasEndingFirstEighth(TimeStepper[] ts, double[] v0, double[] g, double[] h)
            throws Exception {
        Parameters params = gasParams(0.125, 0.0).withOverride(Param.ErrTolIntAccuracy, "1000");
        Particles p = gas(g, h);
        for (int k = 0; k < 3; k++) {
            p.vel()[k] = v0[k];
        }
        int s = TIMEBASE / 8;
        p.tiBegStep()[0] = 0;
        p.tiEndStep()[0] = s;
        ts[0] = newtonian(params, p);
        return p;
    }

    @Test
    void kickAddsHydroWithASeparateIncrement() throws Exception {
        double[] v0 = {0.1, 0.1, -0.1};
        double[] g = {1.6, 0.8, -1.6};
        double[] h = {2.4, 1.6, -2.4};
        TimeStepper[] ts = new TimeStepper[1];
        Particles p = gasEndingFirstEighth(ts, v0, g, h);
        ts[0].advanceAndFindTimesteps(TIMEBASE / 8);

        double dt = 0.125;
        assertEquals(TIMEBASE / 8 * 2, p.tiEndStep()[0]);
        for (int k = 0; k < 3; k++) {
            double expected = v0[k];
            expected += g[k] * dt;
            expected += h[k] * dt;
            assertEquals(expected, p.vel()[k], 0.0);
        }
        // the single-increment form rounds differently on component 0 (0.6 vs 0.6000000000000001)
        assertNotEquals(v0[0] + (g[0] * dt + h[0] * dt), p.vel()[0]);
    }

    @Test
    void nodeKickerSeesGravityPlusHydro() throws Exception {
        double[] g = {2.0, -1.0, 4.0};
        double[] h = {0.5, 3.0, -8.0};
        TimeStepper[] ts = new TimeStepper[1];
        gasEndingFirstEighth(ts, new double[3], g, h);
        double[] got = new double[3];
        int[] calls = new int[1];
        ts[0].setNodeKicker((i, dvx, dvy, dvz) -> {
            calls[0]++;
            got[0] = dvx;
            got[1] = dvy;
            got[2] = dvz;
        });
        ts[0].advanceAndFindTimesteps(TIMEBASE / 8);

        double dt = 0.125;
        assertEquals(1, calls[0]);
        for (int k = 0; k < 3; k++) {
            double dv = g[k] * dt;
            dv += h[k] * dt;
            assertEquals(dv, got[k], 0.0);
        }
    }

    @Test
    void velPredIsVelMinusSecondHalfKicks() throws Exception {
        double[] v0 = {0.1, -0.3, 0.7};
        double[] g = {1.6, -0.2, 3.0};
        double[] h = {0.9, 0.9, -5.0};
        TimeStepper[] ts = new TimeStepper[1];
        Particles p = gasEndingFirstEighth(ts, v0, g, h);
        ts[0].advanceAndFindTimesteps(TIMEBASE / 8);

        double dt2 = 0.0625; // (tend - old Ti_endstep) * interval = (s + s/2 - s) * 2^-28
        for (int k = 0; k < 3; k++) {
            assertEquals(p.vel()[k] - dt2 * g[k] - dt2 * h[k], p.velPred()[k], 0.0);
        }
        // grouping both half kicks first rounds differently on component 0
        assertNotEquals(p.vel()[0] - (dt2 * g[0] + dt2 * h[0]), p.velPred()[0]);
    }

    @Test
    void oddOldStepMidpointIsTruncated() throws Exception {
        // Old step [s - 1, 2s]: (Ti_begstep + Ti_endstep) / 2 = (3s - 1) / 2 = 3s/2 - 1 (integer),
        // new step s (cap 1/8), tend = 2s + s/2: dt = (s + 1) * 2^-28, not (s + 0.5) * 2^-28.
        Parameters params = gasParams(0.125, 0.0).withOverride(Param.ErrTolIntAccuracy, "1000");
        double[] g = {1.0, 0.0, 0.0};
        Particles p = gas(g, new double[] {0.0, 1.0, 0.0});
        p.dtEntropy()[0] = 1.0;
        int s = TIMEBASE / 8;
        p.tiBegStep()[0] = s - 1;
        p.tiEndStep()[0] = 2 * s;
        newtonian(params, p).advanceAndFindTimesteps(2 * s);

        double interval = UNIT.timebaseInterval();
        double dt = (s + 1) * interval;
        assertEquals(3 * s, p.tiEndStep()[0]);
        assertEquals(1.0 * dt, p.vel()[0], 0.0);
        assertEquals(1.0 * dt, p.vel()[1], 0.0);
        assertEquals(1.0 + 1.0 * dt, p.entropy()[0], 0.0);
    }

    @Test
    void entropyIsAdvancedByDtEntropyTimesDtEntr() throws Exception {
        TimeStepper[] ts = new TimeStepper[1];
        Particles p = gasEndingFirstEighth(ts, new double[3], new double[3], new double[3]);
        p.entropy()[0] = 3.0;
        p.dtEntropy()[0] = -2.0;
        ts[0].advanceAndFindTimesteps(TIMEBASE / 8);
        // -2 * 1/8 = -0.25 > -1.5: Entropy += DtEntropy * dt_entr; the next-half-step limit
        // (2.75 - 2 * 1/16 < 1.375) does not trigger.
        assertEquals(3.0 + -2.0 * 0.125, p.entropy()[0], 0.0);
        assertEquals(-2.0, p.dtEntropy()[0], 0.0);
    }

    @Test
    void entropyHalvesWhenTheUpdateWouldGoBelowHalf() throws Exception {
        TimeStepper[] ts = new TimeStepper[1];
        Particles p = gasEndingFirstEighth(ts, new double[3], new double[3], new double[3]);
        p.entropy()[0] = 3.0;
        p.dtEntropy()[0] = -16.0; // -16 * 1/8 = -2 <= -0.5 * 3: halve instead of 3 - 2 = 1
        ts[0].advanceAndFindTimesteps(TIMEBASE / 8);
        assertEquals(1.5, p.entropy()[0], 0.0);
    }

    @Test
    void minEgySpecFloorSetsEntropyAndZeroesDtEntropy() throws Exception {
        Parameters params = gasParams(0.125, 0.0).withOverride(Param.ErrTolIntAccuracy, "1000")
                .withOverride(Param.MinGasTemp, "100.0");
        double minEgySpec = Units.from(params).minEgySpec();
        assertTrue(minEgySpec > 0);
        Particles p = gas(new double[3], new double[3]);
        p.density()[0] = 2.5;
        p.entropy()[0] = 1e-30;
        p.dtEntropy()[0] = 1e-30;
        int s = TIMEBASE / 8;
        p.tiBegStep()[0] = 0;
        p.tiEndStep()[0] = s;
        newtonian(params, p).advanceAndFindTimesteps(s);

        // a3inv = 1 (Newtonian)
        double minentropy = minEgySpec * GAMMA_MINUS1 / Math.pow(2.5 * 1.0, GAMMA_MINUS1);
        assertTrue(1e-30 + 1e-30 * 0.125 < minentropy);
        assertEquals(minentropy, p.entropy()[0], 0.0);
        assertEquals(0.0, p.dtEntropy()[0], 0.0);

        // MinGasTemp 0 (galaxy.param): no floor
        TimeStepper[] ts = new TimeStepper[1];
        Particles q = gasEndingFirstEighth(ts, new double[3], new double[3], new double[3]);
        q.entropy()[0] = 1e-30;
        q.dtEntropy()[0] = 1e-30;
        ts[0].advanceAndFindTimesteps(s);
        assertEquals(1e-30 + 1e-30 * 0.125, q.entropy()[0], 0.0);
        assertEquals(1e-30, q.dtEntropy()[0], 0.0);
    }

    @Test
    void dtEntropyIsLimitedForTheNextHalfStep() throws Exception {
        // Old step [T-6, T-3] ends now; the step wants to grow (cap 0.01), which SYNCHRONIZATION
        // refuses (3 % 2^21 != 0): ti_step = 3, odd. tstart = (2T-9)/2 = T-5, tend = T-3 + 3/2 = T-2.
        // dt_entr = 3 * 2^-28 for the update, then ti_step / 2 * interval = 1 * 2^-28 (not 1.5).
        Parameters params = gasParams(0.01, 0.0).withOverride(Param.ErrTolIntAccuracy, "1000");
        Particles p = gas(new double[3], new double[3]);
        double interval = UNIT.timebaseInterval();
        p.entropy()[0] = 1.0;
        p.dtEntropy()[0] = -0.3 / interval;
        p.tiBegStep()[0] = TIMEBASE - 6;
        p.tiEndStep()[0] = TIMEBASE - 3;
        newtonian(params, p).advanceAndFindTimesteps(TIMEBASE - 3);

        assertEquals(TIMEBASE, p.tiEndStep()[0]);
        // -0.3/i * 3i <= -0.5: halved to 0.5; then 0.5 - 0.3 < 0.25: limited over dt_entr = 1 * i.
        // (Here the step does not grow, so the limit needs the halving first; when the step grows
        // it fires without it: see dtEntropyIsLimitedWhenTheStepGrows.)
        assertEquals(0.5, p.entropy()[0], 0.0);
        double dtEntr = 3 / 2 * interval;
        assertEquals(-0.5 * 0.5 / dtEntr, p.dtEntropy()[0], 0.0);
        assertNotEquals(-0.5 * 0.5 / (1.5 * interval), p.dtEntropy()[0]);
    }

    @Test
    void lastStepHasNoDivisionByZero() throws Exception {
        Parameters params = gasParams(0.125, 0.0).withOverride(Param.ErrTolIntAccuracy, "1000");
        Particles p = Particles.allocate(2, 2);
        p.setCounts(2, 2);
        int s = TIMEBASE / 8;
        double[] entropy = {1.0, 0.0};
        double[] dtEntropy = {-1.0, 0.0};
        for (int i = 0; i < 2; i++) {
            p.mass()[i] = 1.0;
            p.id()[i] = i + 1;
            p.hsml()[i] = 1.0;
            p.density()[i] = 1.0;
            p.gravAccel()[3 * i] = 1.0;
            p.hydroAccel()[3 * i + 1] = 2.0;
            p.entropy()[i] = entropy[i];
            p.dtEntropy()[i] = dtEntropy[i];
            p.tiBegStep()[i] = TIMEBASE - s;
            p.tiEndStep()[i] = TIMEBASE;
        }
        newtonian(params, p).advanceAndFindTimesteps(TIMEBASE);

        for (int i = 0; i < 2; i++) {
            assertEquals(TIMEBASE, p.tiEndStep()[i]);
            assertTrue(Double.isFinite(p.entropy()[i]), "entropy " + p.entropy()[i]);
            assertTrue(Double.isFinite(p.dtEntropy()[i]), "dtEntropy " + p.dtEntropy()[i]);
            for (int k = 0; k < 3; k++) {
                assertTrue(Double.isFinite(p.vel()[3 * i + k]));
                assertTrue(Double.isFinite(p.velPred()[3 * i + k]));
            }
        }
        // only the closing half kick: dt = s/2 * 2^-28 = 1/16
        assertEquals(1.0 - 1.0 / 16, p.entropy()[0], 0.0);
        assertEquals(-1.0, p.dtEntropy()[0], 0.0);
        assertEquals(1.0 / 16, p.vel()[0], 0.0);
        assertEquals(2.0 / 16, p.vel()[1], 0.0);
        // dt2 = 0: VelPred = Vel
        assertEquals(p.vel()[0], p.velPred()[0], 0.0);
    }

    @Test
    void gasFreeKickIsByteIdentical() throws Exception {
        // A gas particle next to a halo particle: the halo particle gets the gravity-only kick and
        // the gas arrays (sized for one particle) are never indexed with it.
        Parameters params = gasParams(0.125, 0.0).withOverride(Param.ErrTolIntAccuracy, "1000");
        Particles p = Particles.allocate(2, 1);
        p.setCounts(2, 1);
        int s = TIMEBASE / 8;
        for (int i = 0; i < 2; i++) {
            p.mass()[i] = 1.0;
            p.id()[i] = i + 1;
            p.type()[i] = (byte) i;
            p.vel()[3 * i] = 0.1;
            p.gravAccel()[3 * i] = 1.6;
            p.tiBegStep()[i] = 0;
            p.tiEndStep()[i] = s;
        }
        p.hsml()[0] = 1.0;
        p.hydroAccel()[0] = 2.4;
        TimeStepper ts = newtonian(params, p);
        double[][] got = new double[2][];
        ts.setNodeKicker((i, dvx, dvy, dvz) -> got[i] = new double[] {dvx, dvy, dvz});
        ts.advanceAndFindTimesteps(s);

        assertEquals(0.1 + 1.6 * 0.125, p.vel()[3], 0.0);
        assertEquals(1.6 * 0.125, got[1][0], 0.0);
        assertEquals(0.1 + 1.6 * 0.125 + 2.4 * 0.125, p.vel()[0], 0.0);
    }

    @Test
    void comovingGasUsesHydroFactorsAndTables() throws Exception {
        double h = 0.100000001545942;
        Cosmology eds = new Cosmology(1.0, 0.0, h);
        Timeline tl = Timeline.create(true, 0.1, 1.0);
        DriftKickTables tables = DriftKickTables.create(eds, tl, GAMMA);
        Parameters params = gasParams(0.01, 0.0);
        double[] g = {0.3, -0.2, 0.1};
        double[] ha = {-0.7, 0.5, 0.25};
        Particles p = gas(g, ha);
        p.hsml()[0] = 1e-2;
        p.maxSignalVel()[0] = 50.0;
        p.density()[0] = 3.0;
        p.entropy()[0] = 2.0;
        p.dtEntropy()[0] = 0.5;
        int s = 1 << 16;
        p.tiBegStep()[0] = s;
        p.tiEndStep()[0] = 2 * s;
        Softening soft = Softening.create(params);
        soft.update(tl.time(2 * s), true);
        TimeStepper ts = new TimeStepper(params, tl, soft, eds, tables, p);

        ts.advanceAndFindTimesteps(2 * s);

        // get_timestep with the comoving factors of this call
        double a = tl.time(2 * s);
        double fac1 = 1 / (a * a);
        double fac2 = 1 / Math.pow(a, 3 * GAMMA - 2);
        double fac3 = Math.pow(a, 3 * (1 - GAMMA) / 2.0);
        double ax = fac1 * g[0];
        double ay = fac1 * g[1];
        double az = fac1 * g[2];
        ax += fac2 * ha[0];
        ay += fac2 * ha[1];
        az += fac2 * ha[2];
        double ac = Math.sqrt(ax * ax + ay * ay + az * az);
        double dt = Math.sqrt(2 * 0.025 * a * soft.table(0) / ac);
        double dtCourant = 2 * 0.15 * a * 1e-2 / (fac3 * 50.0);
        assertTrue(dtCourant < dt);
        dt = dtCourant * eds.hubbleA(a);
        assertTrue(dt < 0.01);
        int expected = (int) (dt / tl.timebaseInterval());
        assertEquals(expected, ts.timestep(0));

        int newStep = Integer.highestOneBit(expected);
        assertEquals(2 * s, p.tiBegStep()[0]);
        assertEquals(2 * s + newStep, p.tiEndStep()[0]);
        int tstart = s + s / 2;
        int tend = 2 * s + newStep / 2;
        double gk = tables.gravKickFactor(tstart, tend);
        double hk = tables.hydroKickFactor(tstart, tend);
        double gk2 = tables.gravKickFactor(2 * s, tend);
        double hk2 = tables.hydroKickFactor(2 * s, tend);
        assertNotEquals(gk, hk);
        for (int k = 0; k < 3; k++) {
            double v = 0.0;
            v += g[k] * gk;
            v += ha[k] * hk;
            assertEquals(v, p.vel()[k], 0.0);
            assertEquals(v - gk2 * g[k] - hk2 * ha[k], p.velPred()[k], 0.0);
        }
        double dtEntr = (tend - tstart) * tl.timebaseInterval();
        assertEquals(2.0 + 0.5 * dtEntr, p.entropy()[0], 0.0);
    }

    @Test
    void dtEntropyIsLimitedWhenTheStepGrows() throws Exception {
        // Old step [s, 2s] at Ti = 2s, s = TIMEBASE/8, cap 1/4: the step doubles to 2s
        // (SYNCHRONIZATION allows it: (TIMEBASE - 2s) % 2s == 0). tstart = 3s/2, tend = 3s:
        // dt_entr = 1.5s * 2^-28 = 3/16 for the update, then ti_step / 2 * interval = s * 2^-28 = 1/8.
        Parameters params = gasParams(0.25, 0.0).withOverride(Param.ErrTolIntAccuracy, "1000");
        Particles p = gas(new double[3], new double[3]);
        int s = TIMEBASE / 8;
        p.entropy()[0] = 1.0;
        p.dtEntropy()[0] = -2.4; // -0.3 / (1/8)
        p.tiBegStep()[0] = s;
        p.tiEndStep()[0] = 2 * s;
        newtonian(params, p).advanceAndFindTimesteps(2 * s);

        assertEquals(4 * s, p.tiEndStep()[0]);
        double dtEntr1 = 0.1875;
        double dtEntr2 = 0.125;
        // -2.4 * 3/16 = -0.45 > -0.5: no halving
        assertTrue(-2.4 * dtEntr1 > -0.5 * 1.0);
        double e = 1.0 + -2.4 * dtEntr1; // 0.55
        assertEquals(e, p.entropy()[0], 0.0);
        // 0.55 - 0.3 = 0.25 < 0.275: DtEntropy = -0.5 * Entropy / dt_entr = -2.2
        assertTrue(e + -2.4 * dtEntr2 < 0.5 * e);
        assertEquals(-0.5 * e / dtEntr2, p.dtEntropy()[0], 0.0);
    }

    /** A comoving gas particle ending its step [s, 2s] at 2s, s = 2^16, in the EdS run [0.1, 1]. */
    private static final class Comoving {
        final Cosmology eds = new Cosmology(1.0, 0.0, 0.100000001545942);
        final Timeline tl = Timeline.create(true, 0.1, 1.0);
        final DriftKickTables tables = DriftKickTables.create(eds, tl, GAMMA);
        final int s = 1 << 16;
        final double a = tl.time(2 * s);
        final Particles p;
        final Softening soft;
        final TimeStepper ts;

        Comoving(Parameters params, double[] g, double[] h) {
            p = gas(g, h);
            p.tiBegStep()[0] = s;
            p.tiEndStep()[0] = 2 * s;
            soft = Softening.create(params);
            soft.update(a, true);
            ts = new TimeStepper(params, tl, soft, eds, tables, p);
        }
    }

    @Test
    void comovingAccelerationCriterionUsesFac1AndFac2() throws Exception {
        double[] g = {0.3, -0.2, 0.1};
        double[] ha = {-0.07, 0.05, 0.025};
        Comoving cm = new Comoving(gasParams(0.5, 0.0), g, ha); // MaxSignalVel 0: no Courant limit
        cm.ts.advanceAndFindTimesteps(2 * cm.s);

        double a = cm.a;
        double fac1 = 1 / (a * a);
        double fac2 = 1 / Math.pow(a, 3 * GAMMA - 2);
        double ax = fac1 * g[0];
        double ay = fac1 * g[1];
        double az = fac1 * g[2];
        ax += fac2 * ha[0];
        ay += fac2 * ha[1];
        az += fac2 * ha[2];
        double ac = Math.sqrt(ax * ax + ay * ay + az * az);
        double dt = Math.sqrt(2 * 0.025 * a * cm.soft.table(0) / ac);
        dt *= cm.eds.hubbleA(a);
        assertTrue(dt < 0.5); // neither MaxSizeTimestep nor dt_displacement (all at rest: +Inf) caps it
        int expected = (int) (dt / cm.tl.timebaseInterval());
        assertEquals(expected, cm.ts.timestep(0));
        // (the kick keeps the old step s: SYNCHRONIZATION refuses to grow to a misaligned 2^21)
        assertEquals(3 * cm.s, cm.p.tiEndStep()[0]);
    }

    @Test
    void comovingEntropyFloorUsesPhysicalDensity() throws Exception {
        Parameters params = gasParams(0.01, 0.0).withOverride(Param.MinGasTemp, "100.0");
        double minEgySpec = Units.from(params).minEgySpec();
        Comoving cm = new Comoving(params, new double[] {0.3, -0.2, 0.1}, new double[3]);
        cm.p.density()[0] = 3.0;
        cm.p.entropy()[0] = 1e-30;
        cm.p.dtEntropy()[0] = 1e-30;
        cm.ts.advanceAndFindTimesteps(2 * cm.s);

        double a3inv = 1 / (cm.a * cm.a * cm.a);
        double minentropy = minEgySpec * GAMMA_MINUS1 / Math.pow(3.0 * a3inv, GAMMA_MINUS1);
        assertNotEquals(minEgySpec * GAMMA_MINUS1 / Math.pow(3.0, GAMMA_MINUS1), minentropy);
        assertEquals(minentropy, cm.p.entropy()[0], 0.0);
        assertEquals(0.0, cm.p.dtEntropy()[0], 0.0);
    }

    // ---- TreePM: the PM terms (timestep.c:62-80, 346-380, 442, 612-635) ----

    /** {@code asmth} that never undercuts {@code dmean}. */
    private static final DoubleSupplier BIG_ASMTH = () -> 1e30;

    /** The mean interparticle separation of type 1 for particle mass 1 in the EdS test cosmology. */
    private static double dmean(Parameters params, Cosmology cosmo) {
        double g = Units.from(params).g();
        double hubble = cosmo.hubble();
        double rhoCrit = 3 * hubble * hubble / (8 * Math.PI * g);
        return Math.pow(1.0 / ((cosmo.omega0() - params.getDouble(Param.OmegaBaryon)) * rhoCrit), 1.0 / 3);
    }

    /** Newtonian PM step state {@code [0, step]}. */
    private static PmSteps newtonianPm(int step) {
        PmSteps pm = new PmSteps(UNIT, null);
        pm.advance(0, step * UNIT.timebaseInterval());
        assertEquals(0, pm.begStep());
        assertEquals(step, pm.endStep());
        return pm;
    }

    /** Two halo particles with zero short-range acceleration and the given {@code GravPM} (and no velocity). */
    private static Particles twoWithPm(double[] pm0, double[] pm1) {
        Particles p = Particles.allocate(2, 0);
        p.setCounts(2, 0);
        for (int i = 0; i < 2; i++) {
            p.mass()[i] = 1.0;
            p.id()[i] = i + 1;
            p.type()[i] = 1;
            System.arraycopy(i == 0 ? pm0 : pm1, 0, p.gravPM(), 3 * i, 3);
        }
        return p;
    }

    @Test
    void criterionIncludesGravPm() throws Exception {
        Parameters params = params(0.01, 0.0);
        Particles p = one(0.0, 0.0, 0.0);
        p.gravPM()[1] = 4.0e4;
        TimeStepper ts = newtonian(params, p);
        int without = ts.timestep(0);
        assertEquals((int) (0.01 / UNIT.timebaseInterval()), without); // ac = 1e-30: capped at MaxSizeTimestep

        ts.setPm(newtonianPm(1 << 20), BIG_ASMTH, () -> { });
        double ay = 0.0;
        ay += 1.0 * 4.0e4; // fac1 = 1 (Newtonian)
        double dt = Math.sqrt(2 * 0.025 * 1.0 / Math.sqrt(ay * ay));
        assertTrue(dt < 0.01);
        assertEquals((int) (dt / UNIT.timebaseInterval()), ts.timestep(0));
    }

    /** Comoving EdS stepper at {@code tiCurrent = 2s} with one particle of velocity {@code v} (and no acceleration). */
    private static final class ComovingPm {
        final Cosmology eds = new Cosmology(1.0, 0.0, 0.100000001545942);
        final Timeline tl = Timeline.create(true, 0.1, 1.0);
        final DriftKickTables tables = DriftKickTables.create(eds, tl, GAMMA);
        final int s = 1 << 16;
        final double a = tl.time(2 * s);
        final Parameters params;
        final Particles p;
        final TimeStepper ts;

        ComovingPm(Parameters params, double vx) {
            this.params = params;
            p = one(0.0, 0.0, 0.0);
            p.vel()[0] = vx;
            p.tiBegStep()[0] = s;
            p.tiEndStep()[0] = 2 * s;
            Softening soft = Softening.create(params);
            soft.update(a, true);
            ts = new TimeStepper(params, tl, soft, eds, tables, p);
        }

        double hfac() {
            return eds.hubbleA(a) * a * a;
        }
    }

    @Test
    void displacementCapUsesAsmthWhenSmaller() throws Exception {
        Parameters params = params(0.5, 0.0).withOverride(Param.ErrTolIntAccuracy, "1000");
        double vx = 30.0;
        Cosmology eds = new Cosmology(1.0, 0.0, 0.100000001545942);
        double dmean = dmean(params, eds);

        // No PM: dt_displacement from dmean.
        ComovingPm plain = new ComovingPm(params, vx);
        plain.ts.advanceAndFindTimesteps(2 * plain.s);
        double hfac = plain.hfac();
        double dtMean = 0.2 * hfac * dmean / Math.sqrt(vx * vx);
        assertTrue(dtMean < 0.5);
        int mean = (int) (dtMean / plain.tl.timebaseInterval());
        assertEquals(mean, plain.ts.timestep(0));

        // PM with asmth below dmean: the formula with asmth.
        double asmth = 0.25 * dmean;
        ComovingPm small = new ComovingPm(params, vx);
        small.ts.setPm(new PmSteps(small.tl, small.tables), () -> asmth, () -> { });
        small.ts.advanceAndFindTimesteps(2 * small.s);
        double dtSmall = 0.2 * hfac * asmth / Math.sqrt(vx * vx);
        int expected = (int) (dtSmall / small.tl.timebaseInterval());
        assertTrue(expected < mean);
        assertEquals(expected, small.ts.timestep(0));

        // PM with asmth above dmean: the same as without PM.
        ComovingPm large = new ComovingPm(params, vx);
        double bigAsmth = 4 * dmean;
        large.ts.setPm(new PmSteps(large.tl, large.tables), () -> bigAsmth, () -> { });
        large.ts.advanceAndFindTimesteps(2 * large.s);
        assertEquals(mean, large.ts.timestep(0));
    }

    @Test
    void forcesDecompositionBeforeTheKickLoop() throws Exception {
        Parameters params = params(0.125, 0.0).withOverride(Param.ErrTolIntAccuracy, "1000");
        int step = 1 << 25;
        Particles p = twoWithPm(new double[] {1, 0, 0}, new double[] {0, 1, 0});
        for (int i = 0; i < 2; i++) {
            p.tiBegStep()[i] = 0;
            p.tiEndStep()[i] = step;
        }
        TimeStepper ts = newtonian(params, p);
        List<String> events = new ArrayList<>();
        ts.setPm(newtonianPm(step), BIG_ASMTH, () -> events.add("decomposition"));
        ts.setNodeKicker((i, dvx, dvy, dvz) -> events.add("kick" + i));
        ts.advanceAndFindTimesteps(step);
        assertEquals(List.of("decomposition", "kick0", "kick1"), events);
    }

    @Test
    void longRangeKickAddsGravPmTimesFactor() throws Exception {
        Parameters params = params(0.125, 0.0).withOverride(Param.ErrTolIntAccuracy, "1000");
        int step = 1 << 25;
        double[] pm0 = {3.0, -2.0, 0.5};
        double[] pm1 = {-1.0, 0.25, 7.0};
        Particles p = twoWithPm(pm0, pm1);
        p.tiBegStep()[0] = 0;
        p.tiEndStep()[0] = step;
        p.tiBegStep()[1] = 0; // particle 1 is inactive at `step`, but gets the long-range kick all the same
        p.tiEndStep()[1] = 2 * step;
        TimeStepper ts = newtonian(params, p);
        PmSteps pm = newtonianPm(step);
        ts.setPm(pm, BIG_ASMTH, () -> { });
        ts.advanceAndFindTimesteps(step);

        // dt_displacement = MaxSizeTimestep = 2^-3: the PM step stays at `step`, tstart = step/2, tend = 3 step/2
        assertEquals(step, pm.begStep());
        assertEquals(2 * step, pm.endStep());
        double dt = ((step + step / 2) - step / 2) * UNIT.timebaseInterval();
        for (int k = 0; k < 3; k++) {
            assertEquals(pm0[k] * dt, p.vel()[k], Math.ulp(pm0[k] * dt));
            assertEquals(pm1[k] * dt, p.vel()[3 + k], Math.ulp(pm1[k] * dt));
        }
    }

    @Test
    void longRangeKickComovingUsesKickTable() throws Exception {
        Parameters params = params(0.01, 0.0).withOverride(Param.ErrTolIntAccuracy, "1000");
        ComovingPm cm = new ComovingPm(params, 0.0);
        double[] pmAcc = {0.3, -0.2, 0.1};
        System.arraycopy(pmAcc, 0, cm.p.gravPM(), 0, 3);
        // PM step [0, step] with step the largest power of two not above MaxSizeTimestep / Timebase_interval
        PmSteps pm = new PmSteps(cm.tl, cm.tables);
        int step = Integer.highestOneBit((int) (0.01 / cm.tl.timebaseInterval()));
        pm.advance(0, 0.01);
        assertEquals(step, pm.endStep());
        cm.p.tiBegStep()[0] = step / 2;
        cm.p.tiEndStep()[0] = step;
        cm.ts.setPm(pm, BIG_ASMTH, () -> { });
        // soften at this time as well: the particle step is capped by MaxSizeTimestep anyway
        cm.ts.advanceAndFindTimesteps(step);

        // dt_displacement = MaxSizeTimestep (v = 0): the PM step stays, tstart = step/2, tend = 3 step/2
        assertEquals(2 * step, pm.endStep());
        double factor = cm.tables.gravKickFactor(step / 2, step + step / 2);
        for (int k = 0; k < 3; k++) {
            assertEquals(pmAcc[k] * factor, cm.p.vel()[k], Math.ulp(pmAcc[k] * factor));
        }
    }

    @Test
    void noLongRangeKickOffPmStep() throws Exception {
        Parameters params = params(0.125, 0.0).withOverride(Param.ErrTolIntAccuracy, "1000");
        int step = 1 << 25;
        int half = step / 2;
        Particles p = one(1.0, 0.0, 0.0);
        p.gravPM()[0] = 5.0;
        p.gravPM()[1] = -3.0;
        p.tiBegStep()[0] = 0;
        p.tiEndStep()[0] = half;
        TimeStepper ts = newtonian(params, p);
        PmSteps pm = newtonianPm(step);
        int[] decompositions = {0};
        ts.setPm(pm, BIG_ASMTH, () -> decompositions[0]++);
        ts.advanceAndFindTimesteps(half);

        assertEquals(0, decompositions[0]);
        assertEquals(0, pm.begStep());
        assertEquals(step, pm.endStep());
        // short-range kick only: tstart = half/2, tend = half + half/2 (the step stays at `half`)
        double dt = ((half + half / 2) - half / 2) * UNIT.timebaseInterval();
        assertEquals(1.0 * dt, p.vel()[0], 0.0);
        assertEquals(0.0, p.vel()[1], 0.0);
        assertEquals(0.0, p.vel()[2], 0.0);
    }

    @Test
    void lastStepKicksHalfPmStepAndHasNoNextStep() throws Exception {
        Parameters params = params(0.125, 0.0).withOverride(Param.ErrTolIntAccuracy, "1000");
        int step = 1 << 25;
        Particles p = one(1.0, 0.0, 0.0);
        p.gravPM()[0] = 2.0;
        p.gravPM()[1] = -4.0;
        p.tiBegStep()[0] = TIMEBASE - step;
        p.tiEndStep()[0] = TIMEBASE;
        TimeStepper ts = newtonian(params, p);
        PmSteps pm = newtonianPm(TIMEBASE); // the last PM step [0, TIMEBASE]
        ts.setPm(pm, BIG_ASMTH, () -> { });
        ts.advanceAndFindTimesteps(TIMEBASE);

        // no next PM step ...
        assertEquals(TIMEBASE, pm.begStep());
        assertEquals(TIMEBASE, pm.endStep());
        assertEquals(TIMEBASE, p.tiBegStep()[0]);
        assertEquals(TIMEBASE, p.tiEndStep()[0]);
        // ... but the closing half kick of the old PM step: tstart = TIMEBASE/2, tend = TIMEBASE
        double dtShort = ((TIMEBASE) - (TIMEBASE - step / 2)) * UNIT.timebaseInterval();
        double dtPm = (TIMEBASE - TIMEBASE / 2) * UNIT.timebaseInterval();
        double vx = 0.0;
        vx += 1.0 * dtShort;
        vx += 2.0 * dtPm;
        assertEquals(vx, p.vel()[0], 0.0);
        assertEquals(-4.0 * dtPm, p.vel()[1], 0.0);
        for (int k = 0; k < 3; k++) {
            assertTrue(Double.isFinite(p.vel()[k]));
        }
    }

    @Test
    void singleProcessOverloadTreatsAPmStepAsAFullStep() throws Exception {
        Parameters params = params(0.01, 0.0).withOverride(Param.ErrTolIntAccuracy, "1000");
        Cosmology eds = new Cosmology(1.0, 0.0, 0.100000001545942);
        Timeline tl = Timeline.create(true, 0.1, 1.0);
        DriftKickTables tables = DriftKickTables.create(eds, tl, GAMMA);
        Particles q = Particles.allocate(2, 0);
        q.setCounts(2, 0);
        for (int i = 0; i < 2; i++) {
            q.mass()[i] = 1.0;
            q.id()[i] = i + 1;
            q.type()[i] = 1;
        }
        Softening soft = Softening.create(params);
        soft.update(tl.time(0), true);
        TimeStepper ts = new TimeStepper(params, tl, soft, eds, tables, q);
        PmSteps pm = new PmSteps(tl, tables);
        ts.setPm(pm, BIG_ASMTH, () -> { });
        ts.advanceAndFindTimesteps(0, true); // first step: dt_displacement = MaxSizeTimestep (v = 0)
        int p1 = pm.endStep();
        assertEquals(Integer.highestOneBit((int) (0.01 / tl.timebaseInterval())), p1);

        // Second call at the PM step end, with particle 1 inactive and both particles now moving:
        // a PM step is a full step, so dt_displacement is recomputed from the new velocities.
        q.tiBegStep()[0] = 0;
        q.tiEndStep()[0] = p1;
        q.tiBegStep()[1] = 0;
        q.tiEndStep()[1] = 2 * p1;
        double a = tl.time(p1);
        double hfac = eds.hubbleA(a) * a * a;
        double v = 0.2 * hfac * dmean(params, eds) / (0.01 / 16);
        q.vel()[0] = v;
        q.vel()[3] = v;
        soft.update(a, true);
        ts.advanceAndFindTimesteps(p1);

        double dtDisp = 0.2 * hfac * dmean(params, eds) / Math.sqrt((v * v + v * v) / 2);
        int expected = TIMEBASE;
        while (expected > dtDisp / tl.timebaseInterval()) {
            expected >>= 1;
        }
        assertTrue(expected < p1); // without the recomputation the PM step would stay at p1
        assertEquals(p1, pm.begStep());
        assertEquals(p1 + expected, pm.endStep());
    }

    // ---- gas together with PMGRID: VelPred (timestep.c:286-296, 375-402) ----

    private static final double[] GAS_G = {0.3, -0.2, 0.1};
    private static final double[] GAS_H = {-0.7, 0.5, 0.25};
    private static final double[] GAS_PM = {0.11, 0.23, -0.37};
    private static final double[] GAS_V = {0.01, -0.02, 0.03};

    private static void assertRel(double expected, double actual) {
        assertEquals(expected, actual, Math.abs(expected) * 1e-15);
    }

    /** Comoving EdS run [0.1, 1]: {@code nGas} gas particles followed by {@code nHalo} halo particles. */
    private static final class ComovingGasPm {
        final Cosmology eds = new Cosmology(1.0, 0.0, 0.100000001545942);
        final Timeline tl = Timeline.create(true, 0.1, 1.0);
        final DriftKickTables tables = DriftKickTables.create(eds, tl, GAMMA);
        final Particles p;
        final PmSteps pm = new PmSteps(tl, tables);
        final Softening soft;
        final TimeStepper ts;

        /** The PM step starts as {@code [0, pmStep]}. */
        ComovingGasPm(int nGas, int nHalo, int pmStep) throws Exception {
            Parameters params = gasParams(0.01, 0.0).withOverride(Param.ErrTolIntAccuracy, "1000");
            p = Particles.allocate(nGas + nHalo, nGas);
            p.setCounts(nGas + nHalo, nGas);
            for (int i = 0; i < nGas + nHalo; i++) {
                p.mass()[i] = 1.0;
                p.id()[i] = i + 1;
                p.type()[i] = (byte) (i < nGas ? 0 : 1);
                for (int k = 0; k < 3; k++) {
                    p.vel()[3 * i + k] = GAS_V[k];
                    p.gravAccel()[3 * i + k] = GAS_G[k];
                    p.gravPM()[3 * i + k] = GAS_PM[k];
                }
            }
            for (int i = 0; i < nGas; i++) {
                for (int k = 0; k < 3; k++) {
                    p.hydroAccel()[3 * i + k] = GAS_H[k];
                    p.velPred()[3 * i + k] = 7.0;
                }
                p.hsml()[i] = 1.0;
                p.density()[i] = 1.0;
                p.entropy()[i] = 1.0;
            }
            pm.advance(0, (pmStep + 0.5) * tl.timebaseInterval());
            assertEquals(pmStep, pm.endStep());
            soft = Softening.create(params);
            soft.update(tl.time(0), true);
            ts = new TimeStepper(params, tl, soft, eds, tables, p);
            ts.setPm(pm, BIG_ASMTH, () -> { });
        }

        void step(int i, int beg, int end) {
            p.tiBegStep()[i] = beg;
            p.tiEndStep()[i] = end;
        }
    }

    @Test
    void activeGasKickAddsPmToVelPred() throws Exception {
        int s = 1 << 16;
        ComovingGasPm run = new ComovingGasPm(1, 0, 1 << 22);
        run.step(0, s, 2 * s);
        double dtB = run.pm.gravKickPm(2 * s);
        assertNotEquals(0.0, dtB);

        run.ts.advanceAndFindTimesteps(2 * s);

        assertEquals(1 << 22, run.pm.endStep()); // not a PM step
        Particles p = run.p;
        int tend = 2 * s + (p.tiEndStep()[0] - p.tiBegStep()[0]) / 2;
        double gk2 = run.tables.gravKickFactor(2 * s, tend);
        double hk2 = run.tables.hydroKickFactor(2 * s, tend);
        for (int k = 0; k < 3; k++) {
            double expected = p.vel()[k] - gk2 * GAS_G[k] - hk2 * GAS_H[k];
            expected += GAS_PM[k] * dtB;
            assertRel(expected, p.velPred()[k]);
        }
    }

    @Test
    void longRangeKickRecomputesVelPred() throws Exception {
        int pmStep = 1 << 16;
        // gas particle 0 ends its step with the PM step, gas particle 1 does not; particle 2 is a halo one
        ComovingGasPm run = new ComovingGasPm(2, 1, pmStep);
        run.step(0, pmStep / 2, pmStep);
        run.step(1, 0, 4 * pmStep);
        run.step(2, 0, pmStep);
        double dtBOld = run.pm.gravKickPm(pmStep);

        run.ts.advanceAndFindTimesteps(pmStep);

        assertEquals(pmStep, run.pm.begStep()); // the PM step advanced
        DriftKickTables tables = run.tables;
        double dtB = -tables.gravKickFactor(pmStep, (pmStep + run.pm.endStep()) / 2);
        assertTrue(dtB < 0);
        assertTrue(dtBOld > 0);
        double pmKick = tables.gravKickFactor(pmStep / 2, pmStep + (run.pm.endStep() - pmStep) / 2);
        Particles p = run.p;
        assertEquals(4 * pmStep, p.tiEndStep()[1]);
        for (int i = 0; i < 2; i++) {
            int beg = p.tiBegStep()[i];
            int mid = (beg + p.tiEndStep()[i]) / 2;
            double dtA = tables.gravKickFactor(beg, pmStep) - tables.gravKickFactor(beg, mid);
            double dtH = tables.hydroKickFactor(beg, pmStep) - tables.hydroKickFactor(beg, mid);
            assertNotEquals(0.0, dtA);
            assertNotEquals(dtA, dtH);
            for (int k = 0; k < 3; k++) {
                assertRel(p.vel()[3 * i + k] + GAS_G[k] * dtA + GAS_H[k] * dtH + GAS_PM[k] * dtB,
                        p.velPred()[3 * i + k]);
            }
        }
        // the inactive gas particle got the long-range kick only, and VelPred is built on the kicked velocity
        for (int k = 0; k < 3; k++) {
            assertRel(GAS_V[k] + GAS_PM[k] * pmKick, p.vel()[3 + k]);
        }
    }

    @Test
    void rankWithoutGasKicks() throws Exception {
        int pmStep = 1 << 16;
        // off a PM step
        ComovingGasPm off = new ComovingGasPm(0, 1, 4 * pmStep);
        off.step(0, pmStep / 2, pmStep);
        off.ts.advanceAndFindTimesteps(pmStep);
        double kick = off.tables.gravKickFactor(3 * pmStep / 4,
                pmStep + (off.p.tiEndStep()[0] - pmStep) / 2);
        for (int k = 0; k < 3; k++) {
            assertRel(GAS_V[k] + GAS_G[k] * kick, off.p.vel()[k]);
        }

        // at a PM step
        ComovingGasPm at = new ComovingGasPm(0, 1, pmStep);
        at.step(0, 0, 4 * pmStep); // inactive: only the long-range kick
        at.ts.advanceAndFindTimesteps(pmStep);
        double pmKick = at.tables.gravKickFactor(pmStep / 2, pmStep + (at.pm.endStep() - pmStep) / 2);
        for (int k = 0; k < 3; k++) {
            assertRel(GAS_V[k] + GAS_PM[k] * pmKick, at.p.vel()[k]);
        }
    }
}
