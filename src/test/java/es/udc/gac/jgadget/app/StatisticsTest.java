// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.app;

import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA;
import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA_MINUS1;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.SerialCommunicator;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.BuildOptions;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.cosmology.Cosmology;
import es.udc.gac.jgadget.cosmology.DriftKickTables;
import es.udc.gac.jgadget.cosmology.Timeline;
import es.udc.gac.jgadget.integrate.PmSteps;
import es.udc.gac.jgadget.io.IcLoader;
import es.udc.gac.jgadget.io.LoadedIcs;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.timing.CpuTimers;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** Gas in {@link Statistics}: {@code EnergyInt} with the predicted entropy and the hydro-kicked velocity. */
class StatisticsTest {

    /** Two gas particles (indices 0 and 1) and one halo particle, with hand-set values. */
    private static Particles system() {
        Particles p = Particles.allocate(3, 2);
        p.setCounts(3, 2);
        double[][] pos = {{0.5, -1.25, 2.0}, {-0.75, 0.3, 1.1}, {1.5, 0.2, -0.4}};
        double[][] vel = {{0.3, -0.2, 0.1}, {-0.15, 0.4, 0.25}, {0.05, 0.6, -0.35}};
        double[][] acc = {{0.7, 0.2, -0.5}, {-0.3, 0.9, 0.4}, {0.45, -0.65, 0.15}};
        double[][] hyd = {{-0.35, 0.8, 0.6}, {0.55, -0.25, 0.7}};
        double[] mass = {0.6, 1.3, 2.1};
        int[] tiBeg = {3, 2, 0};
        int[] tiEnd = {8, 7, 10};
        for (int i = 0; i < 3; i++) {
            p.type()[i] = (byte) (i < 2 ? 0 : 1);
            p.id()[i] = i + 1;
            p.mass()[i] = mass[i];
            p.tiBegStep()[i] = tiBeg[i];
            p.tiEndStep()[i] = tiEnd[i];
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * i + k] = pos[i][k];
                p.vel()[3 * i + k] = vel[i][k];
                p.gravAccel()[3 * i + k] = acc[i][k];
            }
        }
        p.entropy()[0] = 2.5;
        p.entropy()[1] = 0.8;
        p.density()[0] = 3.5;
        p.density()[1] = 0.45;
        p.dtEntropy()[0] = 0.75;
        p.dtEntropy()[1] = -0.35;
        for (int i = 0; i < 2; i++) {
            for (int k = 0; k < 3; k++) {
                p.hydroAccel()[3 * i + k] = hyd[i][k];
            }
        }
        return p;
    }

    /**
     * Expected {EnergyIntComp[0], EnergyKinComp[0], EnergyKinComp[1], MomentumComp[0][0..2], AngMomentumComp[0][0..2]}
     * written from global.c:60-100 with scalar arithmetic: dt_entr from the integer midpoint, the velocity as
     * Vel + GravAccel*dt_gravkick and then += HydroAccel*dt_hydrokick.
     */
    private static double[] expected(Particles p, int tiCurrent, double interval, double a2, double a3,
            DriftKickTables tables) {
        double eInt = 0;
        double eKin0 = 0;
        double eKin1 = 0;
        double[] mom = new double[3];
        double[] ang = new double[3];
        for (int i = 0; i < 3; i++) {
            int mid = (p.tiBegStep()[i] + p.tiEndStep()[i]) / 2;
            double dtEntr = (tiCurrent - mid) * interval;
            double dtGrav;
            double dtHydro;
            if (tables != null) {
                dtGrav = tables.gravKickFactor(p.tiBegStep()[i], tiCurrent) - tables.gravKickFactor(p.tiBegStep()[i], mid);
                dtHydro = tables.hydroKickFactor(p.tiBegStep()[i], tiCurrent)
                        - tables.hydroKickFactor(p.tiBegStep()[i], mid);
            } else {
                dtGrav = dtEntr;
                dtHydro = dtEntr;
            }
            double[] v = new double[3];
            for (int k = 0; k < 3; k++) {
                v[k] = p.vel()[3 * i + k] + p.gravAccel()[3 * i + k] * dtGrav;
                if (i < 2) {
                    v[k] += p.hydroAccel()[3 * i + k] * dtHydro;
                }
            }
            double kin = 0.5 * p.mass()[i] * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) / a2;
            if (i < 2) {
                eKin0 += kin;
                double entr = p.entropy()[i] + p.dtEntropy()[i] * dtEntr;
                double egyspec = entr / (GAMMA_MINUS1) * Math.pow(p.density()[i] / a3, GAMMA_MINUS1);
                eInt += p.mass()[i] * egyspec;
                for (int k = 0; k < 3; k++) {
                    mom[k] += p.mass()[i] * v[k];
                }
                double x = p.pos()[3 * i];
                double y = p.pos()[3 * i + 1];
                double z = p.pos()[3 * i + 2];
                ang[0] += p.mass()[i] * (y * v[2] - z * v[1]);
                ang[1] += p.mass()[i] * (z * v[0] - x * v[2]);
                ang[2] += p.mass()[i] * (x * v[1] - y * v[0]);
            } else {
                eKin1 += kin;
            }
        }
        return new double[] {eInt, eKin0, eKin1, mom[0], mom[1], mom[2], ang[0], ang[1], ang[2]};
    }

    private static void assertExact(Statistics.SystemState s, double[] e) {
        assertEquals(e[0], s.energyIntComp()[0], 0.0, "EnergyIntComp[0]");
        assertEquals(e[0], s.energyInt(), 0.0, "EnergyInt");
        assertEquals(0.0, s.energyIntComp()[1], 0.0, "EnergyIntComp[1]");
        assertEquals(e[1], s.energyKinComp()[0], 0.0, "EnergyKinComp[0]");
        assertEquals(e[2], s.energyKinComp()[1], 0.0, "EnergyKinComp[1]");
        for (int k = 0; k < 3; k++) {
            assertEquals(e[3 + k], s.momentumComp()[0][k], 0.0, "MomentumComp[0][" + k + "]");
            assertEquals(e[6 + k], s.angMomentumComp()[0][k], 0.0, "AngMomentumComp[0][" + k + "]");
        }
    }

    /**
     * Newtonian: dt_entr = dt_gravkick = dt_hydrokick = (tiCurrent - (tiBeg+tiEnd)/2) * Timebase_interval with an
     * integer midpoint (the sums 11 and 9 are odd, so a floating midpoint gives another value). Exact equality
     * with the C arithmetic written out in the test.
     */
    @Test
    void gasInternalEnergyMatchesHandArithmetic() {
        Particles p = system();
        Timeline tl = new Timeline(false, 0.0, 1.0, 0.01);
        int tiCurrent = 9;
        Statistics.SystemState s = Statistics.compute(p, tl, null, tiCurrent);
        double[] e = expected(p, tiCurrent, 0.01, 1, 1, null);
        assertTrue(e[0] > 0);
        assertExact(s, e);
        // sanity of the hand arithmetic itself: the first gas particle, integer midpoint (3+8)/2 = 5, dt_entr = 4*0.01
        double entr0 = 2.5 + 0.75 * (4 * 0.01);
        double egy0 = entr0 / GAMMA_MINUS1 * Math.pow(3.5, GAMMA_MINUS1);
        double entr1 = 0.8 + (-0.35) * (5 * 0.01); // (2+7)/2 = 4, dt_entr = 5*0.01
        double egy1 = entr1 / GAMMA_MINUS1 * Math.pow(0.45, GAMMA_MINUS1);
        assertEquals(0.6 * egy0 + 1.3 * egy1, s.energyInt(), 1e-14);
    }

    /**
     * Comoving: dt_entr keeps the plain integer-midpoint interval, while the kicks use the tables
     * (gravKickFactor and hydroKickFactor); a3 = a*a*a divides the density; the potential-free halo only
     * gets the gravity kick.
     */
    @Test
    void comovingGasInternalEnergyMatchesHandArithmetic() {
        Particles p = system();
        Timeline tl = Timeline.create(true, 0.25, 1.0);
        DriftKickTables tables = DriftKickTables.create(new Cosmology(1.0, 0.0, 0.1), tl, GAMMA);
        int[] beg = {1048577, 1048579, 1048576};
        int[] end = {4194306, 4194310, 4194304};
        for (int i = 0; i < 3; i++) {
            p.tiBegStep()[i] = beg[i];
            p.tiEndStep()[i] = end[i];
        }
        int tiCurrent = 2200001;
        Statistics.SystemState s = Statistics.compute(p, tl, tables, tiCurrent);
        double a = tl.time(tiCurrent);
        double[] e = expected(p, tiCurrent, tl.timebaseInterval(), a * a, a * a * a, tables);
        assertTrue(e[0] > 0);
        assertExact(s, e);
    }

    /** Without gas the internal energy stays 0 and a type-0-free system is unchanged (no hydro terms). */
    @Test
    void haloOnlySystemHasNoInternalEnergy() {
        Particles p = system();
        p.setCounts(3, 0);
        Timeline tl = new Timeline(false, 0.0, 1.0, 0.01);
        Statistics.SystemState s = Statistics.compute(p, tl, null, 9);
        assertEquals(0.0, s.energyInt(), 0.0);
    }

    /**
     * gassphere right after {@code Simulation.create}: every particle has u = 0.05, so
     * EnergyInt = u * (total gas mass). The IC file stores float32 values, so u is (double) 0.05f =
     * 0.05 + 7.5e-10 and the masses (float32 0.00067935) add up to 1 + 3.4e-8: EnergyInt / mass is checked against
     * (double) 0.05f to 1e-12 relative, and EnergyInt against 0.05 to the float32 precision (1e-6).
     */
    @Test
    void gassphereInitialEnergyIntIsPointZeroFive(@TempDir Path dir) throws Exception {
        Parameters params = ParameterFile.parse(TestResources.path("params/gassphere.param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/gassphere_littleendian.dat").toString())
                .withOverride(Param.OutputDir, dir.toString());
        Statistics.SystemState s = ThreadCommunicator.map(1, c -> {
            LoadedIcs ics = IcLoader.load(c, params);
            Simulation sim = Simulation.create(c, params, BuildOptions.none(), ics, new CpuTimers());
            return Statistics.compute(c, sim.particles(), sim.timeline(), sim.driftKickTables(), 0, null);
        }).get(0);
        assertEquals(1.0, s.massComp()[0], 1e-6);
        assertEquals(s.mass(), s.massComp()[0], 0.0);
        assertEquals((double) 0.05f, s.energyInt() / s.massComp()[0], 1e-12 * 0.05);
        assertEquals(0.05, s.energyInt(), 1e-6 * 0.05);
    }

    /** Statistics of the synthetic gas ICs with hand-set gas fields at np ranks, by rank 0's result. */
    private static Statistics.SystemState gasState(int np, Parameters params) {
        List<Statistics.SystemState> states = ThreadCommunicator.map(np, c -> {
            LoadedIcs ics = IcLoader.load(c, params);
            Simulation sim = Simulation.create(c, params, BuildOptions.none(), ics, new CpuTimers());
            Particles p = sim.particles();
            for (int i = 0; i < p.count(); i++) {
                int id = p.id()[i];
                p.tiBegStep()[i] = 1000 + 7 * (id % 5);
                p.tiEndStep()[i] = 3001 + 11 * (id % 3);
                for (int k = 0; k < 3; k++) {
                    p.gravAccel()[3 * i + k] = Math.sin(id + k);
                }
                if (i < p.gasCount()) {
                    p.dtEntropy()[i] = 0.1 * Math.cos(id);
                    for (int k = 0; k < 3; k++) {
                        p.hydroAccel()[3 * i + k] = Math.cos(2.0 * id + k);
                    }
                }
            }
            return Statistics.compute(c, p, sim.timeline(), sim.driftKickTables(), 2500, null);
        });
        for (int r = 1; r < np; r++) {
            assertEquals(states.get(0).energyInt(), states.get(r).energyInt(), 0.0, "every rank returns rank 0's state");
        }
        return states.get(0);
    }

    private static void assertClose(double a, double b, String what) {
        assertEquals(a, b, 1e-12 * Math.max(Math.abs(a), Math.abs(b)), what);
    }

    /** The collective sums over 3 ranks (any gas distribution) equal the single-rank ones to 1e-12. */
    @Test
    void gasStatisticsEqualAtNp1AndNp3(@TempDir Path dir) throws Exception {
        Parameters params = GasTestIcs.params(GasTestIcs.write(dir));
        Statistics.SystemState one = gasState(1, params);
        Statistics.SystemState three = gasState(3, params);
        assertTrue(one.energyInt() > 0);
        assertClose(one.energyInt(), three.energyInt(), "EnergyInt");
        assertClose(one.energyKin(), three.energyKin(), "EnergyKin");
        assertClose(one.energyKinComp()[0], three.energyKinComp()[0], "EnergyKinComp[0]");
        assertClose(one.mass(), three.mass(), "mass");
        for (int k = 0; k < 4; k++) {
            assertClose(one.momentumComp()[0][k], three.momentumComp()[0][k], "MomentumComp[0][" + k + "]");
            assertClose(one.angMomentumComp()[0][k], three.angMomentumComp()[0][k], "AngMomentumComp[0][" + k + "]");
        }
    }

    // ---- the PM kick (global.c:79-86) ----

    /** Two halo particles with hand-set values; the PM acceleration is {@code gravPM}. */
    private static Particles haloPair() {
        Particles p = Particles.allocate(2, 0);
        p.setCounts(2, 0);
        double[][] pos = {{1, 2, 3}, {0, 1, 0}};
        double[][] vel = {{1, -2, 4}, {2, 0, -1}};
        double[][] acc = {{2, 4, -2}, {8, 8, 8}};
        double[][] pm = {{4, -2, 6}, {-2, 4, 2}};
        double[] mass = {2, 1};
        int[] tiBeg = {0, 2};
        int[] tiEnd = {8, 10};
        for (int i = 0; i < 2; i++) {
            p.type()[i] = 1;
            p.id()[i] = i + 1;
            p.mass()[i] = mass[i];
            p.tiBegStep()[i] = tiBeg[i];
            p.tiEndStep()[i] = tiEnd[i];
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * i + k] = pos[i][k];
                p.vel()[3 * i + k] = vel[i][k];
                p.gravAccel()[3 * i + k] = acc[i][k];
                p.gravPM()[3 * i + k] = pm[i][k];
            }
        }
        return p;
    }

    /** Timebase interval 0.25 (exact in binary), so that every Newtonian product below is exact. */
    private static final Timeline QUARTER = new Timeline(false, 0.0, 1.0, 0.25);

    /** PM step [0, 8] of {@code tl}: at tiCurrent 6 the middle is 4. */
    private static PmSteps pmStep(Timeline tl, DriftKickTables tables, double dtDisplacement) {
        PmSteps pm = new PmSteps(tl, tables);
        pm.advance(0, dtDisplacement);
        return pm;
    }

    /**
     * Newtonian, tiCurrent 6 strictly inside the PM step [0, 8]: dt_gravkick_pm = (6 - 4) * 0.25 = 0.5. Particle
     * 0 (step [0, 8], dt_gravkick = 0.5): v = (1,-2,4) + (2,4,-2)*0.5 + (4,-2,6)*0.5 = (4,-1,6). Particle 1 (step
     * [2, 10], middle 6, dt_gravkick = 0): v = (2,0,-1) + (-2,4,2)*0.5 = (1,2,0).
     * EnergyKin = 0.5*2*(16+1+36) + 0.5*1*(1+4+0) = 53 + 2.5.
     */
    @Test
    void kineticEnergyIncludesPmKick() {
        PmSteps pm = pmStep(QUARTER, null, 8 * 0.25);
        assertEquals(8, pm.endStep());
        Statistics.SystemState s = Statistics.compute(new SerialCommunicator(), haloPair(), QUARTER, null, 6, pm, null);
        assertEquals(53.0, s.energyKinComp()[1] - 2.5, 0.0);
        assertEquals(55.5, s.energyKin(), 0.0);
        assertEquals(55.5, s.energyTot(), 0.0);
    }

    /**
     * Same system: momentum = 2*(4,-1,6) + 1*(1,2,0) = (9,0,12); angular momentum = 2*(pos0 x v0) + pos1 x v1 with
     * pos0 x v0 = (2*6 - 3*(-1), 3*4 - 1*6, 1*(-1) - 2*4) = (15,6,-9) and pos1 x v1 = (0,0,-1): (30,12,-19).
     */
    @Test
    void momentumIncludesPmKick() {
        PmSteps pm = pmStep(QUARTER, null, 8 * 0.25);
        Statistics.SystemState s = Statistics.compute(new SerialCommunicator(), haloPair(), QUARTER, null, 6, pm, null);
        double[] mom = {9, 0, 12};
        double[] ang = {30, 12, -19};
        for (int k = 0; k < 3; k++) {
            assertEquals(mom[k], s.momentum()[k], 0.0, "momentum " + k);
            assertEquals(mom[k], s.momentumComp()[1][k], 0.0, "momentumComp " + k);
            assertEquals(ang[k], s.angMomentum()[k], 0.0, "angMomentum " + k);
        }
        assertEquals(Math.sqrt(81 + 0 + 144), s.momentum()[3], 0.0);
    }

    /** At the middle of the PM step dt_gravkick_pm is 0: the PM acceleration changes nothing. */
    @Test
    void pmKickIsZeroAtTheMiddleOfThePmStep() {
        PmSteps pm = pmStep(QUARTER, null, 8 * 0.25);
        Statistics.SystemState with = Statistics.compute(new SerialCommunicator(), haloPair(), QUARTER, null, 4, pm, null);
        Statistics.SystemState without = Statistics.compute(haloPair(), QUARTER, null, 4);
        assertEquals(without.energyKin(), with.energyKin(), 0.0);
        for (int k = 0; k < 3; k++) {
            assertEquals(without.momentum()[k], with.momentum()[k], 0.0);
        }
    }

    /**
     * Comoving, tiCurrent = 3/4 of the PM end (strictly inside the step), the kicks from the tables. The expected
     * values are written out with scalar arithmetic as global.c:70-100.
     */
    @Test
    void comovingPmKickMatchesHandArithmetic() {
        Timeline tl = Timeline.create(true, 0.25, 1.0);
        DriftKickTables tables = DriftKickTables.create(new Cosmology(1.0, 0.0, 0.1), tl, GAMMA);
        PmSteps pm = new PmSteps(tl, tables);
        pm.advance(0, 1.5 * (1 << 27) * tl.timebaseInterval());
        int end = pm.endStep();
        int tiCurrent = 3 * end / 4;
        assertTrue(tiCurrent > pm.begStep() && tiCurrent < end);
        Particles p = haloPair();
        p.tiBegStep()[0] = end / 4;
        p.tiEndStep()[0] = end;
        p.tiBegStep()[1] = end / 2;
        p.tiEndStep()[1] = end;
        Statistics.SystemState s = Statistics.compute(new SerialCommunicator(), p, tl, tables, tiCurrent, pm, null);

        double a = tl.time(tiCurrent);
        double dtPm = tables.gravKickFactor(0, tiCurrent) - tables.gravKickFactor(0, end / 2);
        assertTrue(dtPm != 0);
        double eKin = 0;
        double[] mom = new double[3];
        double[] ang = new double[3];
        for (int i = 0; i < 2; i++) {
            int beg = p.tiBegStep()[i];
            int mid = (beg + p.tiEndStep()[i]) / 2;
            double dtG = tables.gravKickFactor(beg, tiCurrent) - tables.gravKickFactor(beg, mid);
            double[] v = new double[3];
            for (int k = 0; k < 3; k++) {
                v[k] = p.vel()[3 * i + k] + p.gravAccel()[3 * i + k] * dtG;
                v[k] += p.gravPM()[3 * i + k] * dtPm;
            }
            eKin += 0.5 * p.mass()[i] * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) / (a * a);
            for (int k = 0; k < 3; k++) {
                mom[k] += p.mass()[i] * v[k];
            }
            double x = p.pos()[3 * i];
            double y = p.pos()[3 * i + 1];
            double z = p.pos()[3 * i + 2];
            ang[0] += p.mass()[i] * (y * v[2] - z * v[1]);
            ang[1] += p.mass()[i] * (z * v[0] - x * v[2]);
            ang[2] += p.mass()[i] * (x * v[1] - y * v[0]);
        }
        assertEquals(eKin, s.energyKin(), 0.0);
        for (int k = 0; k < 3; k++) {
            assertEquals(mom[k], s.momentum()[k], 0.0, "momentum " + k);
            assertEquals(ang[k], s.angMomentum()[k], 0.0, "angMomentum " + k);
        }
        // the PM term really matters here
        Statistics.SystemState without = Statistics.compute(new SerialCommunicator(), p, tl, tables, tiCurrent, null, null);
        assertTrue(Math.abs(without.energyKin() - s.energyKin()) > 1e-6 * s.energyKin());
    }

    /**
     * Without PM (a null state) the result is, bit for bit, the values without the PM term, gas included; a PM state
     * whose gravPM is all 0 also leaves them unchanged (v + 0*dt = v for the nonzero velocities here).
     */
    @Test
    void noPmGivesTheValuesWithoutThePmTerm() {
        Timeline tl = new Timeline(false, 0.0, 1.0, 0.01);
        int tiCurrent = 9;
        Particles p = system();
        double[] e = expected(p, tiCurrent, 0.01, 1, 1, null);
        assertExact(Statistics.compute(new SerialCommunicator(), p, tl, null, tiCurrent, null, null), e);
        assertExact(Statistics.compute(p, tl, null, tiCurrent), e);
        // gravPM is 0 for every particle of system(); a PM step [0, 16] puts tiCurrent 9 off the middle
        PmSteps pm = pmStep(tl, null, 16 * 0.01);
        assertTrue(pm.gravKickPm(tiCurrent) != 0);
        assertExact(Statistics.compute(new SerialCommunicator(), p, tl, null, tiCurrent, pm, null), e);
    }
}
