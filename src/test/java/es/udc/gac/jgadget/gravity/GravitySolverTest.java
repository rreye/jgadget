// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.gravity;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.SerialCommunicator;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.cosmology.Timeline;
import es.udc.gac.jgadget.domain.DomainDecomposition;
import es.udc.gac.jgadget.gravity.pm.LongRange;
import es.udc.gac.jgadget.gravity.tree.Octree;
import es.udc.gac.jgadget.gravity.tree.TreePotential;
import es.udc.gac.jgadget.gravity.tree.TreeWalk;
import es.udc.gac.jgadget.integrate.PmSteps;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.units.Units;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import org.junit.jupiter.api.Test;

class GravitySolverTest {

    private static final int N = 100;
    private static final double BOX = 10.0;

    /** galaxy.param (TreeDomainUpdateFrequency 0.1) with the given opening criterion. */
    private static Parameters params(int criterion) throws Exception {
        return ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.TypeOfOpeningCriterion, Integer.toString(criterion));
    }

    /** {@code n} halo and disk particles with random positions and velocities, all active at 0. */
    private static Particles randomParticles(int n) {
        Particles p = Particles.allocate(n, 0);
        p.setCounts(n, 0);
        Random rnd = new Random(2468);
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * i + k] = BOX * (rnd.nextDouble() - 0.5);
                p.vel()[3 * i + k] = rnd.nextDouble() - 0.5;
            }
            p.mass()[i] = 0.5 + rnd.nextDouble();
            p.id()[i] = i + 1;
            p.type()[i] = (byte) (1 + (i % 2));
            p.tiBegStep()[i] = 0;
            p.tiEndStep()[i] = 0;
        }
        return p;
    }

    private static GravitySolver solver(Parameters params, Particles p) {
        return new GravitySolver(params, Units.from(params), Softening.create(params), p, false, null);
    }

    /** Step 0 as in run.c: count the active particles, decide on the tree, compute forces. */
    private static void firstStep(GravitySolver s) {
        s.addForces(N);
        s.domainDecompositionCheck();
        s.computeAccelerations(0, 0.0);
    }

    /** Drifts every particle by {@code vel * dt}, as move_particles does. */
    private static void drift(Particles p, double dt) {
        for (int i = 0; i < 3 * p.count(); i++) {
            p.pos()[i] += p.vel()[i] * dt;
        }
    }

    /** Makes {@code count} particles starting at {@code from} active at {@code ti}. */
    private static void activate(Particles p, int from, int count, int ti) {
        for (int i = from; i < from + count; i++) {
            p.tiEndStep()[i] = ti;
        }
    }

    @Test
    void firstPassIsDoneTwiceWithRelativeCriterion() throws Exception {
        Particles p = randomParticles(N);
        GravitySolver relative = solver(params(1), p);
        firstStep(relative);
        assertEquals(2, relative.passCount());
        assertEquals(N, relative.lastActiveCount());

        GravitySolver bh = solver(params(0), randomParticles(N));
        firstStep(bh);
        assertEquals(1, bh.passCount());

        for (int i = 0; i < N; i++) {
            assertTrue(p.oldAcc()[i] > 0, "oldAcc set for particle " + i);
            assertTrue(p.gravCost()[i] >= 1, "gravCost set for particle " + i);
        }
    }

    @Test
    void treeReusedBetweenDecompositions() throws Exception {
        Particles p = randomParticles(N);
        GravitySolver s = solver(params(0), p);
        firstStep(s);
        assertEquals(1, s.buildCount());

        // 5 active particles: 5 <= 100 * 0.1, the tree is kept.
        activate(p, 0, 5, 16);
        s.addForces(5);
        drift(p, 0.01);
        s.prepareForDrift(0.01);
        s.domainDecompositionCheck();
        s.computeAccelerations(16, 0.16);
        assertEquals(1, s.buildCount());
        assertEquals(5, s.lastActiveCount());

        // 11 more: 16 > 10, the domain decomposition rebuilds the tree.
        activate(p, 5, 11, 32);
        activate(p, 0, 5, 32);
        s.addForces(11);
        drift(p, 0.01);
        s.prepareForDrift(0.01);
        s.domainDecompositionCheck();
        s.computeAccelerations(32, 0.32);
        assertEquals(2, s.buildCount());
        assertEquals(16, s.lastActiveCount());

        // The rebuilt tree is the one a fresh solver builds from the same positions.
        double[] reused = p.gravAccel().clone();
        GravitySolver fresh = solver(params(0), p);
        fresh.addForces(16);
        fresh.domainDecompositionCheck();
        fresh.computeAccelerations(32, 0.32);
        for (int i = 0; i < 3 * 16; i++) {
            assertEquals(p.gravAccel()[i], reused[i], 0.0, "component " + i);
        }
    }

    @Test
    void driftedNodesTrackParticles() throws Exception {
        Particles p = randomParticles(N);
        GravitySolver s = solver(params(0), p);
        firstStep(s);

        double dt = 0.1;
        s.addForces(1);
        drift(p, dt);
        s.prepareForDrift(dt);

        Octree t = s.tree();
        int base = t.firstNode();
        int nn = t.numNodes();
        double[] m = new double[nn];
        double[] sum = new double[3 * nn];
        for (int i = 0; i < N; i++) {
            for (int no = t.particleFather()[i]; no >= 0; no = t.father()[no - base]) {
                int k = no - base;
                m[k] += p.mass()[i];
                for (int d = 0; d < 3; d++) {
                    sum[3 * k + d] += p.mass()[i] * p.pos()[3 * i + d];
                }
            }
        }
        int checked = 0;
        for (int k = 0; k < nn; k++) {
            if (m[k] == 0) {
                continue;
            }
            assertEquals(sum[3 * k] / m[k], t.sx()[k], 1e-12, "node " + k + " x");
            assertEquals(sum[3 * k + 1] / m[k], t.sy()[k], 1e-12, "node " + k + " y");
            assertEquals(sum[3 * k + 2] / m[k], t.sz()[k], 1e-12, "node " + k + " z");
            checked++;
        }
        assertTrue(checked > 10);

        // Each node contains its particles again (force_update_len).
        for (int i = 0; i < N; i++) {
            int k = t.particleFather()[i] - base;
            for (int d = 0; d < 3; d++) {
                double c = d == 0 ? t.cx()[k] : d == 1 ? t.cy()[k] : t.cz()[k];
                assertTrue(2 * Math.abs(p.pos()[3 * i + d] - c) <= t.len()[k],
                        "particle " + i + " inside its node");
            }
        }
    }

    @Test
    void escapingParticleDoesNotCrash() throws Exception {
        Particles p = randomParticles(N);
        GravitySolver s = solver(params(1), p);
        firstStep(s);
        double rootLen = s.tree().len()[0];

        // Particle 0 is thrown far outside the root cube; the tree is reused.
        p.vel()[0] = 1e4;
        p.vel()[1] = -3e4;
        p.vel()[2] = 2e4;
        activate(p, 0, 3, 16);
        s.addForces(3);
        drift(p, 0.01);
        s.prepareForDrift(0.01);
        s.domainDecompositionCheck();
        s.computeAccelerations(16, 0.16);
        assertEquals(1, s.buildCount());
        assertTrue(s.tree().len()[0] > rootLen, "root enlarged by force_update_len");
        for (int i = 0; i < 9; i++) {
            assertTrue(Double.isFinite(p.gravAccel()[i]), "finite acceleration " + i);
        }

        // A later rebuild recomputes the root cube around the escaped particle.
        activate(p, 0, N, 32);
        s.addForces(N);
        drift(p, 0.01);
        s.prepareForDrift(0.01);
        s.domainDecompositionCheck();
        s.computeAccelerations(32, 0.32);
        assertEquals(2, s.buildCount());
        for (int i = 0; i < 3 * N; i++) {
            assertTrue(Double.isFinite(p.gravAccel()[i]), "finite acceleration component " + i);
        }
    }

    /**
     * The force pass on one process gives bit for bit the arithmetic of a plain single-process pass:
     * {@code a = walk + comovingFac * pos; oldAcc = |a|; a *= G; if !comoving a += lambdaFac * pos}.
     */
    @Test
    void forcesAreBitIdenticalToSingleProcessArithmetic() throws Exception {
        for (boolean comoving : new boolean[] {false, true}) {
            Parameters params = params(0).withOverride(Param.Omega0, "0.3").withOverride(Param.OmegaLambda, "0.7")
                    .withOverride(Param.HubbleParam, "0.7");
            Particles p = randomParticles(N);
            Softening softening = Softening.create(params);
            Units units = Units.from(params);
            GravitySolver s = new GravitySolver(params, units, softening, p, comoving, null);
            s.addForces(N);
            s.domainDecompositionCheck();
            double time = comoving ? 0.5 : 0.0;
            s.computeAccelerations(0, time);

            double g = units.g();
            double h = units.hubble();
            double comovingFac = 0.5 * h * h * 0.3 / g;
            double lambdaFac = 0.7 * h * h;
            TreeWalk walk = new TreeWalk(s.tree(), p, softening, params, g, comoving);
            double[] acc = new double[3];
            for (int i = 0; i < N; i++) {
                walk.evaluateRaw(i, acc, true);
                double ax = acc[0];
                double ay = acc[1];
                double az = acc[2];
                if (comoving) {
                    ax += comovingFac * p.pos()[3 * i];
                    ay += comovingFac * p.pos()[3 * i + 1];
                    az += comovingFac * p.pos()[3 * i + 2];
                }
                assertEquals(Math.sqrt(ax * ax + ay * ay + az * az), p.oldAcc()[i], 0.0, "oldAcc " + i);
                ax *= g;
                ay *= g;
                az *= g;
                if (!comoving) {
                    ax += lambdaFac * p.pos()[3 * i];
                    ay += lambdaFac * p.pos()[3 * i + 1];
                    az += lambdaFac * p.pos()[3 * i + 2];
                }
                assertEquals(ax, p.gravAccel()[3 * i], 0.0, "comoving " + comoving + " ax " + i);
                assertEquals(ay, p.gravAccel()[3 * i + 1], 0.0, "comoving " + comoving + " ay " + i);
                assertEquals(az, p.gravAccel()[3 * i + 2], 0.0, "comoving " + comoving + " az " + i);
            }
        }
    }

    /**
     * The potential on one process is bit for bit that of {@code TreePotential.evaluate} (that is,
     * {@code G * (walk + m / SofteningTable)}) plus {@code fac * r^2}.
     */
    @Test
    void potentialIsBitIdenticalToSingleProcessArithmetic() throws Exception {
        for (boolean comoving : new boolean[] {false, true}) {
            Parameters params = params(1).withOverride(Param.Omega0, "0.3").withOverride(Param.OmegaLambda, "0.7")
                    .withOverride(Param.HubbleParam, "0.7");
            Particles p = randomParticles(N);
            Softening softening = Softening.create(params);
            Units units = Units.from(params);
            GravitySolver s = new GravitySolver(params, units, softening, p, comoving, null);
            s.addForces(N);
            s.domainDecompositionCheck();
            double time = comoving ? 0.5 : 0.0;
            s.computeAccelerations(0, time);
            double[] phi = new double[N];
            s.computePotential(time, phi);

            double h = units.hubble();
            double fac = comoving ? -0.5 * 0.3 * h * h : -0.5 * 0.7 * h * h;
            TreePotential old = new TreePotential(s.tree(), p, softening, params, units.g());
            for (int i = 0; i < N; i++) {
                double x = p.pos()[3 * i];
                double y = p.pos()[3 * i + 1];
                double z = p.pos()[3 * i + 2];
                // relative criterion after the two passes of step 0
                double expected = old.evaluate(i, false) + fac * (x * x + y * y + z * z);
                assertEquals(expected, phi[i], 0.0, "comoving " + comoving + " particle " + i);
            }
        }
    }

    @Test
    void kickedNodesTrackParticleVelocities() throws Exception {
        Particles p = randomParticles(N);
        GravitySolver s = solver(params(0), p);
        firstStep(s);
        Octree t = s.tree();
        int root = 0;
        double vxBefore = t.vx()[root];

        double dv = 0.25;
        p.vel()[0] += dv;
        s.kickNodes(0, dv, 0, 0);

        double mtot = 0;
        double px = 0;
        for (int i = 0; i < N; i++) {
            mtot += p.mass()[i];
            px += p.mass()[i] * p.vel()[3 * i];
        }
        assertEquals(px / mtot, t.vx()[root], 1e-12);
        assertEquals(vxBefore + dv * p.mass()[0] / mtot, t.vx()[root], 1e-12);
    }

    /** galaxy.param with criterion 1 and Omega0 0.3, OmegaLambda 0.7, h 0.7: both cosmological terms non-zero. */
    private static Parameters cosmologyParams() throws Exception {
        return params(1).withOverride(Param.Omega0, "0.3").withOverride(Param.OmegaLambda, "0.7")
                .withOverride(Param.HubbleParam, "0.7");
    }

    /**
     * Massless particles, so that the tree and the mesh add exactly nothing: with a {@link LongRange} the comoving
     * term {@code 0.5 H^2 Omega0 pos} (comoving) or the vacuum term {@code OmegaLambda H^2 pos} (not comoving) is in
     * {@code gravPM} alone, once, and {@code gravAccel} stays 0 (C with PMGRID compiles both terms out of
     * {@code gravity_tree}), and {@code oldAcc} is {@code |gravPM| / G}. The PM force is computed once per
     * {@code computeAccelerations}, also with the two passes of step 0 ({@code long_range_force} comes before both
     * {@code gravity_tree} calls in accel.c).
     */
    @Test
    void pmAddsLongRangeAndSkipsComovingTerm() throws Exception {
        for (boolean comoving : new boolean[] {false, true}) {
            Parameters params = cosmologyParams();
            Particles p = randomParticles(N);
            for (int i = 0; i < N; i++) {
                p.mass()[i] = 0;
            }
            Units units = Units.from(params);
            double h = units.hubble();
            GravitySolver s = new GravitySolver(params, units, Softening.create(params), p, comoving, null);
            LongRange lr = new LongRange(new SerialCommunicator(), p, 8, 1.2, units.g(), h, 0.3, 0.7, comoving);
            lr.initRegion();
            s.setLongRange(lr);
            s.addForces(N);
            s.domainDecompositionCheck();
            s.computeAccelerations(0, comoving ? 0.5 : 0.0);
            assertEquals(2, s.passCount());
            assertEquals(1, s.pmForceCount(), "one long-range force per computeAccelerations");
            double fac = comoving ? 0.5 * h * h * 0.3 : 0.7 * h * h;
            for (int i = 0; i < N; i++) {
                for (int k = 0; k < 3; k++) {
                    String at = "comoving " + comoving + " particle " + i + " component " + k;
                    assertEquals(0.0, p.gravAccel()[3 * i + k], 0.0, at);
                    assertEquals(fac * p.pos()[3 * i + k], p.gravPM()[3 * i + k], 0.0, at);
                }
                // oldAcc = |gravAccel + gravPM / G| before the factor G, with a zero tree part (gravtree.c:305-317)
                double ax = p.gravPM()[3 * i] / units.g();
                double ay = p.gravPM()[3 * i + 1] / units.g();
                double az = p.gravPM()[3 * i + 2] / units.g();
                double oldAcc = Math.sqrt(ax * ax + ay * ay + az * az);
                assertTrue(oldAcc > 0);
                assertEquals(oldAcc, p.oldAcc()[i], Math.ulp(oldAcc), "comoving " + comoving + " oldAcc " + i);
            }
            s.addForces(N);
            s.domainDecompositionCheck();
            s.computeAccelerations(0, comoving ? 0.5 : 0.0);
            assertEquals(2, s.pmForceCount());
        }
    }

    /** Newtonian [0, 1] timeline of the PM step tests: the timebase interval is exactly 2^-28. */
    private static final Timeline NEWTON = Timeline.create(false, 0.0, 1.0);

    /** A TreePM solver (non-comoving, 8-cell mesh) and the {@link PmSteps} it follows, still at {@code end = 0}. */
    private static GravitySolver pmSolver(Particles p, PmSteps pm) throws Exception {
        Parameters params = cosmologyParams();
        Units units = Units.from(params);
        GravitySolver s = new GravitySolver(params, units, Softening.create(params), p, false, null);
        LongRange lr = new LongRange(new SerialCommunicator(), p, 8, 1.2, units.g(), units.hubble(), 0.3, 0.7, false);
        lr.initRegion();
        s.setLongRange(lr);
        if (pm != null) {
            s.setPmSteps(pm);
        }
        return s;
    }

    /** Moves the PM step to {@code beg = 0}, {@code end = step} (a power of two). */
    private static void pmEndsAt(PmSteps pm, int step) {
        pm.advance(0, step * NEWTON.timebaseInterval());
        assertEquals(0, pm.begStep());
        assertEquals(step, pm.endStep());
    }

    @Test
    void pmForceOnlyAtPmSteps() throws Exception {
        Particles p = randomParticles(N);
        PmSteps pm = new PmSteps(NEWTON, null);
        GravitySolver s = pmSolver(p, pm);
        firstStep(s);
        assertEquals(1, s.pmForceCount(), "step 0 is a PM step (end = 0)");
        pmEndsAt(pm, 8);

        s.computeAccelerations(4, 0.0);
        assertEquals(1, s.pmForceCount(), "tiCurrent 4 is not the end of the PM step");
        s.computeAccelerations(8, 0.0);
        assertEquals(2, s.pmForceCount(), "tiCurrent 8 is the end of the PM step");
    }

    @Test
    void forcedDecompositionAtPmStep() throws Exception {
        Particles p = randomParticles(N);
        PmSteps pm = new PmSteps(NEWTON, null);
        GravitySolver s = pmSolver(p, pm);
        firstStep(s);
        pmEndsAt(pm, 8);
        int decompositions = s.decompositionCount();
        assertTrue(s.treeWillBeKept(), "the counter is 0 after the start-up decomposition");

        assertFalse(s.domainDecompositionCheck(4), "not a PM step, counter 0: no decomposition");
        assertEquals(decompositions, s.decompositionCount());
        assertTrue(s.domainDecompositionCheck(8), "PM step: decomposition forced");
        assertEquals(decompositions + 1, s.decompositionCount());
        assertTrue(s.treeWillBeKept(), "the forced decomposition reset the counter");
    }

    @Test
    void forceDomainDecompositionMakesNextCheckDecompose() throws Exception {
        Particles p = randomParticles(N);
        GravitySolver s = solver(params(0), p);
        firstStep(s);
        assertFalse(s.domainDecompositionCheck());
        int decompositions = s.decompositionCount();

        s.forceDomainDecomposition();
        assertEquals(decompositions, s.decompositionCount(), "forcing only sets the counter");
        assertTrue(s.domainDecompositionCheck());
        assertEquals(decompositions + 1, s.decompositionCount());
        assertFalse(s.domainDecompositionCheck(), "the counter is reset");
    }

    @Test
    void forceDomainDecompositionStopsNodeKick() throws Exception {
        Particles p = randomParticles(N);
        GravitySolver s = solver(params(0), p);
        firstStep(s);
        assertTrue(s.treeWillBeKept());
        Octree t = s.tree();
        double vx = t.vx()[0];
        s.kickNodes(0, 0.25, 0, 0);
        assertTrue(t.vx()[0] != vx, "the kick reaches the nodes while the tree is kept");

        s.forceDomainDecomposition();
        assertFalse(s.treeWillBeKept());
        double after = t.vx()[0];
        s.kickNodes(0, 0.25, 0, 0);
        assertEquals(after, t.vx()[0], 0.0, "no kick of the nodes of a tree that will be rebuilt");
    }

    @Test
    void withoutPmStepsBehavesAsPlan1() throws Exception {
        Particles p = randomParticles(N);
        GravitySolver s = pmSolver(p, null);
        firstStep(s);
        assertEquals(1, s.pmForceCount());
        // a PM force on every call, whatever the time
        s.computeAccelerations(4, 0.0);
        s.computeAccelerations(8, 0.0);
        assertEquals(3, s.pmForceCount());
        // with no PmSteps the checks with a time are the plain check: counter 0, no decomposition
        int decompositions = s.decompositionCount();
        assertFalse(s.domainDecompositionCheck(0));
        assertFalse(s.domainDecompositionCheck(8));
        assertEquals(decompositions, s.decompositionCount());
    }

    @Test
    void setPmStepsOnlyOnceAndWithLongRange() throws Exception {
        Particles p = randomParticles(N);
        PmSteps pm = new PmSteps(NEWTON, null);
        GravitySolver plain = solver(params(0), p);
        assertThrows(IllegalStateException.class, () -> plain.setPmSteps(pm), "no LongRange yet");
        GravitySolver s = pmSolver(p, pm);
        assertThrows(IllegalStateException.class, () -> s.setPmSteps(pm), "twice");
        GravitySolver late = pmSolver(randomParticles(N), null);
        firstStep(late);
        assertThrows(IllegalStateException.class, () -> late.setPmSteps(pm), "after the first force computation");
    }

    @Test
    void setLongRangeOnlyBeforeTheFirstPassAndNoPotential() throws Exception {
        Parameters params = cosmologyParams();
        Particles p = randomParticles(N);
        Units units = Units.from(params);
        GravitySolver s = new GravitySolver(params, units, Softening.create(params), p, false, null);
        LongRange lr = new LongRange(new SerialCommunicator(), p, 8, 1.2, units.g(), units.hubble(), 0.3, 0.7, false);
        lr.initRegion();
        s.setLongRange(lr);
        assertThrows(IllegalStateException.class, () -> s.setLongRange(lr));
        firstStep(s);
        assertThrows(IllegalStateException.class, () -> s.computePotential(0.0, new double[N]));

        GravitySolver late = solver(params(0), randomParticles(N));
        firstStep(late);
        assertThrows(IllegalStateException.class, () -> late.setLongRange(lr));
    }

    /**
     * Measured {@code max|acc + pm - a_direct| / max|a_direct|} of {@link #shortRangePlusPmIsNewton}: 1.4614e-3 on
     * np 1 and 3 alike (without the PM part: 5.2398e-2).
     */
    private static final double TREEPM_MEASURED = 1.4614e-3;
    /** The tolerance of {@link #shortRangePlusPmIsNewton}: 3 times the measured error. */
    private static final double TREEPM_TOL = 3 * TREEPM_MEASURED;

    /**
     * TreePM on 8 point masses (PMGRID 8, ENLARGEREGION 1.2, G = 1, negligible softening): {@code gravAccel + gravPM}
     * is the direct Newtonian sum to the accuracy of the force split, on 1 and on 3 ranks (domain decomposition,
     * export of the short-range walk). The error is relative to the largest direct acceleration. Without the PM
     * part the error is far larger, so the test sees the long-range force.
     */
    @Test
    void shortRangePlusPmIsNewton() throws Exception {
        int n = 8;
        Parameters params = params(1).withOverride(Param.GravityConstantInternal, "1")
                .withOverride(Param.SofteningHalo, "0.01").withOverride(Param.SofteningHaloMaxPhys, "0.01")
                .withOverride(Param.SofteningDisk, "0.01").withOverride(Param.SofteningDiskMaxPhys, "0.01")
                .withOverride(Param.ErrTolForceAcc, "1e-4")
                .withOverride(Param.PartAllocFactor, "4"); // 8 particles on 3 ranks: MaxPart 8
        double[] pos = new double[3 * n];
        double[] mass = new double[n];
        Random rnd = new Random(97531);
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < 3; k++) {
                pos[3 * i + k] = 100 * (rnd.nextDouble() - 0.5);
            }
            mass[i] = 1 + rnd.nextDouble();
        }
        double[] direct = new double[3 * n];
        double maxDirect = 0;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                if (j != i) {
                    double dx = pos[3 * j] - pos[3 * i];
                    double dy = pos[3 * j + 1] - pos[3 * i + 1];
                    double dz = pos[3 * j + 2] - pos[3 * i + 2];
                    double r = Math.sqrt(dx * dx + dy * dy + dz * dz);
                    double f = mass[j] / (r * r * r);
                    direct[3 * i] += f * dx;
                    direct[3 * i + 1] += f * dy;
                    direct[3 * i + 2] += f * dz;
                }
            }
            maxDirect = Math.max(maxDirect, Math.sqrt(direct[3 * i] * direct[3 * i]
                    + direct[3 * i + 1] * direct[3 * i + 1] + direct[3 * i + 2] * direct[3 * i + 2]));
        }
        for (int np : new int[] {1, 3}) {
            List<double[]> errs = ThreadCommunicator.map(np, c -> {
                // a store far larger than MaxPart: with 8 particles the top tree refines every occupied node to the
                // deepest level (TotNumPart / TOPNODEFACTOR < 1), and the node budget TreeAllocFactor * capacity must hold it
                Particles p = Particles.allocate(5000, 0);
                int cnt = 0;
                for (int i = c.rank(); i < n; i += np) {
                    System.arraycopy(pos, 3 * i, p.pos(), 3 * cnt, 3);
                    p.mass()[cnt] = mass[i];
                    p.id()[cnt] = i + 1;
                    p.type()[cnt] = 1;
                    cnt++;
                }
                p.setCounts(cnt, 0);
                Units units = Units.from(params);
                DomainDecomposition d = new DomainDecomposition(c, params, n);
                GravitySolver s = new GravitySolver(c, d, params, units, Softening.create(params), p, false, n, null);
                s.initialDecomposition();
                LongRange lr = new LongRange(c, p, 8, 1.2, units.g(), units.hubble(), 0.0, 0.0, false);
                lr.initRegion();
                s.setLongRange(lr);
                s.addForces(n);
                s.domainDecompositionCheck();
                s.computeAccelerations(0, 0.0);
                double err = 0;
                double errNoPm = 0;
                for (int q = 0; q < p.count(); q++) {
                    int i = p.id()[q] - 1;
                    double e2 = 0;
                    double e2NoPm = 0;
                    for (int k = 0; k < 3; k++) {
                        double a = p.gravAccel()[3 * q + k];
                        double d1 = a + p.gravPM()[3 * q + k] - direct[3 * i + k];
                        double d0 = a - direct[3 * i + k];
                        e2 += d1 * d1;
                        e2NoPm += d0 * d0;
                    }
                    err = Math.max(err, Math.sqrt(e2));
                    errNoPm = Math.max(errNoPm, Math.sqrt(e2NoPm));
                }
                return new double[] {err, errNoPm, s.lastPass(0).exported()};
            });
            double err = 0;
            double errNoPm = 0;
            double exported = 0;
            for (double[] e : errs) {
                err = Math.max(err, e[0] / maxDirect);
                errNoPm = Math.max(errNoPm, e[1] / maxDirect);
                exported += e[2];
            }
            if (np > 1) {
                assertTrue(exported > 0, "np=" + np + ": the short-range walk must export");
            }
            System.out.printf(Locale.ROOT, "TreePM 8 particles np=%d: error %.4e, without pm %.4e%n", np, err,
                    errNoPm);
            assertTrue(err < TREEPM_TOL, "np=" + np + ": " + err + " >= " + TREEPM_TOL);
            assertTrue(errNoPm > 10 * TREEPM_TOL, "np=" + np + ": the PM part must matter: " + errNoPm);
        }
    }

    /** 3 times the measured 1.02e-2 of {@link #solverUsesPeriodicSplit} (periodic images and force split). */
    private static final double PERIODIC_PAIR_TOL = 3 * 1.02e-2;

    /**
     * TreePM with a periodic box of side 100 (PMGRID 16, so {@code asmth = 7.8125}): two unit masses 20 apart across
     * the x boundary attract each other with {@code G m / r^2} (the images change it by a few per cent). At that
     * separation (2.6 asmth) both the tree and the mesh carry a sizeable part of the force. One particle starts
     * outside the box: the start-up decomposition wraps it before the first PM computation.
     */
    @Test
    void solverUsesPeriodicSplit() throws Exception {
        double box = 100;
        Parameters params = params(1).withOverride(Param.GravityConstantInternal, "1")
                .withOverride(Param.PeriodicBoundariesOn, "1").withOverride(Param.BoxSize, "100")
                .withOverride(Param.SofteningHalo, "0.01").withOverride(Param.SofteningHaloMaxPhys, "0.01")
                .withOverride(Param.ErrTolForceAcc, "1e-4")
                .withOverride(Param.PartAllocFactor, "4");
        // across the boundary: particle 1 at 10, particle 2 at -10, that is at 90
        double[] start = {10, -10};
        double newton = 1.0 / (20 * 20);
        for (int np : new int[] {1, 2}) {
            List<double[]> ax = ThreadCommunicator.map(np, c -> {
                Particles p = Particles.allocate(5000, 0);
                int cnt = 0;
                for (int i = c.rank(); i < start.length; i += np) {
                    p.pos()[3 * cnt] = start[i];
                    p.pos()[3 * cnt + 1] = 50;
                    p.pos()[3 * cnt + 2] = 50;
                    p.mass()[cnt] = 1;
                    p.id()[cnt] = i + 1;
                    p.type()[cnt] = 1;
                    cnt++;
                }
                p.setCounts(cnt, 0);
                Units units = Units.from(params);
                DomainDecomposition d = new DomainDecomposition(c, params, start.length);
                GravitySolver s = new GravitySolver(c, d, params, units, Softening.create(params), p, false,
                        start.length, null);
                s.initialDecomposition();
                s.setLongRange(LongRange.periodic(c, p, 16, box, units.g()));
                s.addForces(start.length);
                s.domainDecompositionCheck();
                s.computeAccelerations(0, 0.0);
                double[] out = new double[4];
                for (int q = 0; q < p.count(); q++) {
                    int i = p.id()[q] - 1;
                    out[2 * i] = p.gravAccel()[3 * q];
                    out[2 * i + 1] = p.gravPM()[3 * q];
                }
                return out;
            });
            double[] sum = new double[4];
            for (double[] a : ax) {
                for (int k = 0; k < 4; k++) {
                    sum[k] += a[k];
                }
            }
            for (int i = 0; i < 2; i++) {
                double sign = i == 0 ? -1 : 1; // the particle at 10 is pulled towards -x, through the boundary
                double tree = sum[2 * i] * sign;
                double total = (sum[2 * i] + sum[2 * i + 1]) * sign;
                System.out.printf(Locale.ROOT, "periodic pair np=%d: tree %.5f, total %.5f of Newton%n", np,
                        tree / newton, total / newton);
                assertEquals(newton, total, PERIODIC_PAIR_TOL * newton, "np=" + np + " particle " + i);
                assertTrue(tree > 0 && tree < 0.8 * newton, "np=" + np + ": the mesh must matter: " + tree / newton);
            }
        }
    }

    /**
     * Without a {@link LongRange} the solver gives bit for bit the recorded results: 16 particles,
     * criterion 1 (two passes), Omega0 0.3, OmegaLambda 0.7, h 0.7, non-comoving and comoving. The values were
     * recorded from an earlier version of this code: a change in them means that the results without PM have changed.
     */
    @Test
    void pmPathLeavesNoPmRunBitIdentical() throws Exception {
        int n = 16;
        for (boolean comoving : new boolean[] {false, true}) {
            Parameters params = cosmologyParams();
            Particles p = randomParticles(n);
            GravitySolver s = new GravitySolver(params, Units.from(params), Softening.create(params), p, comoving,
                    null);
            s.addForces(n);
            s.domainDecompositionCheck();
            s.computeAccelerations(0, comoving ? 0.5 : 0.0);
            double[] expected = comoving ? BASELINE_COMOVING : BASELINE_PLAIN;
            for (int i = 0; i < n; i++) {
                for (int k = 0; k < 3; k++) {
                    assertEquals(Double.doubleToRawLongBits(expected[4 * i + k]),
                            Double.doubleToRawLongBits(p.gravAccel()[3 * i + k]),
                            "comoving " + comoving + " gravAccel " + i + " " + k);
                }
                assertEquals(Double.doubleToRawLongBits(expected[4 * i + 3]), Double.doubleToRawLongBits(p.oldAcc()[i]),
                        "comoving " + comoving + " oldAcc " + i);
            }
        }
    }

    /** {@code gravAccel[0..2], oldAcc} per particle, non-comoving. */
    private static final double[] BASELINE_PLAIN = {
        -9189.598588392422, -4001.3204980843, -9845.950801818923, 0.32669023665379043,
        -6169.59763776478, -6695.384905526064, -768.586101188501, 0.21245156217111494,
        2559.7702131087403, 3465.4370975913253, 10328.898835467922, 0.26022251905286936,
        2701.4238387221735, -7138.248585859974, -6236.871553917154, 0.22918387642880525,
        6191.660936932894, 6421.324511351322, 837.8688280632254, 0.20832607188908453,
        -10078.477768415496, 15079.275824794076, 7740.163522015288, 0.4585250185721933,
        5062.880608251821, 1898.2273945993122, 5889.139624569678, 0.18589759451509502,
        -10347.887275512623, -2589.775634423098, 6303.775436765143, 0.2881034584474101,
        -1803.5559208899579, -4272.799478831713, -13274.05293591103, 0.32694498186504056,
        3025.6946679078396, -4895.681416121828, -4918.589062282951, 0.17603421009484488,
        8697.162477684473, -4436.487560444594, 12358.702336136252, 0.3662176379143215,
        -1696.802572859598, 5949.564571521156, -7552.938790617214, 0.22701868246969192,
        10157.059867784967, -7621.667924599436, 6565.781166526886, 0.3324018462234207,
        2545.899439133445, 7176.531484992631, -10278.656827571735, 0.29743983412371655,
        -1084.4361707168005, 8134.486992379436, 6707.285621927262, 0.2464427235708041,
        7564.23464529876, -2476.7823738806283, 2524.7026870131594, 0.194159898496305
    };

    /** As {@link #BASELINE_PLAIN}, comoving at a = 0.5. */
    private static final double[] BASELINE_COMOVING = {
        -9189.623096649237, -4001.3042618400823, -9845.954810874206, 0.32669014650658457,
        -6169.611260278978, -6695.408306421364, -768.5758296411834, 0.21245140057646816,
        2559.760420600364, 3465.4447292393, 10328.898482645878, 0.26022252033553966,
        2701.419913398626, -7138.272436024224, -6236.873410854788, 0.22918376626589956,
        6191.670750015521, 6421.3485471975155, 837.8782061170107, 0.20832591408035103,
        -10078.503101437922, 15079.296656975903, 7740.1633593107, 0.45852483585386183,
        5062.900653161957, 1898.2452372885257, 5889.164208050249, 0.18589737231890488,
        -10347.913053141332, -2589.7968978554795, 6303.792625292348, 0.2881032382888153,
        -1803.5665728430922, -4272.796624851984, -13274.064612977081, 0.3269449087948934,
        3025.711695690635, -4895.706625733746, -4918.6163351037085, 0.17603395119665094,
        8697.15833105733, -4436.510595336204, 12358.718625791891, 0.3662175302302109,
        -1696.816216486194, 5949.589302747184, -7552.9661476290175, 0.22701843765705407,
        10157.081449639216, -7621.665264716823, 6565.7623590203075, 0.3324018127541432,
        2545.918350669595, 7176.540076137733, -10278.682263623901, 0.2974396500817053,
        -1084.4413061519217, 8134.512212831195, 6707.298246318696, 0.24644254682708436,
        7564.258467184005, -2476.7941075505164, 2524.7042884914713, 0.19415973650939686
    };
}
