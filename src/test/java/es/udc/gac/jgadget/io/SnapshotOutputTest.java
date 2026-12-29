// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (io.c: savepositions, fill_write_buffer, write_file), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.io;

import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA;
import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA_MINUS1;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.ReduceOp;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.ParameterException;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.cosmology.Cosmology;
import es.udc.gac.jgadget.cosmology.DriftKickTables;
import es.udc.gac.jgadget.cosmology.Timeline;
import es.udc.gac.jgadget.domain.TestDistributions;
import es.udc.gac.jgadget.integrate.PmSteps;
import es.udc.gac.jgadget.particles.ParticleCodec;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.units.Units;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class SnapshotOutputTest {

    /** galaxy.param (Newtonian, SnapFormat 1, one file) writing into {@code dir}. */
    private static Parameters galaxy(Path dir) throws Exception {
        return ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.OutputDir, dir.toString());
    }

    /** One halo particle (type 1) with velocity {@code v} and acceleration {@code a} on every axis. */
    private static Particles one(double v, double a, int tiBeg, int tiEnd) {
        Particles p = Particles.allocate(1, 0);
        p.setCounts(1, 0);
        p.type()[0] = 1;
        p.id()[0] = 7;
        p.mass()[0] = 1.0;
        for (int k = 0; k < 3; k++) {
            p.pos()[k] = 0.5 + k;
            p.vel()[k] = v;
            p.gravAccel()[k] = a;
        }
        p.tiBegStep()[0] = tiBeg;
        p.tiEndStep()[0] = tiEnd;
        return p;
    }

    /** ICs of a run with only halo particles of variable mass. */
    private static IcInfo ics(Particles p) {
        return new IcInfo(new double[6], 0, p.count(), 0);
    }

    private static SnapshotFile read(Path dir, int number) throws Exception {
        return SnapshotFile.open(dir.resolve(String.format("snapshot_%03d", number)), 1);
    }

    @Test
    void newtonianVelocityIsPredictedToCurrentTime(@TempDir Path dir) throws Exception {
        Parameters params = galaxy(dir);
        Timeline tl = new Timeline(false, 0.0, 1.0, 0.01);
        Particles p = one(1.0, 2.0, 0, 100);

        // at the middle of the step there is no correction
        SnapshotOutput.write(params, p, ics(p), 0, 50, 0.5, null, tl);
        assertArrayEquals(new float[] {1, 1, 1}, read(dir, 0).readFloats(Block.VEL));

        // at the end of the step, half a kick: 1 + 2*0.5
        SnapshotOutput.write(params, p, ics(p), 1, 100, 1.0, null, tl);
        SnapshotFile f = read(dir, 1);
        assertArrayEquals(new float[] {2, 2, 2}, f.readFloats(Block.VEL));
        assertArrayEquals(new float[] {0.5f, 1.5f, 2.5f}, f.readFloats(Block.POS));
        assertEquals(1.0, f.header().time);
        assertEquals(0.0, f.header().redshift);
        // the particle itself is not changed
        assertEquals(1.0, p.vel()[0]);
    }

    @Test
    void headerCarriesParameterCosmology(@TempDir Path dir) throws Exception {
        Parameters params = ParameterFile.parse(TestResources.path("params/lcdm_gas.param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/lcdm_gas_littleendian.dat").toString())
                .withOverride(Param.OutputDir, dir.toString());
        LoadedIcs ics = IcLoader.load(params);
        // values that differ from those in the IC header, to tell where they come from
        params = params.withOverride(Param.BoxSize, "40000.0")
                .withOverride(Param.Omega0, "0.25")
                .withOverride(Param.OmegaLambda, "0.75")
                .withOverride(Param.HubbleParam, "0.65");
        Particles p = ics.particles();
        Timeline tl = Timeline.create(true, 0.090909091, 1.0);
        DriftKickTables tables = DriftKickTables.create(new Cosmology(0.25, 0.75, 0.1), tl, GAMMA);

        SnapshotOutput.write(params, p, IcInfo.of(ics), 3, 0, 0.25, tables, tl);
        GadgetHeader h = read(dir, 3).header();
        assertEquals(0.25, h.time);
        assertEquals(1 / 0.25 - 1, h.redshift);
        assertEquals(40000.0, h.boxSize);
        assertEquals(0.25, h.omega0);
        assertEquals(0.75, h.omegaLambda);
        assertEquals(0.65, h.hubbleParam);
        assertArrayEquals(ics.massTable(), h.mass);
        assertEquals(1, h.numFiles);
        assertArrayEquals(ics.header().npart, h.npart);
        assertEquals(0, h.flagSfr);
        assertEquals(0, h.flagCooling);
    }

    /** The mass table and the entropy flag of the header are those of the {@link IcInfo}, copied from the ICs. */
    @Test
    void headerTakesMassTableAndEntropyFlagFromIcInfo(@TempDir Path dir) throws Exception {
        Particles p = one(0, 0, 0, 0);
        GadgetHeader icHeader = new GadgetHeader();
        icHeader.flagEntropyInsteadU = 1;
        IcInfo info = IcInfo.of(new LoadedIcs(icHeader, p, new double[] {0, 3, 0, 0, 0, 0}, 7, 5));
        assertEquals(7, info.totNumPart());
        assertEquals(5, info.totNumGas());

        SnapshotOutput.write(galaxy(dir), p, info, 0, 0, 0.0, null, NEWTON);
        assertEquals(1, read(dir, 0).header().flagEntropyInsteadU);
        assertArrayEquals(new double[] {0, 3, 0, 0, 0, 0}, read(dir, 0).header().mass);
        // a resumed run: the same conditions with the flag at 0
        SnapshotOutput.write(galaxy(dir), p, new IcInfo(info.massTable(), 0, 1, 0), 1, 0, 0.0, null, NEWTON);
        assertEquals(0, read(dir, 1).header().flagEntropyInsteadU);
    }

    @Test
    void comovingVelocityHasSqrtA3inv(@TempDir Path dir) throws Exception {
        Parameters params = galaxy(dir);
        Timeline tl = Timeline.create(true, 0.25, 1.0);
        DriftKickTables tables = DriftKickTables.create(new Cosmology(1.0, 0.0, 0.1), tl, GAMMA);
        int tiBeg = 1 << 20;
        int tiEnd = 1 << 22;
        int tiCurrent = 1 << 21;
        Particles p = one(1.0, 2.0, tiBeg, tiEnd);

        SnapshotOutput.write(params, p, ics(p), 0, tiCurrent, 0.5, tables, tl);
        double dtGravKick = tables.gravKickFactor(tiBeg, tiCurrent)
                - tables.gravKickFactor(tiBeg, (tiBeg + tiEnd) / 2);
        float expected = (float) ((float) (1.0 + 2.0 * dtGravKick) * Math.sqrt(8));
        assertArrayEquals(new float[] {expected, expected, expected}, read(dir, 0).readFloats(Block.VEL));

        // at the middle of the step only the factor sqrt(a3inv) = sqrt(8) remains
        Particles mid = one(1.0, 2.0, 0, 2 * tiCurrent);
        SnapshotOutput.write(params, mid, ics(mid), 1, tiCurrent, 0.5, tables, tl);
        float s = (float) Math.sqrt(8);
        assertArrayEquals(new float[] {s, s, s}, read(dir, 1).readFloats(Block.VEL));
    }

    /**
     * Without PM the velocity of a non-gas particle is stored in C's {@code fp}, a {@code float*}, by two
     * statements, {@code fp = Vel + GravAccel*dt} and {@code fp *= sqrt(a3inv)} (io.c:228-242), so it is rounded
     * to float32 twice.
     */
    @Test
    void comovingVelocityOfNonGasIsRoundedAfterEachStatement(@TempDir Path dir) throws Exception {
        Parameters params = galaxy(dir);
        Timeline tl = Timeline.create(true, 0.25, 1.0);
        DriftKickTables tables = DriftKickTables.create(new Cosmology(1.0, 0.0, 0.1), tl, GAMMA);
        int tiBeg = 1 << 20;
        int tiEnd = 1 << 22;
        int tiCurrent = 1 << 21;
        double v = 1.2;
        double a = 3.4;
        Particles p = one(v, a, tiBeg, tiEnd);

        SnapshotOutput.write(params, p, ics(p), 0, tiCurrent, 0.5, tables, tl);
        double dtGravKick = tables.gravKickFactor(tiBeg, tiCurrent)
                - tables.gravKickFactor(tiBeg, (tiBeg + tiEnd) / 2);
        float stored = (float) (v + a * dtGravKick);
        float expected = (float) (stored * Math.sqrt(8));
        float once = (float) ((v + a * dtGravKick) * Math.sqrt(8));
        assertTrue(expected != once, "the test values must tell two roundings from one");
        assertArrayEquals(new float[] {expected, expected, expected}, read(dir, 0).readFloats(Block.VEL));
    }

    // ---- the PM kick (io.c:155-161 and 231-239) ----

    /** As {@link #one} with the PM acceleration {@code pm} on every axis. */
    private static Particles onePm(double v, double a, double pm, int tiBeg, int tiEnd) {
        Particles p = one(v, a, tiBeg, tiEnd);
        for (int k = 0; k < 3; k++) {
            p.gravPM()[k] = pm;
        }
        return p;
    }

    @Test
    void snapshotVelocityIncludesPmKick(@TempDir Path dir) throws Exception {
        Parameters params = galaxy(dir);
        // comoving: (vel + acc*dtG + pm*dtPm) * sqrt(a3inv), with a = 0.5 so sqrt(a3inv) = sqrt(8)
        Timeline tl = Timeline.create(true, 0.25, 1.0);
        DriftKickTables tables = DriftKickTables.create(new Cosmology(1.0, 0.0, 0.1), tl, GAMMA);
        PmSteps pm = new PmSteps(tl, tables);
        pm.advance(0, 1.5 * (1 << 27) * tl.timebaseInterval());
        int pmEnd = pm.endStep();
        int tiBeg = 1 << 20;
        int tiEnd = 1 << 22;
        int tiCurrent = 1 << 21;
        Particles p = onePm(1.0, 2.0, 3.0, tiBeg, tiEnd);

        SnapshotOutput.write(params, p, ics(p), 0, tiCurrent, pm, 0.5, tables, tl);
        double dtG = tables.gravKickFactor(tiBeg, tiCurrent) - tables.gravKickFactor(tiBeg, (tiBeg + tiEnd) / 2);
        double dtPm = tables.gravKickFactor(0, tiCurrent) - tables.gravKickFactor(0, pmEnd / 2);
        assertTrue(dtPm != 0);
        // io.c:231-239: fp is a float*, so a float32 store follows each of the three statements
        float g = (float) (1.0 + 2.0 * dtG);
        float gp = (float) (g + 3.0 * dtPm);
        float expected = (float) (gp * Math.sqrt(8));
        float withoutPm = (float) (g * Math.sqrt(8));
        assertTrue(expected != withoutPm);
        assertArrayEquals(new float[] {expected, expected, expected}, read(dir, 0).readFloats(Block.VEL));

        // no PM state: no PM term, whatever the particles' gravPM
        SnapshotOutput.write(params, p, ics(p), 1, tiCurrent, 0.5, tables, tl);
        assertArrayEquals(new float[] {withoutPm, withoutPm, withoutPm}, read(dir, 1).readFloats(Block.VEL));
        // the particle itself is not changed
        assertEquals(1.0, p.vel()[0]);
        assertEquals(3.0, p.gravPM()[0]);
    }

    /**
     * Newtonian with interval 0.25, tiCurrent 6 strictly inside the PM step [0, 8] (middle 4, dt_gravkick_pm =
     * 0.5) and the particle step [0, 16] (middle 8, dt_gravkick = -0.5): 1 + 2*(-0.5) + 3*0.5 = 1.5.
     */
    @Test
    void snapshotVelocityWithPmAtOutputTimeInsideAPmStep(@TempDir Path dir) throws Exception {
        Parameters params = galaxy(dir);
        Timeline tl = new Timeline(false, 0.0, 1.0, 0.25);
        PmSteps pm = new PmSteps(tl, null);
        pm.advance(0, 8 * 0.25);
        assertEquals(8, pm.endStep());
        Particles p = onePm(1.0, 2.0, 3.0, 0, 16);

        SnapshotOutput.write(params, p, ics(p), 0, 6, pm, 1.5, null, tl);
        assertArrayEquals(new float[] {1.5f, 1.5f, 1.5f}, read(dir, 0).readFloats(Block.VEL));
        // at the middle of the PM step only the gravity kick remains: 1 + 2*(4 - 8)*0.25 + 0 = -1
        SnapshotOutput.write(params, p, ics(p), 1, 4, pm, 1.0, null, tl);
        assertArrayEquals(new float[] {-1f, -1f, -1f}, read(dir, 1).readFloats(Block.VEL));
        // no PM state: 1 + 2*(6 - 8)*0.25 = 0
        SnapshotOutput.write(params, p, ics(p), 2, 6, 1.5, null, tl);
        assertArrayEquals(new float[] {0f, 0f, 0f}, read(dir, 2).readFloats(Block.VEL));
    }

    /**
     * The PM kick cancels most of the short-range velocity, so the float32 store after the first statement
     * (about 0.008 for a value near 123457) leaves a visible error in the small result: the C chain
     * {@code fp = Vel + GravAccel*dt; fp += GravPM*dt_gravkick_pm} with float stores differs from the all-double
     * sum. Newtonian, interval 0.25, tiCurrent 6 in the PM step [0, 8] (dt_gravkick_pm = 0.5) and the particle
     * step [0, 16] (dt_gravkick = -0.5).
     */
    @Test
    void pmKickThatCancelsTheShortRangeVelocityKeepsTheFloatStores(@TempDir Path dir) throws Exception {
        Parameters params = galaxy(dir);
        Timeline tl = new Timeline(false, 0.0, 1.0, 0.25);
        PmSteps pm = new PmSteps(tl, null);
        pm.advance(0, 8 * 0.25);
        Particles p = onePm(123456.789, 0.3, -246913.4, 0, 16);

        SnapshotOutput.write(params, p, ics(p), 0, 6, pm, 1.5, null, tl);

        float first = (float) (123456.789 + 0.3 * -0.5);
        float second = (float) (first + -246913.4 * 0.5);
        float expected = (float) (second * 1.0);
        float allDouble = (float) ((123456.789 + 0.3 * -0.5) + -246913.4 * 0.5);
        assertTrue(expected != allDouble, "the test values must tell the float chain from the double sum");
        assertArrayEquals(new float[] {expected, expected, expected}, read(dir, 0).readFloats(Block.VEL));
    }

    /** The collective path (2 ranks, each with its own particles) converts with the PM kick as the serial one. */
    @Test
    void collectiveWriteIncludesPmKick(@TempDir Path dir) throws Exception {
        Parameters params = galaxy(dir);
        Timeline tl = new Timeline(false, 0.0, 1.0, 0.25);
        PmSteps pm = new PmSteps(tl, null);
        pm.advance(0, 8 * 0.25);
        Particles global = onePm(1.0, 2.0, 3.0, 0, 16);
        ThreadCommunicator.run(2, c -> {
            Particles mine = c.rank() == 0 ? onePm(1.0, 2.0, 3.0, 0, 16) : onePm(2.0, 0.0, -2.0, 0, 16);
            mine.id()[0] = 7 + c.rank();
            SnapshotOutput.write(c, params, mine, ics(global), 0, 6, pm, 1.5, null, tl);
        });
        // rank 0: 1.5; rank 1: 2 + 0 + (-2)*0.5 = 1
        assertArrayEquals(new float[] {1.5f, 1.5f, 1.5f, 1f, 1f, 1f}, read(dir, 0).readFloats(Block.VEL));
    }

    // ---- periodic wrapping of the positions (io.c:177-202) ----

    /** {@link #one} with the position {@code (x, x, x)}. */
    private static Particles at(double x) {
        Particles p = one(0.0, 0.0, 0, 0);
        for (int k = 0; k < 3; k++) {
            p.pos()[k] = x;
        }
        return p;
    }

    private static Parameters box50000(Path dir, int periodic) throws Exception {
        return galaxy(dir).withOverride(Param.PeriodicBoundariesOn, Integer.toString(periodic))
                .withOverride(Param.BoxSize, "50000");
    }

    /**
     * C wraps {@code fp[k]}, a float: the position is narrowed first, so 49999.999999 is 50000f and goes to 0, and
     * each {@code +=}/{@code -=} stores a float32 (-1e-9 + 50000 is 50000f, then 0).
     */
    @Test
    void periodicSnapshotWrapsPositions(@TempDir Path dir) throws Exception {
        double[] x = {-1, 50000, 49999.999999, -1e-9, 100001, -100001, 12.5};
        float[] wrapped = {49999f, 0f, 0f, 0f, 1f, 49999f, 12.5f};
        for (int n = 0; n < x.length; n++) {
            Particles p = at(x[n]);
            SnapshotOutput.write(box50000(dir, 1), p, ics(p), n, 0, 0.0, null, NEWTON);
            float w = wrapped[n];
            assertArrayEquals(new float[] {w, w, w}, read(dir, n).readFloats(Block.POS), "x = " + x[n]);
            // the particle itself is not changed
            assertEquals(x[n], p.pos()[0]);
        }
    }

    @Test
    void nonPeriodicSnapshotKeepsPositions(@TempDir Path dir) throws Exception {
        Particles p = at(-1);
        SnapshotOutput.write(box50000(dir, 0), p, ics(p), 0, 0, 0.0, null, NEWTON);
        assertArrayEquals(new float[] {-1f, -1f, -1f}, read(dir, 0).readFloats(Block.POS));
    }

    @Test
    void collectiveWriteWrapsPositions(@TempDir Path dir) throws Exception {
        Parameters params = box50000(dir, 1);
        IcInfo ics = ics(at(0));
        ThreadCommunicator.run(2, c -> SnapshotOutput.write(c, params, at(c.rank() == 0 ? -1 : 50002), ics, 0, 0,
                0.0, null, NEWTON));
        assertArrayEquals(new float[] {49999f, 49999f, 49999f, 2f, 2f, 2f}, read(dir, 0).readFloats(Block.POS));
    }

    // ---- gas with PM (io.c:209-242) ----

    /**
     * One component of a gas VEL of a TreePM run as io.c:209-242 writes it through a {@code float*}. {@code mode} 0
     * is C; 1 omits the PM kick, 2 adds it before the hydro kick, 3, 4 and 5 skip the float store of the first,
     * second and third statement.
     */
    private static float gasPmVelModel(double vel, double acc, double hyd, double pm, double dtg, double dth,
            double dtpm, double s, int mode) {
        double vk = vel + acc * dtg;
        if (mode != 3) {
            vk = (float) vk;
        }
        if (mode == 2) {
            vk = (float) (vk + pm * dtpm);
        }
        vk = vk + hyd * dth;
        if (mode != 4) {
            vk = (float) vk;
        }
        if (mode != 1 && mode != 2) {
            vk = vk + pm * dtpm;
            if (mode != 5) {
                vk = (float) vk;
            }
        }
        return (float) (vk * s);
    }

    /**
     * Comoving, with the hydro kick nearly cancelling {@code v1} and the PM kick nearly cancelling {@code v2}, so
     * every store shows in the result (checked on the data for each wrong variant). np 2 writes the bytes of np 1.
     */
    @Test
    void gasVelocityIncludesLongRangeKick(@TempDir Path dir) throws Exception {
        int n = 64;
        Timeline tl = Timeline.create(true, 0.25, 1.0);
        DriftKickTables tables = DriftKickTables.create(new Cosmology(1.0, 0.0, 0.1), tl, GAMMA);
        PmSteps pm = new PmSteps(tl, tables);
        pm.advance(0, 1.5 * (1 << 27) * tl.timebaseInterval());
        int tiBeg = 1048577;
        int tiEnd = 4194306;
        int tiCurrent = 2200001;
        int mid = (tiBeg + tiEnd) / 2;
        double dtg = tables.gravKickFactor(tiBeg, tiCurrent) - tables.gravKickFactor(tiBeg, mid);
        double dth = tables.hydroKickFactor(tiBeg, tiCurrent) - tables.hydroKickFactor(tiBeg, mid);
        double dtpm = pm.gravKickPm(tiCurrent);
        double time = tl.time(tiCurrent);
        double s = Math.sqrt(1 / (time * time * time));
        java.util.Random rnd = new java.util.Random(91827L);
        Particles p = Particles.allocate(n, n);
        p.setCounts(n, n);
        float[] expected = new float[3 * n];
        int[] differs = new int[6];
        for (int i = 0; i < n; i++) {
            p.type()[i] = 0;
            p.id()[i] = i + 1;
            p.mass()[i] = 1.0;
            p.tiBegStep()[i] = tiBeg;
            p.tiEndStep()[i] = tiEnd;
            p.entropy()[i] = 1.0;
            p.density()[i] = 1.0;
            p.hsml()[i] = 1.0;
            for (int k = 0; k < 3; k++) {
                int j = 3 * i + k;
                double vel = 2 * rnd.nextDouble() - 1;
                double acc = 2 * rnd.nextDouble() - 1;
                double v1 = vel + acc * dtg;
                double hyd = -v1 / dth * (1 + 1e-3 * rnd.nextDouble());
                double v2 = v1 + hyd * dth;
                double grav = -v2 / dtpm * (1 + 1e-3 * rnd.nextDouble());
                p.vel()[j] = vel;
                p.gravAccel()[j] = acc;
                p.hydroAccel()[j] = hyd;
                p.gravPM()[j] = grav;
                expected[j] = gasPmVelModel(vel, acc, hyd, grav, dtg, dth, dtpm, s, 0);
                for (int mode = 1; mode < differs.length; mode++) {
                    if (gasPmVelModel(vel, acc, hyd, grav, dtg, dth, dtpm, s, mode) != expected[j]) {
                        differs[mode]++;
                    }
                }
            }
        }
        for (int mode = 1; mode < differs.length; mode++) {
            assertTrue(differs[mode] > 0, "wrong variant " + mode + " must differ from C on this data");
        }
        Parameters params = galaxy(dir);
        SnapshotOutput.write(params, p, ics(p), 0, tiCurrent, pm, time, tables, tl);
        assertArrayEquals(expected, read(dir, 0).readFloats(Block.VEL));

        Path d2 = Files.createDirectories(dir.resolve("np2"));
        int[] all = java.util.stream.IntStream.range(0, n).toArray();
        Parameters params2 = galaxy(d2);
        IcInfo ics = ics(p);
        ThreadCommunicator.run(2, c -> SnapshotOutput.write(c, params2, slice(p, c.rank() == 0
                ? java.util.Arrays.copyOfRange(all, 0, 40) : java.util.Arrays.copyOfRange(all, 40, n)), ics, 0,
                tiCurrent, pm, time, tables, tl));
        assertArrayEquals(Files.readAllBytes(dir.resolve("snapshot_000")),
                Files.readAllBytes(d2.resolve("snapshot_000")));
    }

    @Test
    void idsWrittenAsUnsigned(@TempDir Path dir) throws Exception {
        Parameters params = galaxy(dir);
        Particles p = one(0.0, 0.0, 0, 0);
        p.id()[0] = -2;
        SnapshotOutput.write(params, p, ics(p), 0, 0, 0.0, null, new Timeline(false, 0.0, 1.0, 0.01));
        int[] ids = read(dir, 0).readIds();
        assertEquals(4294967294L, Integer.toUnsignedLong(ids[0]));
    }

    // ---- collective writing (savepositions / write_file) ----

    private static final Timeline NEWTON = new Timeline(false, 0.0, 1.0, 0.01);

    /** galaxy.param with the galaxy ICs, writing into {@code dir}. */
    private static Parameters galaxyIc(Path dir) throws Exception {
        return galaxy(dir).withOverride(Param.InitCondFile,
                TestResources.path("ics/galaxy_littleendian.dat").toString());
    }

    /** A copy of the particles of {@code src} at {@code idx} (gas indices first, as in {@code src}). */
    private static Particles slice(Particles src, int[] idx) {
        int gas = 0;
        for (int g : idx) {
            if (src.type()[g] == 0) {
                gas++;
            }
        }
        Particles p = Particles.allocate(idx.length, gas);
        p.setCounts(idx.length, gas);
        for (int i = 0; i < idx.length; i++) {
            int g = idx[i];
            System.arraycopy(src.pos(), 3 * g, p.pos(), 3 * i, 3);
            System.arraycopy(src.vel(), 3 * g, p.vel(), 3 * i, 3);
            System.arraycopy(src.gravAccel(), 3 * g, p.gravAccel(), 3 * i, 3);
            System.arraycopy(src.gravPM(), 3 * g, p.gravPM(), 3 * i, 3);
            p.mass()[i] = src.mass()[g];
            p.id()[i] = src.id()[g];
            p.type()[i] = src.type()[g];
            p.tiBegStep()[i] = src.tiBegStep()[g];
            p.tiEndStep()[i] = src.tiEndStep()[g];
            if (src.type()[g] == 0) {
                p.entropy()[i] = src.entropy()[g];
                p.density()[i] = src.density()[g];
                p.hsml()[i] = src.hsml()[g];
                System.arraycopy(src.hydroAccel(), 3 * g, p.hydroAccel(), 3 * i, 3);
            }
        }
        return p;
    }

    /** The C read_ic distribution of the ICs over {@code np} ranks (global indices per rank). */
    private static int[][] cStyle(LoadedIcs ics, int np) {
        int[][] d = new int[np][];
        for (int r = 0; r < np; r++) {
            d[r] = TestDistributions.cStyle(ics, r, np);
        }
        return d;
    }

    /** Every rank r writes snapshot 0 from the particles {@code dist[r]} of {@code global}. */
    private static void writeOn(int[][] dist, Parameters params, IcInfo ics, Particles global, int tiCurrent,
            double time) {
        ThreadCommunicator.run(dist.length, c -> SnapshotOutput.write(c, params, slice(global, dist[c.rank()]),
                ics, 0, tiCurrent, time, null, NEWTON));
    }

    /** The serial path: snapshot 0 of all of {@code global} in its order, as bytes. */
    private static byte[] serialBytes(Path dir, Parameters params, IcInfo ics, Particles global, int tiCurrent,
            double time) throws Exception {
        Path sdir = Files.createDirectories(dir.resolve("serial"));
        SnapshotOutput.write(params.withOverride(Param.OutputDir, sdir.toString()), global, ics, 0, tiCurrent, time,
                null, NEWTON);
        return Files.readAllBytes(sdir.resolve("snapshot_000"));
    }

    /** IDs of the file written by tasks {@code [from..to]}: per type, the tasks' particles in task order. */
    private static int[] expectedIds(Particles global, int[][] dist, int from, int to) {
        List<Integer> ids = new ArrayList<>();
        for (int t = 0; t < 6; t++) {
            for (int task = from; task <= to; task++) {
                for (int g : dist[task]) {
                    if (global.type()[g] == t) {
                        ids.add(global.id()[g]);
                    }
                }
            }
        }
        return ids.stream().mapToInt(Integer::intValue).toArray();
    }

    private static int[] typeCounts(Particles global, int[][] dist, int from, int to) {
        int[] n = new int[6];
        for (int task = from; task <= to; task++) {
            for (int g : dist[task]) {
                n[global.type()[g]]++;
            }
        }
        return n;
    }

    private static void assertFileOfGroup(Path file, Particles global, int[][] dist, int from, int to, int numFiles)
            throws Exception {
        SnapshotFile f = SnapshotFile.open(file, 1);
        GadgetHeader h = f.header();
        assertArrayEquals(typeCounts(global, dist, from, to), h.npart);
        int[] tot = typeCounts(global, dist, 0, dist.length - 1);
        for (int t = 0; t < 6; t++) {
            assertEquals(tot[t], h.npartTotal[t]);
        }
        assertEquals(numFiles, h.numFiles);
        assertArrayEquals(expectedIds(global, dist, from, to), f.readIds());
    }

    @Test
    void parallelWriteEqualsSerialWrite(@TempDir Path dir) throws Exception {
        Parameters params = galaxyIc(dir);
        LoadedIcs ics = IcLoader.load(params);
        Particles global = ics.particles();
        byte[] serial = serialBytes(dir, params, IcInfo.of(ics), global, 0, 0.0);
        for (int np = 1; np <= 4; np++) {
            Path out = Files.createDirectories(dir.resolve("np" + np));
            writeOn(cStyle(ics, np), params.withOverride(Param.OutputDir, out.toString()), IcInfo.of(ics), global, 0,
                    0.0);
            assertArrayEquals(serial, Files.readAllBytes(out.resolve("snapshot_000")), "np=" + np);
        }
    }

    @Test
    void snapshotMatchesSerialConversion(@TempDir Path dir) throws Exception {
        Parameters params = galaxyIc(dir);
        LoadedIcs ics = IcLoader.load(params);
        Particles global = ics.particles();
        for (int i = 0; i < global.count(); i++) {
            for (int k = 0; k < 3; k++) {
                global.gravAccel()[3 * i + k] = 0.01 * ((i + k) % 11) - 0.05;
            }
            global.tiBegStep()[i] = 10 * (i % 5);
            global.tiEndStep()[i] = global.tiBegStep()[i] + 40 + 20 * (i % 3);
        }
        int tiCurrent = 90;
        double time = tiCurrent * NEWTON.timebaseInterval();
        byte[] serial = serialBytes(dir, params, IcInfo.of(ics), global, tiCurrent, time);
        // the conversion really changes the velocities
        Path sfile = dir.resolve("serial/snapshot_000");
        float[] vel = SnapshotFile.open(sfile, 1).readFloats(Block.VEL);
        assertFalse(vel[0] == (float) global.vel()[0] && vel[3] == (float) global.vel()[3]);

        Path out = Files.createDirectories(dir.resolve("np3"));
        writeOn(cStyle(ics, 3), params.withOverride(Param.OutputDir, out.toString()), IcInfo.of(ics), global,
                tiCurrent, time);
        assertArrayEquals(serial, Files.readAllBytes(out.resolve("snapshot_000")));
    }

    @Test
    void gasTravelsWithItsFields(@TempDir Path dir) throws Exception {
        Parameters params = galaxy(dir).withOverride(Param.InitCondFile,
                TestResources.path("ics/gassphere_littleendian.dat").toString());
        LoadedIcs ics = IcLoader.load(params);
        Particles global = ics.particles();
        for (int i = 0; i < global.gasCount(); i++) {
            global.density()[i] = 1 + 0.5 * i;
            global.hsml()[i] = 2 + 0.25 * i;
        }
        byte[] serial = serialBytes(dir, params, IcInfo.of(ics), global, 0, 0.0);
        Path out = Files.createDirectories(dir.resolve("np3"));
        writeOn(cStyle(ics, 3), params.withOverride(Param.OutputDir, out.toString()), IcInfo.of(ics), global, 0, 0.0);
        assertArrayEquals(serial, Files.readAllBytes(out.resolve("snapshot_000")));
    }

    @Test
    void gasBlocksWrittenAtNp2EqualNp1(@TempDir Path dir) throws Exception {
        Parameters params = galaxy(dir).withOverride(Param.InitCondFile,
                TestResources.path("ics/gassphere_littleendian.dat").toString());
        LoadedIcs ics = IcLoader.load(params);
        Particles global = ics.particles();
        for (int i = 0; i < global.gasCount(); i++) {
            global.entropy()[i] = 3 + 0.125 * i;
            global.density()[i] = 1 + 0.5 * i;
            global.hsml()[i] = 2 + 0.25 * i;
            for (int k = 0; k < 3; k++) {
                global.hydroAccel()[3 * i + k] = 0.5 * i + k;
            }
        }
        Path d1 = Files.createDirectories(dir.resolve("np1"));
        writeOn(cStyle(ics, 1), params.withOverride(Param.OutputDir, d1.toString()), IcInfo.of(ics), global, 0, 0.0);
        Path d2 = Files.createDirectories(dir.resolve("np2"));
        writeOn(cStyle(ics, 2), params.withOverride(Param.OutputDir, d2.toString()), IcInfo.of(ics), global, 0, 0.0);
        byte[] one = Files.readAllBytes(d1.resolve("snapshot_000"));
        assertArrayEquals(one, Files.readAllBytes(d2.resolve("snapshot_000")));

        SnapshotFile f = SnapshotFile.open(d2.resolve("snapshot_000"), 1);
        int ngas = global.gasCount();
        assertTrue(ngas > 0);
        assertEquals(ngas, f.header().npart[0]);
        float[] u = f.readFloats(Block.U);
        float[] rho = f.readFloats(Block.RHO);
        float[] hsml = f.readFloats(Block.HSML);
        assertEquals(ngas, u.length);
        int[] ids = f.readIds();
        for (int j = 0; j < ngas; j++) {
            int g = -1;
            for (int i = 0; i < global.gasCount(); i++) {
                if (global.id()[i] == ids[j]) {
                    g = i;
                }
            }
            assertEquals((float) (global.entropy()[g] / GAMMA_MINUS1
                    * Math.pow(global.density()[g], GAMMA_MINUS1)), u[j]);
            assertEquals((float) global.density()[g], rho[j]);
            assertEquals((float) global.hsml()[g], hsml[j]);
        }
    }

    /** Gas-only particles with hand-set entropy (A) and density; hsml = 2 + i. */
    private static Particles gas(double[] a, double[] rho) {
        int n = a.length;
        Particles p = Particles.allocate(n, n);
        p.setCounts(n, n);
        for (int i = 0; i < n; i++) {
            p.type()[i] = 0;
            p.id()[i] = i + 1;
            p.mass()[i] = 1.0;
            p.entropy()[i] = a[i];
            p.density()[i] = rho[i];
            p.hsml()[i] = 2 + i;
        }
        return p;
    }

    private static float expectedU(double a, double rho, double a3inv, double minEgy) {
        return (float) Math.max(minEgy, a / GAMMA_MINUS1 * Math.pow(rho * a3inv, GAMMA_MINUS1));
    }

    @Test
    void uIsRecomputedFromEntropyAndDensity(@TempDir Path dir) throws Exception {
        double[] a = {3.5, 0.25, 7.0, 1e-9};
        double[] rho = {2.0, 0.5, 11.0, 1e-9};
        Particles p = gas(a, rho);
        Timeline tl = new Timeline(false, 0.0, 1.0, 0.01);
        SnapshotOutput.write(galaxy(dir), p, ics(p), 0, 0, 1.0, null, tl);
        float[] u = read(dir, 0).readFloats(Block.U);
        for (int i = 0; i < a.length; i++) {
            assertEquals(expectedU(a[i], rho[i], 1, 0), u[i]);
        }

        // np 2 and np 1 are byte-identical
        Path d1 = Files.createDirectories(dir.resolve("np1"));
        Path d2 = Files.createDirectories(dir.resolve("np2"));
        IcInfo ics = ics(p);
        writeOn(new int[][] {{0, 1, 2, 3}}, galaxy(d1), ics, p, 0, 1.0);
        writeOn(new int[][] {{0, 1}, {2, 3}}, galaxy(d2), ics, p, 0, 1.0);
        assertArrayEquals(Files.readAllBytes(d1.resolve("snapshot_000")),
                Files.readAllBytes(d2.resolve("snapshot_000")));
    }

    @Test
    void minEgySpecFloorsU(@TempDir Path dir) throws Exception {
        Particles p = gas(new double[] {1e-12, 5.0}, new double[] {1.0, 1.0});
        Parameters params = galaxy(dir).withOverride(Param.MinGasTemp, "1000");
        double minEgy = Units.from(params).minEgySpec();
        assertTrue(minEgy > 0);
        SnapshotOutput.write(params, p, ics(p), 0, 0, 1.0, null, new Timeline(false, 0.0, 1.0, 0.01));
        float[] u = read(dir, 0).readFloats(Block.U);
        assertEquals((float) minEgy, u[0]);
        assertEquals(expectedU(5.0, 1.0, 1, minEgy), u[1]);
    }

    @Test
    void comovingUsesA3inv(@TempDir Path dir) throws Exception {
        Particles p = gas(new double[] {3.5}, new double[] {2.0});
        Parameters params = galaxy(dir);
        Timeline tl = Timeline.create(true, 0.090909091, 1.0);
        DriftKickTables tables = DriftKickTables.create(new Cosmology(0.25, 0.75, 0.1), tl, GAMMA);
        SnapshotOutput.write(params, p, ics(p), 0, 0, 0.5, tables, tl);
        assertEquals(expectedU(3.5, 2.0, 1 / (0.5 * 0.5 * 0.5), 0), read(dir, 0).readFloats(Block.U)[0]);
        assertEquals(8.0, 1 / (0.5 * 0.5 * 0.5));
    }

    @Test
    void rhoAndHsmlAreWritten(@TempDir Path dir) throws Exception {
        Particles p = gas(new double[] {3.5, 1.0}, new double[] {2.25, 0.125});
        SnapshotOutput.write(galaxy(dir), p, ics(p), 0, 0, 1.0, null, new Timeline(false, 0.0, 1.0, 0.01));
        SnapshotFile f = read(dir, 0);
        assertArrayEquals(new float[] {2.25f, 0.125f}, f.readFloats(Block.RHO));
        assertArrayEquals(new float[] {2f, 3f}, f.readFloats(Block.HSML));
    }

    /**
     * Two gas particles and one halo particle with different step intervals (odd tiBeg+tiEnd sums, so the integer
     * midpoint matters), velocities, gravity and hydro accelerations.
     */
    private static Particles kicked(int[] tiBeg, int[] tiEnd) {
        Particles p = Particles.allocate(3, 2);
        p.setCounts(3, 2);
        double[][] vel = {{0.3, -0.2, 0.1}, {-0.15, 0.4, 0.25}, {0.05, 0.6, -0.35}};
        double[][] acc = {{0.7, 0.2, -0.5}, {-0.3, 0.9, 0.4}, {0.45, -0.65, 0.15}};
        double[][] hyd = {{-0.35, 0.8, 0.6}, {0.55, -0.25, 0.7}};
        for (int i = 0; i < 3; i++) {
            p.type()[i] = (byte) (i < 2 ? 0 : 1);
            p.id()[i] = i + 1;
            p.mass()[i] = 1.0;
            p.tiBegStep()[i] = tiBeg[i];
            p.tiEndStep()[i] = tiEnd[i];
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * i + k] = i + 0.25 * k;
                p.vel()[3 * i + k] = vel[i][k];
                p.gravAccel()[3 * i + k] = acc[i][k];
                if (i < 2) {
                    p.hydroAccel()[3 * i + k] = hyd[i][k];
                }
            }
            if (i < 2) {
                p.entropy()[i] = 1.5 + i;
                p.density()[i] = 2.0 + i;
                p.hsml()[i] = 0.5;
            }
        }
        return p;
    }

    /**
     * One component of a gas VEL as io.c:209-246 writes it through a {@code float*}: three stores,
     * {@code fp = Vel + GravAccel*dtg}, {@code fp += HydroAccel*dth}, {@code fp *= sqrt(a3inv)}. {@code mode} 0 is C;
     * the others are the wrong variants the tests must tell apart: 1 rounds once at the end, 2 skips the first
     * store, 3 skips the second one.
     */
    private static float gasVelModel(double vel, double acc, double hyd, double dtg, double dth, double s, int mode) {
        switch (mode) {
            case 1:
                return (float) ((vel + acc * dtg + hyd * dth) * s);
            case 2: {
                double vk = vel + acc * dtg;
                vk = (float) (vk + hyd * dth);
                return (float) (vk * s);
            }
            case 3: {
                double vk = (float) (vel + acc * dtg);
                vk = vk + hyd * dth;
                return (float) (vk * s);
            }
            default: {
                double vk = (float) (vel + acc * dtg);
                vk = (float) (vk + hyd * dth);
                return (float) (vk * s);
            }
        }
    }

    /** Expected float VEL of {@link #kicked}: the gas as {@link #gasVelModel}, the halo with two float stores. */
    private static float[] expectedKickedVel(Particles p, double[] dtg, double[] dth, double sqrtA3inv) {
        float[] e = new float[9];
        for (int i = 0; i < 3; i++) {
            for (int k = 0; k < 3; k++) {
                if (i < 2) {
                    e[3 * i + k] = gasVelModel(p.vel()[3 * i + k], p.gravAccel()[3 * i + k], p.hydroAccel()[3 * i + k],
                            dtg[i], dth[i], sqrtA3inv, 0);
                } else {
                    float v = (float) (p.vel()[3 * i + k] + p.gravAccel()[3 * i + k] * dtg[i]);
                    e[3 * i + k] = (float) (v * sqrtA3inv);
                }
            }
        }
        return e;
    }

    /**
     * Gas particles whose hydro kick nearly cancels the gravity kick ({@code |v2| << |v1|}), so the float32 store of
     * {@code v1} shows in the result: the written VEL is C's three float stores, and the single-rounding variant and
     * the variants that skip the first or the second store give different floats (checked here on the data, so the
     * test cannot lose its power silently). Skipping the last store is not observable: the writer casts to float.
     */
    private void assertThreeFloatStores(Path dir, boolean comoving) throws Exception {
        int n = 64;
        Timeline tl = comoving ? Timeline.create(true, 0.25, 1.0) : NEWTON;
        DriftKickTables tables = comoving
                ? DriftKickTables.create(new Cosmology(1.0, 0.0, 0.1), tl, GAMMA) : null;
        int tiBeg = comoving ? 1048577 : 3;
        int tiEnd = comoving ? 4194306 : 8;
        int tiCurrent = comoving ? 2200001 : 9;
        int mid = (tiBeg + tiEnd) / 2;
        double dtg = comoving ? tables.gravKickFactor(tiBeg, tiCurrent) - tables.gravKickFactor(tiBeg, mid)
                : (tiCurrent - mid) * tl.timebaseInterval();
        double dth = comoving ? tables.hydroKickFactor(tiBeg, tiCurrent) - tables.hydroKickFactor(tiBeg, mid) : dtg;
        double time = comoving ? tl.time(tiCurrent) : 0.09;
        double s = comoving ? Math.sqrt(1 / (time * time * time)) : 1;
        java.util.Random rnd = new java.util.Random(91827L);
        Particles p = Particles.allocate(n, n);
        p.setCounts(n, n);
        for (int i = 0; i < n; i++) {
            p.type()[i] = 0;
            p.id()[i] = i + 1;
            p.mass()[i] = 1.0;
            p.tiBegStep()[i] = tiBeg;
            p.tiEndStep()[i] = tiEnd;
            p.entropy()[i] = 1.0;
            p.density()[i] = 1.0;
            p.hsml()[i] = 1.0;
            for (int k = 0; k < 3; k++) {
                p.vel()[3 * i + k] = 2 * rnd.nextDouble() - 1;
                p.gravAccel()[3 * i + k] = 2 * rnd.nextDouble() - 1;
                double v1 = p.vel()[3 * i + k] + p.gravAccel()[3 * i + k] * dtg;
                p.hydroAccel()[3 * i + k] = -v1 / dth * (1 + 1e-3 * rnd.nextDouble());
            }
        }
        float[] expected = new float[3 * n];
        int[] differs = new int[4];
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < 3; k++) {
                int j = 3 * i + k;
                expected[j] = gasVelModel(p.vel()[j], p.gravAccel()[j], p.hydroAccel()[j], dtg, dth, s, 0);
                for (int mode = 1; mode <= 3; mode++) {
                    if (gasVelModel(p.vel()[j], p.gravAccel()[j], p.hydroAccel()[j], dtg, dth, s, mode) != expected[j]) {
                        differs[mode]++;
                    }
                }
            }
        }
        assertTrue(differs[1] > 0, "single rounding must differ from C on this data");
        assertTrue(differs[2] > 0, "skipping the first float store must differ from C on this data");
        if (comoving) {
            assertTrue(differs[3] > 0, "skipping the second float store must differ from C on this data");
        }
        Parameters params = galaxy(dir);
        SnapshotOutput.write(params, p, ics(p), 0, tiCurrent, time, tables, tl);
        assertArrayEquals(expected, read(dir, 0).readFloats(Block.VEL));

        Path d2 = Files.createDirectories(dir.resolve("np2"));
        int[] all = new int[n];
        for (int i = 0; i < n; i++) {
            all[i] = i;
        }
        Parameters params2 = galaxy(d2);
        IcInfo ics = ics(p);
        ThreadCommunicator.run(2, c -> SnapshotOutput.write(c, params2, slice(p, c.rank() == 0
                ? java.util.Arrays.copyOfRange(all, 0, 40) : java.util.Arrays.copyOfRange(all, 40, n)), ics, 0,
                tiCurrent, time, tables, tl));
        assertArrayEquals(Files.readAllBytes(dir.resolve("snapshot_000")),
                Files.readAllBytes(d2.resolve("snapshot_000")));
    }

    @Test
    void gasVelocityIsRoundedToFloatAfterEachStepNewtonian(@TempDir Path dir) throws Exception {
        assertThreeFloatStores(dir, false);
    }

    @Test
    void gasVelocityIsRoundedToFloatAfterEachStepComoving(@TempDir Path dir) throws Exception {
        assertThreeFloatStores(dir, true);
    }

    /**
     * io.c:209-246: the VEL of gas includes {@code HydroAccel*dt_hydrokick}, with the integer-midpoint step; the
     * halo particle gets the gravity kick alone. np 2 writes the same bytes as np 1.
     */
    @Test
    void gasVelocityIncludesTheHydroKick(@TempDir Path dir) throws Exception {
        Parameters params = galaxy(dir);
        int[] beg = {3, 2, 0};
        int[] end = {8, 7, 10};
        int tiCurrent = 9;
        Particles p = kicked(beg, end);
        double interval = NEWTON.timebaseInterval();
        double[] dt = {(9 - 5) * interval, (9 - 4) * interval, (9 - 5) * interval};
        float[] expected = expectedKickedVel(p, dt, dt, 1.0);
        SnapshotOutput.write(params, p, ics(p), 0, tiCurrent, 0.09, null, NEWTON);
        assertArrayEquals(expected, read(dir, 0).readFloats(Block.VEL));
        // the particles themselves are untouched
        assertEquals(0.3, p.vel()[0]);
        assertEquals(-0.35, p.hydroAccel()[0]);

        Path d1 = Files.createDirectories(dir.resolve("np1"));
        Path d2 = Files.createDirectories(dir.resolve("np2"));
        IcInfo ics = ics(p);
        writeOn(new int[][] {{0, 1, 2}}, galaxy(d1), ics, p, tiCurrent, 0.09);
        writeOn(new int[][] {{0, 2}, {1}}, galaxy(d2), ics, p, tiCurrent, 0.09);
        byte[] one = Files.readAllBytes(d1.resolve("snapshot_000"));
        assertArrayEquals(one, Files.readAllBytes(d2.resolve("snapshot_000")));
        assertArrayEquals(expected, SnapshotFile.open(d2.resolve("snapshot_000"), 1).readFloats(Block.VEL));
    }

    /**
     * Comoving: dt_hydrokick from {@code hydroKickFactor(tiBeg, tiCurrent) - hydroKickFactor(tiBeg, tiMid)} with the
     * truncated integer midpoint, and the final factor sqrt(a3inv).
     */
    @Test
    void comovingGasVelocityIncludesTheHydroKick(@TempDir Path dir) throws Exception {
        Parameters params = galaxy(dir);
        Timeline tl = Timeline.create(true, 0.25, 1.0);
        DriftKickTables tables = DriftKickTables.create(new Cosmology(1.0, 0.0, 0.1), tl, GAMMA);
        int[] beg = {1048577, 1048579, 1048576};
        int[] end = {4194306, 4194310, 4194304};
        int tiCurrent = 2200001;
        Particles p = kicked(beg, end);
        double[] dtg = new double[3];
        double[] dth = new double[3];
        for (int i = 0; i < 3; i++) {
            int mid = (beg[i] + end[i]) / 2;
            dtg[i] = tables.gravKickFactor(beg[i], tiCurrent) - tables.gravKickFactor(beg[i], mid);
            dth[i] = tables.hydroKickFactor(beg[i], tiCurrent) - tables.hydroKickFactor(beg[i], mid);
        }
        double a = tl.time(tiCurrent);
        float[] expected = expectedKickedVel(p, dtg, dth, Math.sqrt(1 / (a * a * a)));
        SnapshotOutput.write(params, p, ics(p), 0, tiCurrent, a, tables, tl);
        assertArrayEquals(expected, read(dir, 0).readFloats(Block.VEL));

        Path d2 = Files.createDirectories(dir.resolve("np2"));
        Parameters params2 = galaxy(d2);
        IcInfo ics = ics(p);
        ThreadCommunicator.run(2, c -> SnapshotOutput.write(c, params2, slice(p, c.rank() == 0 ? new int[] {0, 2}
                : new int[] {1}), ics, 0, tiCurrent, a, tables, tl));
        assertArrayEquals(Files.readAllBytes(dir.resolve("snapshot_000")),
                Files.readAllBytes(d2.resolve("snapshot_000")));
    }

    @Test
    void hydroAccelTravelsToTheWriter() {
        int n = 3;
        Particles src = Particles.allocate(n, n);
        src.setCounts(n, n);
        for (int i = 0; i < n; i++) {
            src.type()[i] = 0;
            src.id()[i] = i;
            for (int k = 0; k < 3; k++) {
                src.hydroAccel()[3 * i + k] = 10 * i + k + 0.5;
            }
        }
        int[][] byType = SnapshotWriter.indicesByType(src);
        int[] counts = new int[12];
        counts[6] = n; // task 0 (writer) holds nothing, task 1 holds the gas
        Particles[] got = new Particles[1];
        ThreadCommunicator.run(2, c -> {
            if (c.rank() == 0) {
                got[0] = SnapshotOutput.receiveGroup(c, Particles.allocate(0, 0), SnapshotWriter.indicesByType(
                        Particles.allocate(0, 0)), counts, DistributeFile.of(0, 2, 1), 2);
            } else {
                SnapshotOutput.sendToWriter(c, src, byType, 0, 2);
            }
        });
        assertArrayEquals(src.hydroAccel(), got[0].hydroAccel());
    }

    @Test
    void hydroAccelSurvivesTheCollectiveWrite(@TempDir Path dir) throws Exception {
        Parameters params = galaxyIc(dir);
        LoadedIcs ics = IcLoader.load(params);
        int n = 4;
        Particles[] src = new Particles[2];
        for (int r = 0; r < 2; r++) {
            src[r] = Particles.allocate(n, n);
            src[r].setCounts(n, n);
            for (int i = 0; i < n; i++) {
                src[r].type()[i] = 0;
                src[r].id()[i] = 100 * r + i;
                src[r].mass()[i] = 1;
                for (int k = 0; k < 3; k++) {
                    src[r].hydroAccel()[3 * i + k] = 1000 * r + 10 * i + k + 0.5;
                }
            }
        }
        Particles[] got = new Particles[1];
        ThreadCommunicator.run(2, c -> SnapshotOutput.write(c, params, src[c.rank()], IcInfo.of(ics), 0, 0, 0.0,
                null, NEWTON, 3, fileParticles -> got[0] = fileParticles));
        // the writer (rank 0) assembles its own gas followed by the gas of rank 1
        double[] expected = new double[6 * n];
        System.arraycopy(src[0].hydroAccel(), 0, expected, 0, 3 * n);
        System.arraycopy(src[1].hydroAccel(), 0, expected, 3 * n, 3 * n);
        assertArrayEquals(expected, got[0].hydroAccel());
    }

    @Test
    void twoFilesTwoWriters(@TempDir Path dir) throws Exception {
        Parameters params = galaxyIc(dir).withOverride(Param.NumFilesPerSnapshot, "2");
        LoadedIcs ics = IcLoader.load(params);
        Particles global = ics.particles();
        int[][] dist = cStyle(ics, 4);
        writeOn(dist, params, IcInfo.of(ics), global, 0, 0.0);
        // distribute_file(2, 0, 0, 3): file 0 is written by tasks 0..1, file 1 by tasks 2..3
        assertFileOfGroup(dir.resolve("snapshot_000.0"), global, dist, 0, 1, 2);
        assertFileOfGroup(dir.resolve("snapshot_000.1"), global, dist, 2, 3, 2);
        assertFalse(Files.exists(dir.resolve("snapshot_000")));
    }

    @Test
    void emptyRanksWrite(@TempDir Path dir) throws Exception {
        Parameters params = galaxyIc(dir);
        LoadedIcs ics = IcLoader.load(params);
        Particles global = ics.particles();
        int[][] half = cStyle(ics, 2);
        int[][] dist = {half[0], new int[0], half[1], new int[0]};
        byte[] serial = serialBytes(dir, params, IcInfo.of(ics), global, 0, 0.0);
        Path out = Files.createDirectories(dir.resolve("np4"));
        writeOn(dist, params.withOverride(Param.OutputDir, out.toString()), IcInfo.of(ics), global, 0, 0.0);
        assertArrayEquals(serial, Files.readAllBytes(out.resolve("snapshot_000")));

        // and with two files: the second one is written by an empty task with one non-empty partner
        Path out2 = Files.createDirectories(dir.resolve("np4files2"));
        Parameters two = params.withOverride(Param.OutputDir, out2.toString())
                .withOverride(Param.NumFilesPerSnapshot, "2");
        int[][] dist2 = {new int[0], half[0], new int[0], half[1]};
        writeOn(dist2, two, IcInfo.of(ics), global, 0, 0.0);
        assertFileOfGroup(out2.resolve("snapshot_000.0"), global, dist2, 0, 1, 2);
        assertFileOfGroup(out2.resolve("snapshot_000.1"), global, dist2, 2, 3, 2);
    }

    @Test
    void tinyBufferSizeSameFile(@TempDir Path dir) throws Exception {
        Parameters params = galaxyIc(dir);
        LoadedIcs ics = IcLoader.load(params);
        Particles global = ics.particles();
        byte[] serial = serialBytes(dir, params, IcInfo.of(ics), global, 0, 0.0);

        // BufferSize = 1 MB: 9362 records per chunk, and rank 1 holds 20000 halo + 10000 disk particles
        int records = (1024 * 1024) / ParticleCodec.RECORD_BYTES;
        assertTrue(records < 20000);
        Path out = Files.createDirectories(dir.resolve("buf1"));
        Parameters p1 = params.withOverride(Param.OutputDir, out.toString()).withOverride(Param.BufferSize, "1");
        int[][] dist = cStyle(ics, 2);
        List<Integer> ssends = ThreadCommunicator.map(2, c -> {
            CountingCommunicator cc = new CountingCommunicator(c);
            SnapshotOutput.write(cc, p1, slice(global, dist[c.rank()]), IcInfo.of(ics), 0, 0, 0.0, null, NEWTON);
            return cc.ssends;
        });
        assertArrayEquals(serial, Files.readAllBytes(out.resolve("snapshot_000")));
        assertEquals(0, ssends.get(0));
        assertEquals(3 + 2, ssends.get(1)); // ceil(20000/9362) halo chunks + ceil(10000/9362) disk chunks

        // many small chunks from several tasks
        Path out2 = Files.createDirectories(dir.resolve("chunk777"));
        Parameters p2 = params.withOverride(Param.OutputDir, out2.toString());
        int[][] dist4 = cStyle(ics, 4);
        List<Integer> ssends4 = ThreadCommunicator.map(4, c -> {
            CountingCommunicator cc = new CountingCommunicator(c);
            SnapshotOutput.write(cc, p2, slice(global, dist4[c.rank()]), IcInfo.of(ics), 0, 0, 0.0, null, NEWTON, 777);
            return cc.ssends;
        });
        assertArrayEquals(serial, Files.readAllBytes(out2.resolve("snapshot_000")));
        assertEquals(3 * (13 + 7), ssends4.stream().mapToInt(Integer::intValue).sum()); // 10000/777, 5000/777
    }

    @Test
    void tooManyFilesRejected(@TempDir Path dir) throws Exception {
        Parameters params = galaxyIc(dir).withOverride(Param.NumFilesPerSnapshot, "3");
        LoadedIcs ics = IcLoader.load(params);
        Particles global = ics.particles();
        for (int np : new int[] {1, 2}) {
            int[][] dist = cStyle(ics, np);
            List<String> msgs = ThreadCommunicator.map(np, c -> {
                try {
                    SnapshotOutput.write(c, params, slice(global, dist[c.rank()]), IcInfo.of(ics), 0, 0, 0.0,
                            null, NEWTON);
                    return "no exception";
                } catch (ParameterException e) {
                    return e.getMessage();
                }
            });
            for (String m : msgs) {
                assertEquals("Fatal error.\nNumber of processors must be larger or equal than "
                        + "All.NumFilesPerSnapshot.", m);
            }
        }
        try (var files = Files.list(dir)) {
            assertEquals(0, files.count());
        }
    }

    @Test
    void unsupportedFormatRejectedOnEveryRank(@TempDir Path dir) throws Exception {
        Parameters params = galaxyIc(dir).withOverride(Param.SnapFormat, "3");
        LoadedIcs ics = IcLoader.load(params);
        Particles global = ics.particles();
        int[][] dist = cStyle(ics, 2);
        List<String> msgs = ThreadCommunicator.map(2, c -> {
            try {
                SnapshotOutput.write(c, params, slice(global, dist[c.rank()]), IcInfo.of(ics), 0, 0, 0.0, null, NEWTON);
                return "no exception";
            } catch (IllegalArgumentException e) {
                return e.getMessage();
            }
        });
        assertEquals(List.of("unsupported snapshot format 3 (only 1 and 2)",
                "unsupported snapshot format 3 (only 1 and 2)"), msgs);
    }

    @Test
    void numFilesWrittenInParallelBarrierCount(@TempDir Path dir) throws Exception {
        Parameters params = galaxyIc(dir).withOverride(Param.NumFilesPerSnapshot, "2")
                .withOverride(Param.NumFilesWrittenInParallel, "1");
        LoadedIcs ics = IcLoader.load(params);
        Particles global = ics.particles();
        int[][] dist = cStyle(ics, 3);
        List<Integer> barriers = ThreadCommunicator.map(3, c -> {
            CountingCommunicator cc = new CountingCommunicator(c);
            SnapshotOutput.write(cc, params, slice(global, dist[c.rank()]), IcInfo.of(ics), 0, 0, 0.0, null, NEWTON);
            return cc.barriers;
        });
        // ngroups = 2 / 1: every rank passes one barrier per group
        assertEquals(List.of(2, 2, 2), barriers);
        // distribute_file(2, 0, 0, 2): file 0 is task 0 alone, file 1 tasks 1..2
        assertFileOfGroup(dir.resolve("snapshot_000.0"), global, dist, 0, 0, 2);
        assertFileOfGroup(dir.resolve("snapshot_000.1"), global, dist, 1, 2, 2);
    }

    /** Delegates to another communicator, counting ssend and barrier calls. */
    private static final class CountingCommunicator implements Communicator {
        private final Communicator c;
        int ssends;
        int barriers;

        CountingCommunicator(Communicator c) {
            this.c = c;
        }

        @Override
        public int rank() {
            return c.rank();
        }

        @Override
        public int size() {
            return c.size();
        }

        @Override
        public void barrier() {
            barriers++;
            c.barrier();
        }

        @Override
        public double wtime() {
            return c.wtime();
        }

        @Override
        public void abort(int code) {
            c.abort(code);
        }

        @Override
        public void bcast(byte[] b, int off, int n, int root) {
            c.bcast(b, off, n, root);
        }

        @Override
        public void bcast(int[] b, int off, int n, int root) {
            c.bcast(b, off, n, root);
        }

        @Override
        public void bcast(double[] b, int off, int n, int root) {
            c.bcast(b, off, n, root);
        }

        @Override
        public void allreduce(int[] in, int[] out, int n, ReduceOp op) {
            c.allreduce(in, out, n, op);
        }

        @Override
        public void allreduce(long[] in, long[] out, int n, ReduceOp op) {
            c.allreduce(in, out, n, op);
        }

        @Override
        public void allreduce(double[] in, double[] out, int n, ReduceOp op) {
            c.allreduce(in, out, n, op);
        }

        @Override
        public void reduce(int[] in, int[] out, int n, ReduceOp op, int root) {
            c.reduce(in, out, n, op, root);
        }

        @Override
        public void gather(int[] in, int n, int[] out, int root) {
            c.gather(in, n, out, root);
        }

        @Override
        public void gather(double[] in, int n, double[] out, int root) {
            c.gather(in, n, out, root);
        }

        @Override
        public void reduce(double[] in, double[] out, int n, ReduceOp op, int root) {
            c.reduce(in, out, n, op, root);
        }

        @Override
        public void allgather(int[] in, int n, int[] out) {
            c.allgather(in, n, out);
        }

        @Override
        public void allgatherv(byte[] in, int n, byte[] out, int[] counts, int[] displs) {
            c.allgatherv(in, n, out, counts, displs);
        }

        @Override
        public void send(byte[] b, int off, int n, int dest, int tag) {
            c.send(b, off, n, dest, tag);
        }

        @Override
        public void ssend(byte[] b, int off, int n, int dest, int tag) {
            ssends++;
            c.ssend(b, off, n, dest, tag);
        }

        @Override
        public int recv(byte[] b, int off, int max, int src, int tag) {
            return c.recv(b, off, max, src, tag);
        }

        @Override
        public int sendrecv(byte[] s, int soff, int sn, int dest, int stag, byte[] r, int roff, int rmax, int src,
                int rtag) {
            return c.sendrecv(s, soff, sn, dest, stag, r, roff, rmax, src, rtag);
        }
    }

    /** The mass table and the totals are saved, the entropy flag is not: C's restart.c loses it. */
    @Test
    void icInfoStateDropsTheEntropyFlag() throws Exception {
        IcInfo info = new IcInfo(new double[] {0.1, 2, 0, 0, 5, 6}, 1, 5_000_000_000L, 4_000_000_000L);
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        info.writeState(new DataOutputStream(bytes));
        DataInputStream in = new DataInputStream(new ByteArrayInputStream(bytes.toByteArray()));
        IcInfo read = IcInfo.readState(in);
        assertEquals(0, in.available());
        assertArrayEquals(info.massTable(), read.massTable());
        assertEquals(info.totNumPart(), read.totNumPart());
        assertEquals(info.totNumGas(), read.totNumGas());
        assertEquals(0, read.flagEntropyInsteadU());
    }

    @Test
    void icInfoStateRejectsImpossibleTotals() throws Exception {
        for (long[] totals : new long[][] {{0, 0}, {-5, 0}, {10, -1}, {10, 11}}) {
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            new IcInfo(new double[6], 0, totals[0], totals[1]).writeState(new DataOutputStream(bytes));
            DataInputStream in = new DataInputStream(new ByteArrayInputStream(bytes.toByteArray()));
            IOException e = assertThrows(IOException.class, () -> IcInfo.readState(in));
            assertTrue(e.getMessage().contains("damaged"), e.getMessage());
        }
    }
}
