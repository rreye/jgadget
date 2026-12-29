// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.app;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.BuildOptions;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterException;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.integrate.PmSteps;
import es.udc.gac.jgadget.io.Block;
import es.udc.gac.jgadget.io.GadgetHeader;
import es.udc.gac.jgadget.io.IcLoader;
import es.udc.gac.jgadget.io.LoadedIcs;
import es.udc.gac.jgadget.io.SnapshotOutput;
import es.udc.gac.jgadget.timing.CpuTimers;
import es.udc.gac.jgadget.io.SnapshotFile;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Short galaxy runs through {@link Main#run}. TimeMax is a power-of-two multiple of the C
 * reference step 3/2048 (galaxy, TimeMax 3), so the integer timeline keeps that step grid.
 */
class MainRunTest {

    /** 8 steps of 3/2048 after step 0. */
    private static final double TIME_MAX_SHORT = 0.01171875;
    /** 4 steps of 3/2048 after step 0. */
    private static final double TIME_MAX_DUMP = 0.005859375;

    /** Copies galaxy.param into {@code dir} with absolute paths, an output dir and the overrides. */
    private static Path galaxyParam(Path dir, Map<String, String> overrides) throws Exception {
        String text = Files.readString(TestResources.path("params/galaxy.param"));
        text = replace(text, "InitCondFile", TestResources.path("ics/galaxy_littleendian.dat").toString());
        text = replace(text, "OutputDir", dir.resolve("out") + "/");
        for (Map.Entry<String, String> e : overrides.entrySet()) {
            text = replace(text, e.getKey(), e.getValue());
        }
        Path f = dir.resolve("galaxy.param");
        Files.writeString(f, text);
        return f;
    }

    private static String replace(String text, String tag, String value) {
        Matcher m = Pattern.compile("^(" + tag + "\\s+)\\S+", Pattern.MULTILINE).matcher(text);
        assertTrue(m.find(), tag);
        return m.replaceFirst(Matcher.quoteReplacement(m.group(1) + value));
    }

    private static int run(Path param, Map<String, String> env, ByteArrayOutputStream err) {
        return Main.run(new String[] {param.toString()}, new PrintStream(new ByteArrayOutputStream()),
                new PrintStream(err), env);
    }

    private static GadgetHeader header(Path snapshot) throws Exception {
        ByteBuffer buf = ByteBuffer.wrap(Files.readAllBytes(snapshot)).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(256, buf.getInt(0));
        return GadgetHeader.read(buf.slice(4, 256).order(ByteOrder.LITTLE_ENDIAN));
    }

    @Test
    void galaxyShortRunWritesLogsAndSnapshots(@TempDir Path dir) throws Exception {
        Map<String, String> o = new LinkedHashMap<>();
        o.put("TimeMax", Double.toString(TIME_MAX_SHORT));
        o.put("OutputListOn", "0");
        o.put("TimeBetSnapshot", "0.01");
        Path param = galaxyParam(dir, o);
        ByteArrayOutputStream err = new ByteArrayOutputStream();

        assertEquals(0, run(param, Map.of(), err), err.toString());

        Path out = dir.resolve("out");
        for (String f : new String[] {"info.txt", "cpu.txt", "energy.txt", "timings.txt", "parameters-usedvalues"}) {
            assertTrue(Files.exists(out.resolve(f)), f);
        }
        List<String> info = Files.readAllLines(out.resolve("info.txt"));
        assertEquals(9, info.stream().filter(l -> l.startsWith("Begin Step")).count(), info.toString());
        assertEquals("Begin Step 1, Time: 0.00146484, Systemstep: 0.00146484", info.get(3));
        // outputs at 0 and 0.01, then the final snapshot at TimeMax
        assertEquals(0.0, header(out.resolve("snapshot_000")).time);
        assertEquals(0.01, header(out.resolve("snapshot_001")).time, 1e-9);
        GadgetHeader last = header(out.resolve("snapshot_002"));
        assertEquals(TIME_MAX_SHORT, last.time);
        assertEquals(60000, last.npart[1] + last.npart[2]);
        assertFalse(Files.exists(out.resolve("snapshot_003")));
        try (Stream<Path> files = Files.list(out)) {
            assertFalse(files.anyMatch(f -> f.getFileName().toString().startsWith("gdump_")));
        }
    }

    @Test
    void dumpStepsFromEnvironment(@TempDir Path dir) throws Exception {
        // MaxSizeTimestep must stay below TimeMax - TimeBegin (C: endrun(818) otherwise)
        Path param = galaxyParam(dir, Map.of("TimeMax", Double.toString(TIME_MAX_DUMP), "MaxSizeTimestep", "0.004"));
        ByteArrayOutputStream err = new ByteArrayOutputStream();

        assertEquals(0, run(param, Map.of("JGADGET_DUMP_STEPS", "0,2"), err), err.toString());

        Path out = dir.resolve("out");
        assertTrue(Files.exists(out.resolve("gdump_0.0")));
        assertTrue(Files.exists(out.resolve("gdump_2.0")));
        assertFalse(Files.exists(out.resolve("gdump_1.0")));
        assertFalse(Files.exists(out.resolve("gdump_3.0")));

        // step 0: written after the forces, so the accelerations are not the zeros set at start-up
        ByteBuffer d0 = body(out.resolve("gdump_0.0"), "GDUMP1 0 0 13 ");
        assertEquals(60000, d0.getLong());
        double maxAcc = 0;
        for (int i = 0; i < 60000; i++) {
            d0.getLong();
            for (int k = 0; k < 13; k++) {
                double v = d0.getDouble();
                if (k >= 7 && k < 10) {
                    maxAcc = Math.max(maxAcc, Math.abs(v));
                }
            }
        }
        assertTrue(maxAcc > 0);

        ByteBuffer d2 = body(out.resolve("gdump_2.0"), "GDUMP1 2 0.0029296875 13 ");
        assertEquals(60000, d2.getLong());
    }

    /** SHA-256 of the final snapshot of {@link #noPmFinalSnapshotIsBitIdentical}. */
    private static final String NO_PM_SNAPSHOT_SHA256 =
            "b3b5fc4095d290fe2b221ab3cf5dcd4aac11778d8c8bc3241b22ee6373f61aad";

    /**
     * The no-PM path through {@link Main#run} (steps, statistics, snapshot output) gives bit for bit the recorded
     * result: the final snapshot of a short galaxy run has the SHA-256 recorded from an earlier version of this code.
     */
    @Test
    void noPmFinalSnapshotIsBitIdentical(@TempDir Path dir) throws Exception {
        Path param = galaxyParam(dir, Map.of("TimeMax", Double.toString(TIME_MAX_DUMP), "MaxSizeTimestep", "0.004"));
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        assertEquals(0, run(param, Map.of(), err), err.toString());
        assertEquals(TIME_MAX_DUMP, header(dir.resolve("out/snapshot_001")).time);
        assertFalse(Files.exists(dir.resolve("out/snapshot_002")));
        byte[] data = Files.readAllBytes(dir.resolve("out/snapshot_001"));
        String sha = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(data));
        assertEquals(NO_PM_SNAPSHOT_SHA256, sha);
    }

    private static int run(Path param, Path config, Map<String, String> env, ByteArrayOutputStream err) {
        return Main.run(new String[] {param.toString(), "--config", config.toString()},
                new PrintStream(new ByteArrayOutputStream()), new PrintStream(err), env);
    }

    /**
     * A full galaxy run with PMGRID=8 (ENLARGEREGION=1.2, non-periodic) writes its logs and a snapshot with finite
     * velocities, through the TreePM integrator.
     */
    @Test
    void fullRunWithPmGridRuns(@TempDir Path dir) throws Exception {
        Map<String, String> o = new LinkedHashMap<>();
        o.put("TimeMax", Double.toString(TIME_MAX_DUMP));
        o.put("MaxSizeTimestep", "0.004");
        o.put("OutputListOn", "0");
        o.put("TimeBetSnapshot", "0.003");
        o.put("TimeBetStatistics", "0.001");
        Path param = galaxyParam(dir, o);
        Path config = dir.resolve("Config.sh");
        Files.writeString(config, "PMGRID=8\nENLARGEREGION=1.2\n");
        ByteArrayOutputStream err = new ByteArrayOutputStream();

        assertEquals(0, run(param, config, Map.of(), err), err.toString());

        Path out = dir.resolve("out");
        assertTrue(Files.exists(out.resolve("energy.txt")));
        assertTrue(Files.readAllLines(out.resolve("energy.txt")).size() > 1);
        assertTrue(Files.exists(out.resolve("snapshot_001")));
        assertEquals(TIME_MAX_DUMP, header(out.resolve("snapshot_002")).time);
        for (String line : Files.readAllLines(out.resolve("energy.txt"))) {
            assertFalse(line.contains("NaN") || line.contains("Infinity"), line);
        }
    }

    /**
     * The snapshots {@code Main} writes during a PM run carry the long-range kick in the velocities: the snapshot at a
     * time inside a PM step (0.0022, in the first PM step 0..0.00293, and not at its middle) is byte-identical to the
     * one a {@link Simulation} run of the same setup writes with {@code SnapshotOutput.write(..., sim.pmSteps(), ...)},
     * and differs from the {@code pm = null} conversion of the same particle state.
     */
    @Test
    void pmRunSnapshotInsideAPmStepHasTheLongRangeKick(@TempDir Path dir) throws Exception {
        Map<String, String> o = new LinkedHashMap<>();
        o.put("TimeMax", Double.toString(TIME_MAX_DUMP));
        o.put("MaxSizeTimestep", "0.004");
        o.put("OutputListOn", "0");
        o.put("TimeBetSnapshot", "0.0022");
        Path param = galaxyParam(dir, o);
        Path config = dir.resolve("Config.sh");
        Files.writeString(config, "PMGRID=8\nENLARGEREGION=1.2\n");
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        assertEquals(0, run(param, config, Map.of(), err), err.toString());
        Path mainSnapshot = dir.resolve("out/snapshot_001");
        assertEquals(0.0022, header(mainSnapshot).time, 1e-6);

        Path refDir = Files.createDirectories(dir.resolve("ref"));
        Parameters params = ParameterFile.parse(param).withOverride(Param.OutputDir, refDir + "/");
        BuildOptions options = BuildOptions.parse(config);
        int[] snapshotsSeen = {0};
        ThreadCommunicator.map(1, c -> {
            LoadedIcs ics = IcLoader.load(c, params);
            Simulation sim = Simulation.create(c, params, options, ics, new CpuTimers(), null);
            sim.run(new SimulationListener() {
                @Override
                public void snapshotDue(int number, int tiCurrent, double time) throws IOException {
                    if (number != 1) {
                        return;
                    }
                    snapshotsSeen[0]++;
                    PmSteps pm = sim.pmSteps();
                    assertTrue(pm.begStep() < tiCurrent && tiCurrent < pm.endStep(), "inside a PM step");
                    assertTrue(pm.gravKickPm(tiCurrent) != 0, "the long-range kick is not zero here");
                    try {
                        // number 1: with the PM kick (as C); number 5: the same state converted without it
                        SnapshotOutput.write(c, params, sim.particles(), sim.icInfo(), 1, tiCurrent, pm, time,
                                sim.driftKickTables(), sim.timeline());
                        SnapshotOutput.write(c, params, sim.particles(), sim.icInfo(), 5, tiCurrent, null, time,
                                sim.driftKickTables(), sim.timeline());
                    } catch (ParameterException e) {
                        throw new IllegalStateException(e);
                    }
                }
            });
            return null;
        });
        assertEquals(1, snapshotsSeen[0]);
        byte[] fromMain = Files.readAllBytes(mainSnapshot);
        assertTrue(java.util.Arrays.equals(Files.readAllBytes(refDir.resolve("snapshot_001")), fromMain),
                "Main's snapshot differs from the one written with the PM kick");
        assertFalse(java.util.Arrays.equals(Files.readAllBytes(refDir.resolve("snapshot_005")), fromMain),
                "the PM kick does not change the snapshot");
    }

    /**
     * {@code JGADGET_STOP_AFTER_STEP=n}: the run ends after step {@code n}, writes no final snapshot, and the dump of
     * the stop step (written before its kick) exists.
     */
    @Test
    void stopAfterStepFromEnvironment(@TempDir Path dir) throws Exception {
        Path param = galaxyParam(dir, Map.of("TimeMax", Double.toString(TIME_MAX_DUMP), "MaxSizeTimestep", "0.004",
                "OutputListOn", "0", "TimeBetSnapshot", "1"));
        ByteArrayOutputStream err = new ByteArrayOutputStream();

        assertEquals(0, run(param, Map.of("JGADGET_STOP_AFTER_STEP", "2", "JGADGET_DUMP_STEPS", "0,2,3"), err),
                err.toString());

        Path out = dir.resolve("out");
        assertTrue(Files.exists(out.resolve("gdump_2.0")), "the dump of the stop step");
        assertFalse(Files.exists(out.resolve("gdump_3.0")), "no step after the stop");
        List<String> info = Files.readAllLines(out.resolve("info.txt"));
        assertEquals(3, info.stream().filter(l -> l.startsWith("Begin Step")).count(), info.toString());
        // only the snapshot of the initial time, none at the end
        assertTrue(Files.exists(out.resolve("snapshot_000")));
        assertFalse(Files.exists(out.resolve("snapshot_001")));
    }

    /** An empty value is no limit; a value that is not a non-negative integer is a usage error before any output. */
    @Test
    void stopAfterStepVariableIsValidated(@TempDir Path dir) throws Exception {
        Path param = galaxyParam(dir, Map.of("TimeMax", Double.toString(TIME_MAX_DUMP), "MaxSizeTimestep", "0.004",
                "OutputListOn", "0", "TimeBetSnapshot", "1"));
        for (String bad : new String[] {"abc", "-1", "1.5"}) {
            ByteArrayOutputStream err = new ByteArrayOutputStream();
            assertEquals(1, run(param, Map.of("JGADGET_STOP_AFTER_STEP", bad), err), bad);
            assertTrue(err.toString().startsWith("JGADGET_STOP_AFTER_STEP: "), err.toString());
            assertTrue(err.toString().contains(bad), err.toString());
            assertFalse(Files.exists(dir.resolve("out/info.txt")), bad);
        }
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        assertEquals(0, run(param, Map.of("JGADGET_STOP_AFTER_STEP", ""), err), err.toString());
        assertTrue(Files.exists(dir.resolve("out/snapshot_001")), "no limit: the final snapshot is written");
    }

    /** Runs Main on lcdm_gas (periodic) with the given Config.sh and extra arguments. */
    private static int lcdmGas(Path dir, String config, ByteArrayOutputStream out, ByteArrayOutputStream err,
            String... extra) throws Exception {
        return lcdmGas(dir, config, Map.of(), Map.of(), out, err, extra);
    }

    /** The same with parameter overrides and environment variables. */
    private static int lcdmGas(Path dir, String config, Map<String, String> overrides, Map<String, String> env,
            ByteArrayOutputStream out, ByteArrayOutputStream err, String... extra) throws Exception {
        String text = Files.readString(TestResources.path("params/lcdm_gas.param"));
        text = replace(text, "InitCondFile", TestResources.path("ics/lcdm_gas_littleendian.dat").toString());
        text = replace(text, "OutputDir", dir.resolve("out") + "/");
        text = replace(text, "OutputListFilename", TestResources.path("params/outputs_lcdm_gas.txt").toString());
        for (Map.Entry<String, String> e : overrides.entrySet()) {
            text = replace(text, e.getKey(), e.getValue());
        }
        Path param = dir.resolve("lcdm_gas.param");
        Files.writeString(param, text);
        Path cfg = dir.resolve("Config.sh");
        Files.writeString(cfg, config);
        List<String> args = new java.util.ArrayList<>(List.of(param.toString(), "--config", cfg.toString()));
        args.addAll(List.of(extra));
        return Main.run(args.toArray(String[]::new), new PrintStream(out), new PrintStream(err), env);
    }

    @Test
    void periodicWithoutPmgridRejected(@TempDir Path dir) throws Exception {
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        assertEquals(1, lcdmGas(dir, "PERIODIC\n", new ByteArrayOutputStream(), err, "--dump-step0",
                dir.resolve("out/gdump_0").toString()));
        assertEquals("PERIODIC without PMGRID is not supported" + System.lineSeparator(), err.toString());
        assertFalse(Files.exists(dir.resolve("out")), "nothing is written");
    }

    /** The gas snapshot of a periodic run: finite blocks, positions in the box, positive U, RHO and HSML. */
    private static void checkPeriodicSnapshot(Path file, double box) throws Exception {
        SnapshotFile s = SnapshotFile.open(file, 1);
        float[] pos = s.readFloats(Block.POS);
        assertEquals(3 * 65536, pos.length);
        for (float x : pos) {
            assertTrue(x >= 0 && x < box, file + " POS " + x);
        }
        for (float v : s.readFloats(Block.VEL)) {
            assertTrue(Float.isFinite(v), file + " VEL");
        }
        for (Block b : new Block[] {Block.U, Block.RHO, Block.HSML}) {
            float[] a = s.readFloats(b);
            assertEquals(32768, a.length);
            for (float x : a) {
                assertTrue(Float.isFinite(x) && x > 0, file + " " + b + " " + x);
            }
        }
    }

    /**
     * The full periodic run with gas (lcdm_gas, PMGRID=32, steps 0 to 2) writes its logs, with finite statistics, and
     * the snapshot of the output time it passes.
     */
    @Test
    void periodicGasRunWritesLogsAndSnapshots(@TempDir Path dir) throws Exception {
        Map<String, String> o = Map.of("OutputListOn", "0", "TimeOfFirstSnapshot", "0.0915", "TimeBetSnapshot", "2",
                "TimeBetStatistics", "0.0001");
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        assertEquals(0, lcdmGas(dir, "PERIODIC\nPMGRID=32\n", o, Map.of("JGADGET_STOP_AFTER_STEP", "2"),
                new ByteArrayOutputStream(), err), err.toString());
        Path out = dir.resolve("out");
        List<String> info = Files.readAllLines(out.resolve("info.txt"));
        assertEquals(3, info.stream().filter(l -> l.startsWith("Begin Step")).count(), info.toString());
        List<String> energy = Files.readAllLines(out.resolve("energy.txt"));
        assertEquals(3, energy.size(), energy.toString());
        for (String line : energy) {
            for (String col : line.trim().split("\\s+")) {
                assertTrue(Double.isFinite(Double.parseDouble(col)), line);
            }
        }
        checkPeriodicSnapshot(out.resolve("snapshot_000"), 50000);
        assertEquals(0.0915, header(out.resolve("snapshot_000")).time, 1e-6);
        assertFalse(Files.exists(out.resolve("snapshot_001")));
    }

    /** {@code --write-initial-snapshot} accepts a periodic setup with gas. */
    @Test
    void periodicInitialSnapshotIsAccepted(@TempDir Path dir) throws Exception {
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        assertEquals(0, lcdmGas(dir, "PERIODIC\nPMGRID=32\n", new ByteArrayOutputStream(), err,
                "--write-initial-snapshot"), err.toString());
        checkPeriodicSnapshot(dir.resolve("out/snapshot_000"), 50000);
    }

    /** {@code check_omega} of {@code init()} also guards the periodic I/O check, as it does the run. */
    @Test
    void periodicInitialSnapshotChecksOmega(@TempDir Path dir) throws Exception {
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        assertEquals(1, lcdmGas(dir, "PERIODIC\nPMGRID=32\n", Map.of("Omega0", "0.5"), Map.of(),
                new ByteArrayOutputStream(), err, "--write-initial-snapshot"));
        assertTrue(err.toString().contains("The mass content accounts only for Omega=0.3"), err.toString());
        assertFalse(Files.exists(dir.resolve("out/snapshot_000")));
    }

    @Test
    void periodicDumpStep0IsAccepted(@TempDir Path dir) throws Exception {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        assertEquals(0, lcdmGas(dir, "PERIODIC\nPMGRID=32\n", out, err, "--dump-step0",
                dir.resolve("out/gdump_0").toString()), err.toString());
        for (String name : new String[] {"gdump_0.0", "gdump2_init.0", "gdump2_0.0"}) {
            assertTrue(Files.size(dir.resolve("out/" + name)) > 0, name);
        }
        assertFalse(out.toString().contains("Allowed region for isolated PM mesh"), out.toString());
    }

    /** Checks the start of the header line and returns the binary part after it. */
    private static ByteBuffer body(Path file, String headerStart) throws Exception {
        byte[] data = Files.readAllBytes(file);
        int nl = 0;
        while (data[nl] != '\n') {
            nl++;
        }
        String header = new String(data, 0, nl, StandardCharsets.US_ASCII);
        assertTrue(header.startsWith(headerStart), header);
        return ByteBuffer.wrap(data, nl + 1, data.length - nl - 1).order(ByteOrder.LITTLE_ENDIAN);
    }

    /**
     * A serial gas run (gassphere, TimeMax 3/32: the C step grid of 3/256, about eight steps) writes energy.txt with
     * non-zero gas columns (the internal energy, total and of type 0, and, after the start, the kinetic energy of
     * type 0; the gas mass 1) and a final snapshot whose U is the internal energy of the evolved gas (finite,
     * positive, no longer the 0.05 of the initial conditions everywhere) next to positive RHO and HSML.
     */
    @Test
    void gasRunWritesASnapshotWithRealU(@TempDir Path dir) throws Exception {
        String text = Files.readString(TestResources.path("params/gassphere.param"));
        text = replace(text, "InitCondFile", TestResources.path("ics/gassphere_littleendian.dat").toString());
        text = replace(text, "OutputDir", dir.resolve("out") + "/");
        text = replace(text, "TimeMax", "0.09375");
        text = replace(text, "TimeBetSnapshot", "1");
        text = replace(text, "TimeBetStatistics", "0.03");
        Path param = dir.resolve("gassphere.param");
        Files.writeString(param, text);
        ByteArrayOutputStream err = new ByteArrayOutputStream();

        assertEquals(0, run(param, Map.of(), err), err.toString());

        Path out = dir.resolve("out");
        List<String> energy = Files.readAllLines(out.resolve("energy.txt"));
        assertTrue(energy.size() >= 3, energy.toString());
        for (int l = 0; l < energy.size(); l++) {
            String[] cols = energy.get(l).trim().split("\\s+");
            assertEquals(28, cols.length, energy.get(l));
            double time = Double.parseDouble(cols[0]);
            assertTrue(Double.parseDouble(cols[1]) > 0, "EnergyInt: " + energy.get(l));
            assertEquals(Double.parseDouble(cols[1]), Double.parseDouble(cols[4]), "EnergyInt of type 0");
            if (time > 0) {
                assertTrue(Double.parseDouble(cols[6]) > 0, "EnergyKin of type 0: " + energy.get(l));
                assertTrue(Double.parseDouble(cols[1]) != 0.05, "EnergyInt unchanged: " + energy.get(l));
            }
            assertEquals(1.0, Double.parseDouble(cols[22]), 1e-6, "gas mass: " + energy.get(l));
        }
        SnapshotFile last = SnapshotFile.open(out.resolve("snapshot_001"), 1);
        assertEquals(0.09375, last.header().time);
        float[] u = last.readFloats(Block.U);
        float[] rho = last.readFloats(Block.RHO);
        float[] hsml = last.readFloats(Block.HSML);
        assertEquals(1472, u.length);
        int changed = 0;
        for (int i = 0; i < u.length; i++) {
            assertTrue(Float.isFinite(u[i]) && u[i] > 0, "U[" + i + "] " + u[i]);
            assertTrue(rho[i] > 0 && hsml[i] > 0, "RHO/HSML[" + i + "]");
            if (u[i] != 0.05f) {
                changed++;
            }
        }
        assertTrue(changed > 0, "U is still the initial 0.05 everywhere");
        assertFalse(Files.exists(out.resolve("snapshot_002")));
    }

    @Test
    void missingOutputListFailsAtStart(@TempDir Path dir) throws Exception {
        Map<String, String> o = new LinkedHashMap<>();
        o.put("OutputListOn", "1");
        o.put("OutputListFilename", dir.resolve("missing.txt").toString());
        Path param = galaxyParam(dir, o);
        ByteArrayOutputStream err = new ByteArrayOutputStream();

        assertEquals(1, run(param, Map.of(), err));

        assertTrue(err.toString().contains("can't read output list in file '" + dir.resolve("missing.txt") + "'"),
                err.toString());
        assertFalse(Files.exists(dir.resolve("out/info.txt")));
    }
}
