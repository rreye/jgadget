// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.app;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.io.GadgetHeader;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class MainIoCheckTest {

    /** Copies a test parameter file, pointing InitCondFile, OutputDir and OutputListFilename at absolute paths. */
    private static Path paramCopy(String example, Path dir) throws Exception {
        String text = Files.readString(TestResources.path("params/" + example + ".param"));
        Path ic = TestResources.path("ics/" + example + "_littleendian.dat");
        Path list = TestResources.path("params/outputs_lcdm_gas.txt");
        text = replace(text, "InitCondFile", ic.toString());
        text = replace(text, "OutputDir", dir.resolve("out") + "/");
        text = replace(text, "OutputListFilename", list.toString());
        Path f = dir.resolve(example + ".param");
        Files.writeString(f, text);
        return f;
    }

    private static String replace(String text, String tag, String value) {
        Pattern p = Pattern.compile("^(" + tag + "\\s+)\\S+", Pattern.MULTILINE);
        Matcher m = p.matcher(text);
        assertTrue(m.find(), tag);
        return m.replaceFirst(Matcher.quoteReplacement(m.group(1) + value));
    }

    private static GadgetHeader header(Path snapshot) throws Exception {
        byte[] b = Files.readAllBytes(snapshot);
        ByteBuffer buf = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(256, buf.getInt(0));
        return GadgetHeader.read(buf.slice(4, 256).order(ByteOrder.LITTLE_ENDIAN));
    }

    private static int run(Path param, ByteArrayOutputStream out, ByteArrayOutputStream err) {
        return Main.run(new String[] {param.toString(), "--write-initial-snapshot"},
                new PrintStream(out), new PrintStream(err));
    }

    @Test
    void galaxyWritesUsedValuesAndSnapshot(@TempDir Path dir) throws Exception {
        Path param = paramCopy("galaxy", dir);
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        assertEquals(0, run(param, out, err), err.toString());
        assertTrue(Files.exists(dir.resolve("out/parameters-usedvalues")));
        Path snap = dir.resolve("out/snapshot_000");
        assertTrue(Files.exists(snap));
        long n = 0;
        for (int c : header(snap).npart) {
            n += c;
        }
        assertEquals(60000, n);
        assertTrue(out.toString().contains("60000"), out.toString());
        // nothing is written next to the parameter file
        assertTrue(!Files.exists(dir.resolve("parameters-usedvalues")));
    }

    /**
     * lcdm_gas (gas, header BoxSize 0) through the decomposed start-up path, made non-periodic so that it needs no
     * build options: the snapshot header still takes BoxSize from the parameters.
     */
    @Test
    void lcdmSnapshotHeaderUsesParameterBoxSize(@TempDir Path dir) throws Exception {
        Path param = paramCopy("lcdm_gas", dir);
        Files.writeString(param, replace(Files.readString(param), "PeriodicBoundariesOn", "0"));
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        int rc = Main.run(new String[] {param.toString(), "--write-initial-snapshot"},
                new PrintStream(new ByteArrayOutputStream()), new PrintStream(err));
        assertEquals(0, rc, err.toString());
        GadgetHeader h = header(dir.resolve("out/snapshot_000"));
        assertEquals(50000.0, h.boxSize);
        assertNotEquals(0.0, h.omega0);
    }

    /**
     * Writes {@code config} next to a copy of the {@code example} parameters (PeriodicBoundariesOn as given, with a box if
     * it is 1).
     */
    private static Path[] configured(Path dir, String example, String periodic, String config) throws Exception {
        Path d = Files.createDirectories(dir.resolve(example + "_" + config.trim().replaceAll("[=\\s.]", "_")));
        Path param = paramCopy(example, d);
        String text = replace(Files.readString(param), "PeriodicBoundariesOn", periodic);
        if (periodic.equals("1")) {
            text = replace(text, "BoxSize", "50000.0"); // 0 in galaxy.param, refused with PERIODIC
        }
        Files.writeString(param, text);
        Path cfg = d.resolve("Config.sh");
        Files.writeString(cfg, config);
        return new Path[] {d, param, cfg};
    }

    /**
     * PERIODIC needs PMGRID and gas: without one of them the I/O check and the full run stop with one message, even
     * with one rank, and write no snapshot.
     */
    @Test
    void periodicWithoutPmgridOrGasRejected(@TempDir Path dir) throws Exception {
        String noPm = "PERIODIC without PMGRID is not supported";
        String noGas = "PERIODIC without gas is not supported yet";
        String[][] cases = {{"PERIODIC\n", "galaxy", noPm}, {"PERIODIC\nPMGRID=128\n", "galaxy", noGas},
            {"PERIODIC\n", "lcdm_gas", noPm}};
        for (String[] k : cases) {
            Path[] f = configured(dir, k[1], "1", k[0]);
            ByteArrayOutputStream err = new ByteArrayOutputStream();
            int rc = Main.run(new String[] {f[1].toString(), "--config", f[2].toString(), "--write-initial-snapshot"},
                    new PrintStream(new ByteArrayOutputStream()), new PrintStream(err));
            assertEquals(1, rc, k[1] + k[0]);
            assertEquals(k[2] + System.lineSeparator(), err.toString(), k[0]);
            assertTrue(!Files.exists(f[0].resolve("out/snapshot_000")), k[0]);

            // the same without the flag: the full run is refused as well, as a usage error
            ByteArrayOutputStream runErr = new ByteArrayOutputStream();
            rc = Main.run(new String[] {f[1].toString(), "--config", f[2].toString()},
                    new PrintStream(new ByteArrayOutputStream()), new PrintStream(runErr));
            assertEquals(1, rc, k[1] + k[0]);
            assertEquals(k[2] + System.lineSeparator(), runErr.toString(), k[0]);
        }
    }

    /** The I/O check computes no force: with PMGRID (non-periodic) it writes the snapshot as without it. */
    @Test
    void pmGridInitialSnapshotIsAccepted(@TempDir Path dir) throws Exception {
        Path[] f = configured(dir, "galaxy", "0", "PMGRID=128\n");
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        int rc = Main.run(new String[] {f[1].toString(), "--config", f[2].toString(), "--write-initial-snapshot"},
                new PrintStream(new ByteArrayOutputStream()), new PrintStream(err));
        assertEquals(0, rc, err.toString());
        assertTrue(Files.exists(f[0].resolve("out/snapshot_000")));
    }

    /** Non-periodic PMGRID with gas is refused: a full run stops after reading the ICs, before any log or snapshot. */
    @Test
    void nonPeriodicPmWithGasIsRejected(@TempDir Path dir) throws Exception {
        Path[] f = configured(dir, "gassphere", "0", "PMGRID=8\nENLARGEREGION=1.2\n");
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        int rc = Main.run(new String[] {f[1].toString(), "--config", f[2].toString()},
                new PrintStream(new ByteArrayOutputStream()), new PrintStream(err));
        assertEquals(1, rc);
        assertEquals("PMGRID with gas is not supported yet" + System.lineSeparator(), err.toString());
        assertTrue(!Files.exists(f[0].resolve("out/snapshot_000")), "nothing is written");
        assertTrue(!Files.exists(f[0].resolve("out/info.txt")), "no log files");
    }

    /** A PMGRID that is not a power of two is a usage error at the parse of the build options. */
    @Test
    void pmGridNotPowerOfTwoIsRejected(@TempDir Path dir) throws Exception {
        Path[] f = configured(dir, "galaxy", "0", "PMGRID=12\n");
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        int rc = Main.run(new String[] {f[1].toString(), "--config", f[2].toString()},
                new PrintStream(new ByteArrayOutputStream()), new PrintStream(err));
        assertEquals(1, rc);
        assertTrue(err.toString().contains("PMGRID=12 is not a power of 2"), err.toString());
        assertTrue(!Files.exists(f[0].resolve("out/info.txt")), "no log files");
    }

    /** The PM potential is not ported: COMPUTE_POTENTIAL_ENERGY with PMGRID stops, also with --dump-step0. */
    @Test
    void pmGridWithPotentialEnergyIsRejected(@TempDir Path dir) throws Exception {
        Path[] f = configured(dir, "galaxy", "0", "PMGRID=8\nCOMPUTE_POTENTIAL_ENERGY\n");
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        int rc = Main.run(new String[] {f[1].toString(), "--config", f[2].toString(), "--dump-step0",
            f[0].resolve("out/gdump_0").toString()}, new PrintStream(new ByteArrayOutputStream()),
                new PrintStream(err));
        assertEquals(1, rc);
        assertEquals("COMPUTE_POTENTIAL_ENERGY with PMGRID is not supported yet" + System.lineSeparator(),
                err.toString());
    }

    /**
     * {@code --dump-step0} with PMGRID=8 and ENLARGEREGION=1.2 on gassphere (isolated, with gas): the run ends, the
     * dump holds a non-zero finite {@code pm} for the particles, and rank 0 prints the PM region once, in C's place
     * (begrun.c: after {@code init()}, so after the start-up decomposition and the start-up {@code ngb iteration}
     * lines, before the decomposition of step 0).
     */
    @Test
    void dumpStep0WithPmGridIsAccepted(@TempDir Path dir) throws Exception {
        Path[] f = configured(dir, "gassphere", "0", "PMGRID=8\nENLARGEREGION=1.2\n");
        Path prefix = f[0].resolve("out/gdump_0");
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        int rc = Main.run(new String[] {f[1].toString(), "--config", f[2].toString(), "--dump-step0",
            prefix.toString()}, new PrintStream(out), new PrintStream(err));
        assertEquals(0, rc, err.toString());

        String text = out.toString();
        String region = "\nAllowed region for isolated PM mesh (coarse):\n";
        int at = text.indexOf(region);
        assertTrue(at >= 0, text);
        assertEquals(at, text.lastIndexOf(region), "printed once");
        assertTrue(text.indexOf("domain decomposition done.") < text.indexOf("ngb iteration")
                && text.lastIndexOf("ngb iteration") < at, text);
        assertTrue(text.indexOf("domain decomposition done.", at) > at, "the step-0 decomposition comes after");

        byte[] data = Files.readAllBytes(f[0].resolve("out/gdump_0.0"));
        int nl = 0;
        while (data[nl] != '\n') {
            nl++;
        }
        String[] header = new String(data, 0, nl, java.nio.charset.StandardCharsets.US_ASCII).split(" ");
        int nFields = Integer.parseInt(header[3]);
        int pmx = java.util.Arrays.asList(header).indexOf("pmx") - 4;
        assertTrue(pmx >= 0, String.join(" ", header));
        ByteBuffer b = ByteBuffer.wrap(data, nl + 1, data.length - nl - 1).order(ByteOrder.LITTLE_ENDIAN);
        long n = b.getLong();
        assertEquals(1472, n);
        int nonZero = 0;
        for (long i = 0; i < n; i++) {
            b.getLong(); // id
            double[] rec = new double[nFields];
            for (int k = 0; k < nFields; k++) {
                rec[k] = b.getDouble();
            }
            double pm = Math.sqrt(rec[pmx] * rec[pmx] + rec[pmx + 1] * rec[pmx + 1] + rec[pmx + 2] * rec[pmx + 2]);
            assertTrue(Double.isFinite(pm), "particle " + i);
            if (pm > 0) {
                nonZero++;
            }
        }
        assertEquals(n, nonZero, "every particle has a PM force");
    }

    @Test
    void malformedDumpStepsDoNotBreakTheIoCheck(@TempDir Path dir) throws Exception {
        Path param = paramCopy("galaxy", dir);
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        int rc = Main.run(new String[] {param.toString(), "--write-initial-snapshot"},
                new PrintStream(new ByteArrayOutputStream()), new PrintStream(err),
                java.util.Map.of(Main.DUMP_STEPS_VARIABLE, "not,a,number"));
        assertEquals(0, rc, err.toString());
        assertTrue(Files.exists(dir.resolve("out/snapshot_000")));
    }
}
