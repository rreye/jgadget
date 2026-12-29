// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.app;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.PrintStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Full runs of {@link Main} under FastMPJ (smdev) through {@code bin/jgadget}: the galaxy example for two complete
 * steps after step 0, on 2 and 4 ranks, against the same run in this JVM with one rank. Exercises the MPI
 * collectives of the run (the gathers and reductions of {@code timings.txt}, the collective snapshot, the
 * exports of the tree walk) at run time.
 */
class MainIT {

    /**
     * Two steps of 3/2048 after step 0 (the C reference step grid of galaxy); MaxSizeTimestep must stay below
     * TimeMax - TimeBegin (C: endrun(818) otherwise).
     */
    private static final String TIME_MAX = "0.0029296875";

    private static Path param(Path dir) throws Exception {
        Path res = Path.of(System.getProperty("user.dir"), "target", "test-classes");
        String text = Files.readString(res.resolve("params/galaxy.param"));
        text = replace(text, "InitCondFile", res.resolve("ics/galaxy_littleendian.dat").toString());
        text = replace(text, "OutputDir", dir.resolve("out") + "/");
        text = replace(text, "TimeMax", TIME_MAX);
        text = replace(text, "MaxSizeTimestep", "0.002");
        text = replace(text, "TimeBetStatistics", "0.001");
        text = replace(text, "BufferSize", "4");
        Path f = dir.resolve("galaxy.param");
        Files.writeString(f, text);
        return f;
    }

    private static String replace(String text, String tag, String value) {
        Matcher m = Pattern.compile("^(" + tag + "\\s+)\\S+", Pattern.MULTILINE).matcher(text);
        assertTrue(m.find(), tag);
        return m.replaceFirst(Matcher.quoteReplacement(m.group(1) + value));
    }

    /** Runs {@code bin/jgadget np} and returns its output (stdout and stderr). */
    private static String launch(int np, Path param) throws Exception {
        return launch(np, param, Map.of());
    }

    private static String launch(int np, Path param, Map<String, String> env, String... more) throws Exception {
        String fmpjHome = System.getenv("FMPJ_HOME");
        assertTrue(fmpjHome != null && !fmpjHome.isEmpty(), "FMPJ_HOME must be set to run the it profile");
        File root = new File(System.getProperty("user.dir"));
        ProcessBuilder pb = new ProcessBuilder(new File(root, "bin/jgadget").getPath(), String.valueOf(np),
                param.toString());
        pb.command().addAll(List.of(more));
        pb.environment().remove("JGADGET_MAIN");
        pb.environment().put(Main.DUMP_STEPS_VARIABLE, "0");
        pb.environment().putAll(env);
        pb.redirectErrorStream(true);
        File log = File.createTempFile("mainit-", ".log");
        log.deleteOnExit();
        pb.redirectOutput(log);
        Process p = pb.start();
        if (!p.waitFor(300, TimeUnit.SECONDS)) {
            p.descendants().forEach(ProcessHandle::destroyForcibly);
            p.destroyForcibly();
            fail("launcher timed out after 300 s:\n" + Files.readString(log.toPath(), StandardCharsets.UTF_8));
        }
        String out = Files.readString(log.toPath(), StandardCharsets.UTF_8);
        assertEquals(0, p.exitValue(), out);
        return out;
    }

    private static long dumpCount(Path file) throws Exception {
        byte[] data = Files.readAllBytes(file);
        int nl = 0;
        while (data[nl] != '\n') {
            nl++;
        }
        return ByteBuffer.wrap(data, nl + 1, 8).order(ByteOrder.LITTLE_ENDIAN).getLong();
    }

    private static int count(String text, String needle) {
        int n = 0;
        for (int i = text.indexOf(needle); i >= 0; i = text.indexOf(needle, i + needle.length())) {
            n++;
        }
        return n;
    }

    @Test
    void galaxyStepOnTwoAndFourRanks(@TempDir Path dir) throws Exception {
        Path serialDir = Files.createDirectories(dir.resolve("np1"));
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        int rc = Main.run(new String[] {param(serialDir).toString()}, new PrintStream(new ByteArrayOutputStream()),
                new PrintStream(err, true, StandardCharsets.UTF_8), Map.of(Main.DUMP_STEPS_VARIABLE, "0"));
        assertEquals(0, rc, err.toString(StandardCharsets.UTF_8));
        String energy1 = Files.readString(serialDir.resolve("out/energy.txt"));

        for (int np : new int[] {2, 4}) {
            Path d = Files.createDirectories(dir.resolve("np" + np));
            String out = launch(np, param(d));
            Path o = d.resolve("out");
            assertEquals(3, count(out, "Begin Step "), out);
            assertTrue(count(out, "domain decomposition done.") >= 2, out);
            assertEquals(energy1, Files.readString(o.resolve("energy.txt")), "energy.txt of np=" + np);
            String cpu = Files.readString(o.resolve("cpu.txt"));
            assertTrue(cpu.startsWith("Step 0, Time: 0, CPUs: " + np + "\n"), cpu);
            String timings = Files.readString(o.resolve("timings.txt"));
            assertEquals(4, count(timings, "Step= "), timings);
            assertEquals(4, count(timings, "  iter= 1\n"), timings);
            assertTrue(!timings.contains("ex-frac= 0  "), timings);
            long total = 0;
            for (int r = 0; r < np; r++) {
                total += dumpCount(o.resolve("gdump_0." + r));
            }
            assertEquals(60000, total);
            assertTrue(Files.exists(o.resolve("snapshot_000")));
            assertTrue(!Files.exists(o.resolve("info.txt.1")) && !Files.exists(o.resolve("gdump_0." + np)));
        }
    }

    /**
     * From the final snapshot of one job, with twice its TimeMax, another job writes the files of the same start in
     * this JVM, appending to the logs that were there. No output time falls in the run ({@code TimeBetSnapshot} is
     * 0.5): 002 is its final snapshot.
     */
    @Test
    void startFromSnapshotOnTwoRanks(@TempDir Path dir) throws Exception {
        Path first = Files.createDirectories(dir.resolve("first"));
        launch(2, param(first));
        Path from = first.resolve("out/snapshot_001");
        Path[] params = new Path[2];
        for (int i = 0; i < 2; i++) {
            Path d = Files.createDirectories(dir.resolve(i == 0 ? "mpi" : "threads"));
            params[i] = param(d);
            String text = replace(Files.readString(params[i]), "InitCondFile", from.toString());
            Files.writeString(params[i], replace(text, "TimeMax", "0.005859375"));
            Files.writeString(Files.createDirectories(d.resolve("out")).resolve("info.txt"), "earlier\n");
        }
        String out = launch(2, params[0], Map.of(), "2");
        assertEquals(1, count(out, "Starting from snapshot " + from + " at Time = " + TIME_MAX
                + "; the next snapshot is number 2\n"), out);
        assertEquals(3, count(out, "Begin Step "), out);

        ByteArrayOutputStream err = new ByteArrayOutputStream();
        int rc = Main.run(new String[] {params[1].toString(), "2", "--threads", "2"},
                new PrintStream(new ByteArrayOutputStream()), new PrintStream(err, true, StandardCharsets.UTF_8),
                Map.of());
        assertEquals(0, rc, err.toString(StandardCharsets.UTF_8));
        Path mpi = dir.resolve("mpi/out");
        Path threads = dir.resolve("threads/out");
        String info = Files.readString(mpi.resolve("info.txt"));
        assertTrue(info.startsWith("earlier\n"), "the logs go on after what they hold: " + info);
        for (String f : new String[] {"info.txt", "energy.txt", "snapshot_002"}) {
            assertEquals(-1, Files.mismatch(threads.resolve(f), mpi.resolve(f)), f);
        }
        assertTrue(!Files.exists(mpi.resolve("snapshot_000")) && !Files.exists(mpi.resolve("snapshot_001"))
                && !Files.exists(mpi.resolve("snapshot_003")));
    }

    /** Stops after step 1 as with a {@code stop} file, resumes in another job and writes the files of a whole run. */
    @Test
    void stoppedAndResumedRunWritesTheSameFiles(@TempDir Path dir) throws Exception {
        for (int np : new int[] {1, 2, 4}) {
            Path whole = Files.createDirectories(dir.resolve("whole" + np));
            Path parts = Files.createDirectories(dir.resolve("parts" + np));
            launch(np, param(whole));
            Path partsParam = param(parts);
            launch(np, partsParam, Map.of(Main.STOP_FILE_AT_STEP_VARIABLE, "1"));
            assertTrue(Files.exists(parts.resolve("out/restart." + (np - 1))));
            assertTrue(!Files.exists(parts.resolve("out/snapshot_001")), "no final snapshot when stopped");
            String out = launch(np, partsParam, Map.of(), "1");
            assertEquals(1, count(out, "Begin Step "), out);
            for (String f : new String[] {"info.txt", "energy.txt"}) {
                assertEquals(Files.readString(whole.resolve("out/" + f)), Files.readString(parts.resolve("out/" + f)),
                        f + " of np=" + np);
            }
            for (String f : new String[] {"snapshot_000", "snapshot_001"}) {
                assertEquals(-1, Files.mismatch(whole.resolve("out/" + f), parts.resolve("out/" + f)),
                        f + " of np=" + np);
            }
        }
    }
}
