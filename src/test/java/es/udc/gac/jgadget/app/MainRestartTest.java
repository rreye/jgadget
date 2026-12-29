// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.app;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.io.GadgetHeader;
import es.udc.gac.jgadget.io.IcLoader;
import es.udc.gac.jgadget.particles.Particles;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Runs of galaxy through {@link Main#run} that stop, save and resume, and runs of galaxy and gassphere that start from
 * a snapshot, with their files on disk.
 */
class MainRestartTest {

    private static final Map<String, String> NO_ENV = Map.of();
    private static final Map<String, String> STOP_AT_3 = Map.of(Main.STOP_FILE_AT_STEP_VARIABLE, "3");

    @TempDir
    Path dir;

    /** What a run printed. */
    private record Printed(String out, String err) {
    }

    /** Eight steps of 3/2048 after step 0, with snapshots at 0, 0.002 and 0.009 and at the end. */
    private Path param(String name, Map<String, String> overrides) throws IOException {
        Map<String, String> o = new HashMap<>(Map.of("TimeMax", "0.01171875", "TimeBetStatistics", "0.003",
                "OutputListOn", "1", "MaxSizeTimestep", "0.002", "BufferSize", "4"));
        Path times = dir.resolve("times.txt");
        Files.writeString(times, "0\n0.002\n0.009\n");
        o.put("OutputListFilename", times.toString());
        o.put("InitCondFile", TestResources.path("ics/galaxy_littleendian.dat").toString());
        o.put("OutputDir", dir.resolve(name) + "/");
        o.putAll(overrides);
        return write(name, "params/galaxy.param", o);
    }

    /** The parameter file {@code name}: that of an example with the values {@code o}. */
    private Path write(String name, String example, Map<String, String> o) throws IOException {
        String text = Files.readString(TestResources.path(example));
        for (Map.Entry<String, String> e : o.entrySet()) {
            Matcher m = Pattern.compile("^(" + e.getKey() + "\\s+)\\S+", Pattern.MULTILINE).matcher(text);
            assertTrue(m.find(), e.getKey());
            text = m.replaceFirst(Matcher.quoteReplacement(m.group(1) + e.getValue()));
        }
        Path f = dir.resolve(name + ".param");
        Files.writeString(f, text);
        return f;
    }

    private static Printed run(int wantCode, Map<String, String> env, Path param, String... more) {
        List<String> args = new ArrayList<>(List.of(param.toString()));
        args.addAll(Arrays.asList(more));
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        int code = Main.run(args.toArray(new String[0]), new PrintStream(out), new PrintStream(err), env);
        assertEquals(wantCode, code, err.toString());
        return new Printed(out.toString(), err.toString());
    }

    private static List<String> names(Path out, String prefix) throws IOException {
        try (Stream<Path> files = Files.list(out)) {
            return files.map(f -> f.getFileName().toString()).filter(n -> n.startsWith(prefix)).sorted().toList();
        }
    }

    private static List<String> lines(Path file, String part) throws IOException {
        return Files.readAllLines(file).stream().filter(l -> l.contains(part)).toList();
    }

    private static List<String> totalForces(Path out) throws IOException {
        return lines(out.resolve("timings.txt"), "total-Nf=").stream()
                .map(l -> l.substring(0, l.indexOf("  ex-frac"))).toList();
    }

    /** The files of the resumed run, logs included, are those of the run that did not stop. */
    @Test
    void stoppedAndResumedRunWritesTheSameFiles() throws Exception {
        for (String np : new String[] {"1", "2"}) {
            Path whole = param("whole" + np, Map.of());
            Path parts = param("parts" + np, Map.of());
            Path a = dir.resolve("whole" + np);
            Path b = dir.resolve("parts" + np);
            run(0, NO_ENV, whole, "--threads", np);

            run(0, STOP_AT_3, parts, "--threads", np);
            assertEquals(List.of("snapshot_000", "snapshot_001"), names(b, "snapshot_"), "no final snapshot");
            assertEquals(4, lines(b.resolve("info.txt"), "Begin Step").size());
            assertEquals(Integer.parseInt(np), names(b, "restart.").size());
            assertFalse(Files.exists(b.resolve("cont")), "only for the time limit");

            // the variable still set does not stop it again
            run(0, STOP_AT_3, parts, "1", "--threads", np);
            assertEquals(List.of("snapshot_000", "snapshot_001", "snapshot_002", "snapshot_003"),
                    names(b, "snapshot_"));
            for (String f : names(a, "snapshot_")) {
                assertArrayEquals(Files.readAllBytes(a.resolve(f)), Files.readAllBytes(b.resolve(f)), f);
            }
            for (String f : new String[] {"info.txt", "energy.txt"}) {
                assertEquals(Files.readString(a.resolve(f)), Files.readString(b.resolve(f)), f);
            }
            assertEquals(totalForces(a), totalForces(b));
            assertEquals(lines(a.resolve("cpu.txt"), "Step "), lines(b.resolve("cpu.txt"), "Step "));
        }
    }

    /** A stop file from before the run is honoured after the first step and removed. */
    @Test
    void stopFilePresentAtTheStart() throws Exception {
        Path param = param("out", Map.of());
        Path out = Files.createDirectories(dir.resolve("out"));
        Files.createFile(out.resolve("stop"));
        run(0, NO_ENV, param, "--threads", "2");
        assertFalse(Files.exists(out.resolve("stop")));
        assertEquals(1, lines(out.resolve("info.txt"), "Begin Step").size());
        assertEquals(List.of("restart.0", "restart.1"), names(out, "restart."));
    }

    /**
     * The time limit leaves {@code cont} and, with {@code ResubmitOn}, runs the command once, through the shell and
     * with the logs already closed: the command lists the files that this process, its parent, has open.
     */
    @Test
    void timeLimitResubmits() throws Exception {
        assumeTrue(Files.isDirectory(Path.of("/proc/self/fd")), "needs /proc");
        Path listing = dir.resolve("open-files");
        // a parameter value has no blanks
        String command = "ls${IFS}-l${IFS}/proc/$PPID/fd>>" + listing + ";exit${IFS}3";
        Path out = dir.resolve("out");
        Map<String, String> limit = Map.of("TimeLimitCPU", "0", "ResubmitCommand", command);

        run(0, NO_ENV, param("out", limit), "--threads", "2");
        assertTrue(Files.exists(out.resolve("cont")));
        assertFalse(Files.exists(listing), "ResubmitOn is 0");

        Map<String, String> resubmit = new HashMap<>(limit);
        resubmit.put("ResubmitOn", "1");
        Printed p = run(0, NO_ENV, param("out", resubmit), "1", "--threads", "2");
        assertEquals(1, p.out().lines().filter("reaching time-limit. stopping."::equals).count(), p.out());
        assertTrue(Files.exists(out.resolve("cont")));
        assertEquals(2, lines(out.resolve("info.txt"), "Begin Step").size(), "one step each time");
        List<String> open = Files.readAllLines(listing);
        assertEquals(1, open.stream().filter(l -> l.startsWith("total ")).count(), "run once: " + open);
        assertTrue(open.size() > 3, open.toString());
        assertTrue(open.stream().noneMatch(l -> l.contains(out.toString())), open.toString());

        // stopped by the file: not resubmitted, and the cont of the previous stop has been removed
        Files.delete(listing);
        resubmit.put("TimeLimitCPU", "36000");
        run(0, Map.of(Main.STOP_FILE_AT_STEP_VARIABLE, "2"), param("out", resubmit), "1", "--threads", "2");
        assertFalse(Files.exists(out.resolve("cont")));
        assertFalse(Files.exists(listing));
    }

    /** The run itself has ended well, so its exit code stays 0; a command that ends well is not mentioned. */
    @Test
    void failedResubmitCommandIsReported() throws Exception {
        for (int code : new int[] {0, 3}) {
            Path param = param("out", Map.of("TimeLimitCPU", "0", "ResubmitOn", "1", "ResubmitCommand",
                    "exit${IFS}" + code));
            Printed p = run(0, NO_ENV, param, "--threads", "2");
            assertEquals(code == 0 ? List.of() : List.of("ResubmitCommand ended with exit code 3"),
                    p.err().lines().filter(l -> l.contains("ResubmitCommand")).toList(), p.err());
        }
    }

    /** As C's {@code do ... while}: a step of length zero, and the last snapshot is written again. */
    @Test
    void finishedRunResumedDoesOneMoreStep() throws Exception {
        Path param = param("out", Map.of("TimeMax", "0.005859375"));
        Path out = dir.resolve("out");
        run(0, NO_ENV, param, "--threads", "2");
        List<String> snapshots = names(out, "snapshot_");
        assertEquals(List.of("snapshot_000", "snapshot_001", "snapshot_002"), snapshots);
        Path last = out.resolve("snapshot_002");
        Files.write(last, new byte[0]);

        run(0, NO_ENV, param, "1", "--threads", "2");
        assertEquals(snapshots, names(out, "snapshot_"));
        assertTrue(Files.size(last) > 0, "overwritten");
        List<String> steps = lines(out.resolve("info.txt"), "Begin Step");
        assertEquals(6, steps.size(), steps.toString());
        assertEquals("Begin Step 4, Time: 0.00585938, Systemstep: 0.00146484", steps.get(4));
        assertEquals("Begin Step 5, Time: 0.00585938, Systemstep: 0", steps.get(5));
    }

    /** What can't change is reported once, by rank 0; {@code parameters-usedvalues} holds what was given, as in C. */
    @Test
    void ignoredParametersAreReported() throws Exception {
        run(0, STOP_AT_3, param("out", Map.of()), "--threads", "2");
        Path changed = param("out", Map.of("HubbleParam", "0.123", "ErrTolForceAcc", "0.004"));
        Printed p = run(0, Map.of(Main.STOP_AFTER_STEP_VARIABLE, "7"), changed, "1", "--threads", "2");
        List<String> ignored = p.out().lines().filter(l -> l.contains("is ignored")).toList();
        assertEquals(1, ignored.size(), p.out());
        assertTrue(ignored.get(0).startsWith("HubbleParam = 0.123 "), ignored.get(0));
        assertEquals(1, lines(dir.resolve("out/parameters-usedvalues"), "0.123").size());
        // the outputs use the saved value
        ByteBuffer snapshot = ByteBuffer.wrap(Files.readAllBytes(dir.resolve("out/snapshot_002")))
                .order(ByteOrder.LITTLE_ENDIAN);
        assertNotEquals(0.123, GadgetHeader.read(snapshot.slice(4, 256).order(ByteOrder.LITTLE_ENDIAN)).hubbleParam);
    }

    /** The parameter file given is checked as for a new run, although the saved value is the one that counts. */
    @Test
    void givenParametersAreValidated() throws Exception {
        run(0, STOP_AT_3, param("out", Map.of()));
        String before = Files.readString(dir.resolve("out/info.txt"));
        Printed p = run(1, NO_ENV, param("out", Map.of("PeriodicBoundariesOn", "1")), "1");
        assertTrue(p.err().contains("PeriodicBoundariesOn"), p.err());
        assertEquals(before, Files.readString(dir.resolve("out/info.txt")));
    }

    /**
     * The file of one task comes from another run stopped at the same step. After step 0 {@code Time} is 0 in both and
     * only the timeline tells them apart; later another {@code MaxSizeTimestep} gives another {@code Time}.
     */
    @Test
    void fileOfAnotherRunFails() throws Exception {
        for (String[] k : new String[][] {{"0", "TimeMax", "0.0234375"}, {"3", "MaxSizeTimestep", "0.001"}}) {
            Map<String, String> stop = Map.of(Main.STOP_FILE_AT_STEP_VARIABLE, k[0]);
            Path param = param("mine" + k[0], Map.of());
            run(0, stop, param, "--threads", "3");
            run(0, stop, param("other" + k[0], Map.of(k[1], k[2])), "--threads", "3");
            Path mine = dir.resolve("mine" + k[0]);
            Files.copy(dir.resolve("other" + k[0]).resolve("restart.1"), mine.resolve("restart.1"),
                    StandardCopyOption.REPLACE_EXISTING);
            String info = Files.readString(mine.resolve("info.txt"));
            Printed p = assertTimeoutPreemptively(Duration.ofSeconds(60),
                    () -> run(1, NO_ENV, param, "1", "--threads", "3"));
            assertTrue(p.err().contains("task 1: ") && p.err().contains("not consistent with the one on task 0"),
                    p.err());
            assertEquals(info, Files.readString(mine.resolve("info.txt")));
        }
    }

    @Test
    void truncatedFileOfOneTaskFails() throws Exception {
        Path param = param("out", Map.of());
        run(0, STOP_AT_3, param, "--threads", "2");
        Path file = dir.resolve("out/restart.1");
        byte[] whole = Files.readAllBytes(file);
        Files.write(file, Arrays.copyOf(whole, whole.length - 10));
        String info = Files.readString(dir.resolve("out/info.txt"));
        Printed p = assertTimeoutPreemptively(Duration.ofSeconds(60),
                () -> run(1, NO_ENV, param, "1", "--threads", "2"));
        assertTrue(p.err().contains("task 1: ") && p.err().contains("restart.1 is truncated"), p.err());
        assertEquals(info, Files.readString(dir.resolve("out/info.txt")));
    }

    /**
     * The commands of {@code README.md} to recover the restart files: the new ones, the previous ones, and the previous
     * one of the task {@code N}, which still has a new one.
     */
    private static List<String> recoveryCommands() throws IOException {
        String text = Files.readString(Path.of(System.getProperty("user.dir"), "README.md"));
        int from = text.indexOf("### If a job dies while it writes the restart files");
        assertTrue(from >= 0, "the section of README.md");
        Matcher m = Pattern.compile("```sh\n(.*?)```", Pattern.DOTALL)
                .matcher(text.substring(from, text.indexOf("\n## ", from)));
        List<String> commands = m.results().map(r -> r.group(1)).toList();
        assertEquals(3, commands.size(), commands.toString());
        return commands;
    }

    private static void shell(Path in, String commands) throws Exception {
        shell(in, commands, true);
    }

    private static void shell(Path in, String commands, boolean works) throws Exception {
        Process p = new ProcessBuilder("/bin/sh", "-e", "-c", commands).directory(in.toFile())
                .redirectErrorStream(true).start();
        String printed = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
        assertEquals(works, p.waitFor() == 0, printed);
    }

    /** What a write that was cut short leaves: the length in the header is written last. */
    private static byte[] incomplete(byte[] file) {
        byte[] cut = Arrays.copyOf(file, file.length / 2);
        Arrays.fill(cut, 12, 20, (byte) 0);
        return cut;
    }

    /**
     * Follows the procedure of {@code README.md} from what a job can leave if it dies while it replaces the files of
     * step 2 by those of step 4, and goes on to the end of the run.
     */
    @Test
    void diedBetweenRenamesCanBeRecovered() throws Exception {
        run(0, NO_ENV, param("whole", Map.of()), "--threads", "2");
        Path whole = dir.resolve("whole");
        Path param = param("out", Map.of());
        Path out = dir.resolve("out");
        run(0, Map.of(Main.STOP_FILE_AT_STEP_VARIABLE, "1"), param, "--threads", "2");
        run(0, STOP_AT_3, param, "1", "--threads", "2");
        byte[][] previous = new byte[2][];
        byte[][] next = new byte[2][];
        for (int r = 0; r < 2; r++) {
            previous[r] = Files.readAllBytes(out.resolve("restart." + r + ".bak"));
            next[r] = Files.readAllBytes(out.resolve("restart." + r));
        }

        Map<String, byte[]> done = Map.of("restart.0", next[0], "restart.0.bak", previous[0]);
        // the second task was between its two renames, or had done none; then both were between them
        recover(whole, param, with(done, "restart.1.bak", previous[1], "restart.1.tmp", next[1]), "not found", null, -1,
                4);
        recover(whole, param, with(done, "restart.1", previous[1], "restart.1.tmp", next[1]), "not consistent", null,
                -1, 4);
        Map<String, byte[]> between = Map.of("restart.0.bak", previous[0], "restart.0.tmp", next[0], "restart.1.bak",
                previous[1]);
        recover(whole, param, with(between, "restart.1.tmp", next[1]), "not found", null, -1, 4);
        // the same, with a new file that the disk has lost in part
        recover(whole, param, with(between, "restart.1.tmp", Arrays.copyOf(next[1], next[1].length - 10)), "not found",
                "truncated", -1, 2);
        recover(whole, param, with(done, "restart.1.bak", previous[1], "restart.1.tmp",
                Arrays.copyOf(next[1], next[1].length - 10)), "not found", "truncated", 0, 2);
        // while the first task undid its renames, after a failure of the second one
        recover(whole, param, Map.of("restart.0.bak", previous[0], "restart.1", previous[1]), "not found", "not found",
                -1, 2);
        // the same, but one task had not undone its own yet
        recover(whole, param, with(done, "restart.1", previous[1]), "not consistent", "not consistent", 0, 2);
        recover(whole, param, Map.of("restart.0", previous[0], "restart.1", next[1], "restart.1.bak", previous[1]),
                "not consistent", "not consistent", 1, 2);
        goingBackWithoutACopyDeletesNothing(out, between);
        // before the renames there is nothing to recover, but the procedure does no harm
        Map<String, byte[]> writing = Map.of("restart.0", previous[0], "restart.0.tmp", next[0], "restart.1",
                previous[1], "restart.1.tmp", incomplete(next[1]));
        recover(whole, param, writing, null, "damaged", -1, 2);
    }

    /** The copy is not there, or it is empty. */
    private static void goingBackWithoutACopyDeletesNothing(Path out, Map<String, byte[]> files) throws Exception {
        for (String copy : new String[] {"", " && mkdir restart-copy"}) {
            shell(out, "rm -rf restart.* restart-copy" + copy);
            for (Map.Entry<String, byte[]> e : files.entrySet()) {
                Files.write(out.resolve(e.getKey()), e.getValue());
            }
            shell(out, recoveryCommands().get(1), false);
            assertEquals(files.keySet().stream().sorted().toList(), names(out, "restart."), "copy:" + copy);
            for (Map.Entry<String, byte[]> e : files.entrySet()) {
                assertArrayEquals(e.getValue(), Files.readAllBytes(out.resolve(e.getKey())), e.getKey());
            }
        }
    }

    private static Map<String, byte[]> with(Map<String, byte[]> files, Object... more) {
        Map<String, byte[]> all = new HashMap<>(files);
        for (int i = 0; i < more.length; i += 2) {
            all.put((String) more[i], (byte[]) more[i + 1]);
        }
        return all;
    }

    /**
     * @param files         what the job has left
     * @param refusal       why the run can't be resumed from them, or {@code null} if it can
     * @param secondRefusal why it can't be resumed from the new files, or {@code null} if it can
     * @param later         the task that still has a new file after going back to the previous ones, or -1
     * @param steps         the steps done in the files recovered
     */
    private static void recover(Path whole, Path param, Map<String, byte[]> files, String refusal,
            String secondRefusal, int later, int steps) throws Exception {
        Path out = whole.resolveSibling("out");
        shell(out, "rm -rf restart.* restart-copy snapshot_002 snapshot_003");
        for (Map.Entry<String, byte[]> e : files.entrySet()) {
            Files.write(out.resolve(e.getKey()), e.getValue());
        }
        if (refusal != null) {
            assertRefused(param, refusal);
        }
        List<String> commands = recoveryCommands();
        shell(out, commands.get(0));
        if (secondRefusal != null) {
            assertRefused(param, secondRefusal);
            shell(out, commands.get(1));
        }
        if (later >= 0) {
            Matcher m = Pattern.compile("task (\\d+): the restart file \\S+ is of step (\\d+), not consistent with the"
                    + " one on task 0, of step (\\d+)").matcher(assertRefused(param, "not consistent"));
            assertTrue(m.find());
            String n = Integer.parseInt(m.group(2)) > Integer.parseInt(m.group(3)) ? m.group(1) : "0";
            assertEquals(String.valueOf(later), n);
            shell(out, commands.get(2).replace("N", n));
        }
        Printed p = run(0, NO_ENV, param, "1", "--threads", "2");
        assertTrue(p.out().contains("Resuming after " + steps + " steps"), p.out());
        assertEquals(names(whole, "snapshot_"), names(out, "snapshot_"));
        for (String f : names(whole, "snapshot_")) {
            assertArrayEquals(Files.readAllBytes(whole.resolve(f)), Files.readAllBytes(out.resolve(f)), f);
        }
    }

    private static String assertRefused(Path param, String why) {
        Printed p = run(1, NO_ENV, param, "1", "--threads", "2");
        assertTrue(p.err().contains(why), p.err());
        return p.err();
    }

    /** One task can't write in the middle of the run: it stops with a message and the previous files stay. */
    @Test
    void failedWriteDuringTheLoopStopsTheRun() throws Exception {
        run(0, STOP_AT_3, param("out", Map.of()), "--threads", "2");
        Path out = dir.resolve("out");
        byte[][] before = {Files.readAllBytes(out.resolve("restart.0")), Files.readAllBytes(out.resolve("restart.1"))};
        Files.createDirectories(out.resolve("restart.1.tmp/occupied"));
        Path always = param("out", Map.of("CpuTimeBetRestartFile", "0"));
        Printed p = assertTimeoutPreemptively(Duration.ofSeconds(60),
                () -> run(1, NO_ENV, always, "1", "--threads", "2"));
        assertTrue(p.err().contains("task 1: ") && p.err().contains("restart.1.tmp"), p.err());
        assertEquals(5, lines(out.resolve("info.txt"), "Begin Step").size(), "one more step");
        assertEquals(List.of("snapshot_000", "snapshot_001"), names(out, "snapshot_"));
        for (int r = 0; r < 2; r++) {
            assertArrayEquals(before[r], Files.readAllBytes(out.resolve("restart." + r)), "restart." + r);
        }
        assertFalse(Files.exists(out.resolve("restart.0.tmp")));
    }

    @Test
    void whatCannotBeResumedIsRejected() throws Exception {
        Path param = param("out", Map.of());
        Path out = Files.createDirectories(dir.resolve("out"));
        Files.writeString(out.resolve("info.txt"), "earlier\n");
        Printed p = run(1, NO_ENV, param, "1", "--threads", "2");
        assertTrue(p.err().contains("restart.0 not found"), p.err());
        for (String flag : new String[] {"3", "-1"}) {
            p = run(1, NO_ENV, param, flag);
            assertTrue(p.err().startsWith("RestartFlag " + flag), p.err());
        }
        p = run(1, NO_ENV, param, "1", "--write-initial-snapshot");
        assertTrue(p.err().contains("RestartFlag 1"), p.err());
        p = run(1, NO_ENV, param, "1", "--dump-step0", dir.resolve("d").toString());
        assertTrue(p.err().contains("RestartFlag 1"), p.err());
        p = run(1, Map.of(Main.STOP_FILE_AT_STEP_VARIABLE, "x"), param);
        assertTrue(p.err().startsWith(Main.STOP_FILE_AT_STEP_VARIABLE + ": 'x'"), p.err());
        p = run(1, NO_ENV, param, "2", "--write-initial-snapshot");
        assertTrue(p.err().startsWith("RestartFlag 2 ") && p.err().contains("--write-initial-snapshot"), p.err());
        assertEquals("earlier\n", Files.readString(out.resolve("info.txt")));
    }

    // ------------------------------------------------------------------ start from a snapshot (RestartFlag 2)

    private static final List<String> EXAMPLES = List.of("galaxy", "gassphere");

    /**
     * The run of an example that writes the snapshot 001 to start from, or that starts from it if {@code from} is
     * given. The time of its header is the output time truncated to the timeline of the first run (TimeMax / 2^28), and
     * the one from there to TimeMax is finer, so that output can fall on tick 0 or later:
     * <ul>
     *   <li>galaxy, output times 0, 0.002 and 0.009, TimeMax 0.01171875: 0.49 old ticks lost are 0.59 new ones. Tick 0:
     *       skipped, and 002 is the output at 0.009.
     *   <li>gassphere, output times 0, 0.05 and 0.07, TimeMax 0.09375: 0.53 old ticks lost are 1.14 new ones. Tick 1:
     *       written again at once, as C does, so 002 is one tick after 001 and 003 is the output at 0.07.
     * </ul>
     */
    private Path example(String example, String name, Path from, Map<String, String> overrides) throws IOException {
        Map<String, String> o = new HashMap<>();
        if (from != null) {
            o.put("InitCondFile", from.toString());
        }
        if (example.equals("galaxy")) {
            o.putAll(overrides);
            return param(name, o);
        }
        Path times = dir.resolve("times-gassphere.txt");
        Files.writeString(times, "0\n0.05\n0.07\n");
        o.putIfAbsent("InitCondFile", TestResources.path("ics/gassphere_littleendian.dat").toString());
        o.putAll(Map.of("TimeMax", "0.09375", "OutputListOn", "1", "OutputListFilename", times.toString(),
                "TimeBetStatistics", "0.01", "PartAllocFactor", "3", "OutputDir", dir.resolve(name) + "/"));
        o.putAll(overrides);
        return write(name, "params/gassphere.param", o);
    }

    /** The times of the snapshots from 002 on of a start from 001: see {@link #example}. */
    private static void assertSnapshotsAfterTheStart(String example, Path out, double start) throws IOException {
        double[] times = example.equals("galaxy") ? new double[] {0.009, 0.01171875}
                : new double[] {0.05, 0.07, 0.09375};
        for (int i = 0; i < times.length; i++) {
            double t = header(out.resolve("snapshot_00" + (i + 2))).time;
            assertEquals(times[i], t, 4e-10, example + " 00" + (i + 2)); // one old tick of gassphere is 3.5e-10
        }
        if (example.equals("gassphere")) {
            assertEquals((0.09375 - start) / (1 << 28), header(out.resolve("snapshot_002")).time - start, 1e-15,
                    "one tick later");
        }
        assertFalse(Files.exists(out.resolve("snapshot_00" + (times.length + 2))));
    }

    private static GadgetHeader header(Path snapshot) throws IOException {
        ByteBuffer b = ByteBuffer.wrap(Files.readAllBytes(snapshot));
        return GadgetHeader.read(b.slice(4, GadgetHeader.SIZE).order(ByteOrder.LITTLE_ENDIAN));
    }

    private static String startLine(Path from, double time, int next) {
        return "Starting from snapshot " + from + " at Time = " + time + "; the next snapshot is number " + next;
    }

    /** The run is a new one, of its own timeline, numbered after the snapshot; the time given is only recorded. */
    @Test
    void startFromSnapshot() throws Exception {
        for (String example : EXAMPLES) {
            run(0, NO_ENV, example(example, example, null, Map.of()), "--threads", "2");
            Path from = dir.resolve(example).resolve("snapshot_001");
            double start = header(from).time;
            assertEquals(example.equals("galaxy") ? 0.002 : 0.05, start, 1e-9);

            Printed p = run(0, NO_ENV, example(example, example + "2", from, Map.of()), "2", "--threads", "2");
            Path out = dir.resolve(example + "2");
            assertEquals(1, p.out().lines().filter(startLine(from, start, 2)::equals).count(), p.out());
            assertFalse(Files.exists(out.resolve("snapshot_000")) || Files.exists(out.resolve("snapshot_001")));
            assertSnapshotsAfterTheStart(example, out, start);
            assertEquals(RunLogs.infoLine(0, start, 0, false).strip(),
                    lines(out.resolve("info.txt"), "Begin Step").get(0));
            List<String> given = lines(out.resolve("parameters-usedvalues"), "TimeBegin");
            assertEquals(lines(dir.resolve(example).resolve("parameters-usedvalues"), "TimeBegin"), given);
            assertTrue(given.size() == 1 && given.get(0).matches("TimeBegin\\s+0"), given.toString());
        }
    }

    /** Unlike a resumed run, any number of tasks can start from the files of any other; the name is the base one. */
    @Test
    void startFromSnapshotAtAnotherNp() throws Exception {
        for (String example : EXAMPLES) {
            run(0, NO_ENV, example(example, example, null, Map.of("NumFilesPerSnapshot", "2")), "--threads", "2");
            Path from = dir.resolve(example).resolve("snapshot_001");
            assertTrue(Files.exists(dir.resolve(example).resolve("snapshot_001.1")));
            assertFalse(Files.exists(from));
            double start = header(dir.resolve(example).resolve("snapshot_001.0")).time;

            List<Particles> last = new ArrayList<>();
            for (String np : new String[] {"1", "3"}) {
                String name = example + "-np" + np;
                // two files for three tasks: one of them reads a file alone, half of the particles (read_ic.c)
                Path param = example(example, name, from, Map.of("PartAllocFactor", "3"));
                Printed p = run(0, NO_ENV, param, "2", "--threads", np);
                assertTrue(p.out().contains(startLine(from, start, 2)), p.out());
                Path out = dir.resolve(name);
                assertSnapshotsAfterTheStart(example, out, start);
                Path end = out.resolve(example.equals("galaxy") ? "snapshot_003" : "snapshot_004");
                last.add(IcLoader.load(ParameterFile.parse(param).withOverride(Param.InitCondFile, end.toString()))
                        .particles());
            }
            assertSamePositions(last.get(0), last.get(1), example);
        }
    }

    /** The same IDs at the same places, up to the rounding of another summation order. */
    private static void assertSamePositions(Particles a, Particles b, String what) {
        assertEquals(a.count(), b.count(), what);
        Map<Integer, Integer> at = new HashMap<>();
        for (int i = 0; i < b.count(); i++) {
            at.put(b.id()[i], i);
        }
        assertEquals(b.count(), at.size(), what);
        double max = 0;
        for (int i = 0; i < a.count(); i++) {
            int j = at.get(a.id()[i]);
            for (int k = 0; k < 3; k++) {
                double x = a.pos()[3 * i + k];
                max = Math.max(max, Math.abs(x - b.pos()[3 * j + k]) / Math.max(1, Math.abs(x)));
            }
        }
        assertTrue(max < 1e-6, what + ": " + max);
    }

    /** As C: the logs go on, but the forces are counted from 0, since nothing has been saved. */
    @Test
    void startFromSnapshotAppendsToTheLogs() throws Exception {
        for (String example : EXAMPLES) {
            Path out = dir.resolve(example);
            run(0, NO_ENV, example(example, example, null, Map.of()), "--threads", "2");
            Map<String, String> before = new HashMap<>();
            for (String f : new String[] {"info.txt", "energy.txt", "cpu.txt", "timings.txt"}) {
                before.put(f, Files.readString(out.resolve(f)));
            }
            int passes = totalForces(out).size();

            run(0, NO_ENV, example(example, example, out.resolve("snapshot_001"), Map.of()), "2", "--threads", "2");
            for (Map.Entry<String, String> e : before.entrySet()) {
                String now = Files.readString(out.resolve(e.getKey()));
                assertTrue(now.startsWith(e.getValue()), example + ": " + e.getKey() + " keeps what it had");
                assertTrue(now.length() > e.getValue().length(), example + ": " + e.getKey() + " has grown");
            }
            assertEquals(totalForces(out).get(0), totalForces(out).get(passes), example);

            // a start from the initial conditions still begins the logs again
            run(0, Map.of(Main.STOP_AFTER_STEP_VARIABLE, "0"), example(example, example, null, Map.of()), "--threads",
                    "2");
            assertEquals(1, lines(out.resolve("info.txt"), "Begin Step").size(), example);
        }
    }

    /** The restart files of such a run hold the time of the snapshot as TimeBegin, not that of the parameter file. */
    @Test
    void stoppedAfterASnapshotStartResumesFromTheHeaderTime() throws Exception {
        for (String example : EXAMPLES) {
            run(0, NO_ENV, example(example, example, null, Map.of()), "--threads", "2");
            Path from = dir.resolve(example).resolve("snapshot_001");
            double start = header(from).time;
            Path a = dir.resolve(example + "-whole");
            Path b = dir.resolve(example + "-parts");
            run(0, NO_ENV, example(example, example + "-whole", from, Map.of()), "2", "--threads", "2");

            Path parts = example(example, example + "-parts", from, Map.of());
            run(0, STOP_AT_3, parts, "2", "--threads", "2");
            assertEquals(4, lines(b.resolve("info.txt"), "Begin Step").size());
            assertTrue(names(b, "snapshot_").size() < names(a, "snapshot_").size(), "stopped before the end");
            Printed p = run(0, NO_ENV, parts, "1", "--threads", "2");
            // the parameter file still has the TimeBegin that the start from the snapshot replaced
            List<String> ignored = p.out().lines().filter(l -> l.contains("is ignored")).toList();
            assertEquals(1, ignored.size(), p.out());
            assertTrue(ignored.get(0).startsWith("TimeBegin = 0")
                    && ignored.get(0).endsWith("the restart file has " + start), ignored.get(0));

            assertSnapshotsAfterTheStart(example, a, start);
            assertEquals(names(a, "snapshot_"), names(b, "snapshot_"));
            for (String f : names(a, "snapshot_")) {
                assertArrayEquals(Files.readAllBytes(a.resolve(f)), Files.readAllBytes(b.resolve(f)), example + f);
            }
            for (String f : new String[] {"info.txt", "energy.txt"}) {
                assertEquals(Files.readString(a.resolve(f)), Files.readString(b.resolve(f)), example + f);
            }
            assertEquals(totalForces(a), totalForces(b), example);
        }
    }

    /** Its time is TimeMax, so there is nothing to run: said once, by rank 0, before the logs are touched. */
    @Test
    void startFromTheFinalSnapshotIsRejected() throws Exception {
        for (String example : EXAMPLES) {
            Path out = dir.resolve(example);
            run(0, NO_ENV, example(example, example, null, Map.of()), "--threads", "2");
            Path last = out.resolve("snapshot_003");
            assertEquals(List.of("snapshot_000", "snapshot_001", "snapshot_002", "snapshot_003"),
                    names(out, "snapshot_"));
            String info = Files.readString(out.resolve("info.txt"));
            Path param = example(example, example, last, Map.of());
            for (int np : new int[] {1, 2}) {
                List<Printed> ranks = assertTimeoutPreemptively(Duration.ofSeconds(60),
                        () -> ThreadCommunicator.map(np, c -> {
                            ByteArrayOutputStream o = new ByteArrayOutputStream();
                            ByteArrayOutputStream e = new ByteArrayOutputStream();
                            assertEquals(1, Main.run(new String[] {param.toString(), "2"}, new PrintStream(o),
                                    new PrintStream(e), NO_ENV, c));
                            return new Printed(o.toString(), e.toString());
                        }));
                List<String> err = ranks.get(0).err().lines().toList();
                assertEquals(1, err.size(), err.toString());
                assertTrue(err.get(0).startsWith("can't start from a snapshot at time "), err.get(0));
                assertFalse(ranks.get(0).out().contains("Starting from snapshot"), ranks.get(0).out());
                for (int r = 1; r < np; r++) {
                    assertEquals(new Printed("", ""), ranks.get(r), "rank " + r);
                }
                assertEquals(info, Files.readString(out.resolve("info.txt")));
            }
        }
    }

    /** {@code --dump-step0} is allowed: it is how the state after the start-up is compared with C's. */
    @Test
    void startFromSnapshotDumpsStep0() throws Exception {
        run(0, NO_ENV, example("gassphere", "gas", null, Map.of()), "--threads", "2");
        Path from = dir.resolve("gas/snapshot_001");
        run(0, NO_ENV, example("gassphere", "gas2", from, Map.of()), "2", "--dump-step0",
                dir.resolve("gas2/gdump_0").toString(), "--threads", "2");
        Path out = dir.resolve("gas2");
        assertEquals(List.of("gdump2_0.0", "gdump2_0.1", "gdump2_init.0", "gdump2_init.1", "gdump_0.0", "gdump_0.1"),
                names(out, "gdump"));
        byte[] init = Files.readAllBytes(out.resolve("gdump2_init.0"));
        String[] head = new String(init, 0, 100, StandardCharsets.US_ASCII).split(" ");
        assertEquals("-1", head[1]);
        assertEquals(header(from).time, Double.parseDouble(head[2]));
        assertFalse(Files.exists(out.resolve("info.txt")));
    }
}
