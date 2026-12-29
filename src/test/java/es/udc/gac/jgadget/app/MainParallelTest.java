// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.app;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.CommException;
import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.ReduceOp;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.io.Block;
import es.udc.gac.jgadget.io.GadgetHeader;
import es.udc.gac.jgadget.io.SnapshotFile;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.IntFunction;
import java.util.function.UnaryOperator;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** {@link Main#run(String[], PrintStream, PrintStream, Map, Communicator)} on thread ranks. */
class MainParallelTest {

    /** Deadlock timeout of the thread worlds: a hang fails fast instead of after the 60 s default. */
    private static final Duration TIMEOUT = Duration.ofSeconds(5);

    /** What every rank printed and returned, and how the thread world ended ({@code null}: normally). */
    private record Result(int[] codes, String[] out, String[] err, CommException world) {
        String othersOut() {
            StringBuilder sb = new StringBuilder();
            for (int r = 1; r < out.length; r++) {
                sb.append(out[r]);
            }
            return sb.toString();
        }

        String othersErr() {
            StringBuilder sb = new StringBuilder();
            for (int r = 1; r < err.length; r++) {
                sb.append(err[r]);
            }
            return sb.toString();
        }
    }

    /** galaxy.param in {@code dir} with absolute InitCondFile and OutputDir {@code dir/out/}, plus overrides. */
    private static Path galaxyParam(Path dir, Map<String, String> overrides) throws IOException {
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

    /** Runs Main on {@code np} thread ranks; rank r gets {@code args.apply(r)} and {@code wrap(c)}. */
    private static Result run(int np, IntFunction<String[]> args, UnaryOperator<Communicator> wrap) {
        Result res = runWorld(np, args, wrap);
        if (res.world() != null) {
            throw res.world();
        }
        return res;
    }

    /** As {@link #run(int, IntFunction, UnaryOperator)}, but an aborted world is returned, not thrown. */
    private static Result runWorld(int np, IntFunction<String[]> args, UnaryOperator<Communicator> wrap) {
        return runWorld(np, args, wrap, Map.of(), TIMEOUT);
    }

    /** As {@link #runWorld(int, IntFunction, UnaryOperator)} with an environment and a deadlock timeout. */
    private static Result runWorld(int np, IntFunction<String[]> args, UnaryOperator<Communicator> wrap,
            Map<String, String> env, Duration timeout) {
        int[] codes = new int[np];
        ByteArrayOutputStream[] out = new ByteArrayOutputStream[np];
        ByteArrayOutputStream[] err = new ByteArrayOutputStream[np];
        for (int r = 0; r < np; r++) {
            out[r] = new ByteArrayOutputStream();
            err[r] = new ByteArrayOutputStream();
        }
        CommException world = null;
        try {
            ThreadCommunicator.run(np, timeout, c -> {
                int r = c.rank();
                try (PrintStream o = new PrintStream(out[r], true, StandardCharsets.UTF_8);
                        PrintStream e = new PrintStream(err[r], true, StandardCharsets.UTF_8)) {
                    codes[r] = Main.run(args.apply(r), o, e, env, wrap.apply(c));
                }
            });
        } catch (CommException e) {
            world = e;
        }
        String[] o = new String[np];
        String[] e = new String[np];
        for (int r = 0; r < np; r++) {
            o[r] = out[r].toString(StandardCharsets.UTF_8);
            e[r] = err[r].toString(StandardCharsets.UTF_8);
        }
        return new Result(codes, o, e, world);
    }

    private static Result run(int np, String... args) {
        return run(np, r -> args, c -> c);
    }

    private static int count(String text, String needle) {
        int n = 0;
        for (int i = text.indexOf(needle); i >= 0; i = text.indexOf(needle, i + needle.length())) {
            n++;
        }
        return n;
    }

    @Test
    void writeInitialSnapshotSameBytesForEveryNp(@TempDir Path dir) throws Exception {
        byte[] reference = null;
        for (int np : new int[] {1, 2, 3, 4, 8}) {
            Path d = Files.createDirectories(dir.resolve("np" + np));
            Path param = galaxyParam(d, Map.of());
            Result res = run(np, param.toString(), "--write-initial-snapshot");
            for (int r = 0; r < np; r++) {
                assertEquals(0, res.codes()[r], "np=" + np + " rank " + r + ": " + res.err()[0]);
            }
            String out = res.out()[0];
            assertEquals(1, count(out, "Particles: 60000 total (0 gas)"), out);
            assertEquals(1, count(out, "domain decomposition done."), out);
            assertEquals(1, count(out, "Wrote snapshot 000 to "), out);
            assertEquals("", res.othersOut(), "np=" + np);
            assertEquals("", res.err()[0] + res.othersErr(), "np=" + np);
            assertTrue(Files.exists(d.resolve("out/parameters-usedvalues")));
            byte[] snap = Files.readAllBytes(d.resolve("out/snapshot_000"));
            if (reference == null) {
                reference = snap;
            } else {
                assertArrayEquals(reference, snap, "snapshot_000 of np=" + np + " differs from np=1");
            }
        }
    }

    /** A parameter file in {@code dir} for the synthetic gas IC of {@link GasTestIcs}, output in {@code dir/out/}. */
    private static Path gasParam(Path dir) throws Exception {
        Path ic = GasTestIcs.write(Files.createDirectories(dir.resolve("ic")));
        String text = Files.readString(TestResources.path("params/galaxy.param"));
        text = replace(text, "InitCondFile", ic.toString());
        text = replace(text, "OutputDir", dir.resolve("out") + "/");
        for (String tag : new String[] {"SofteningGas", "SofteningGasMaxPhys", "SofteningHalo",
            "SofteningHaloMaxPhys"}) {
            text = replace(text, tag, GasTestIcs.SOFTENING);
        }
        text = replace(text, "PartAllocFactor", "3");
        text = replace(text, "BufferSize", "4");
        Path f = dir.resolve("gas.param");
        Files.writeString(f, text);
        return f;
    }

    /**
     * Initial conditions with gas take the decomposed path of the start-up (no raw copy of the file): the same
     * bytes for every np, gas first, every particle once and in Peano-Hilbert order, not in file order.
     */
    @Test
    void gasInitialSnapshotEqualsAcrossNp(@TempDir Path dir) throws Exception {
        SnapshotFile reference = null;
        byte[] referenceHeader = null;
        for (int np : new int[] {1, 2, 3}) {
            Path d = Files.createDirectories(dir.resolve("np" + np));
            Path param = gasParam(d);
            Result res = run(np, param.toString(), "--write-initial-snapshot");
            for (int r = 0; r < np; r++) {
                assertEquals(0, res.codes()[r], "np=" + np + " rank " + r + ": " + res.err()[0] + res.othersErr());
            }
            String out = res.out()[0];
            assertEquals(1, count(out, "Particles: " + GasTestIcs.N_TOTAL + " total (" + GasTestIcs.N_GAS + " gas)"),
                    out);
            assertEquals(1, count(out, "domain decomposition done."), out);
            assertEquals("", res.err()[0] + res.othersErr(), "np=" + np);
            Path snap = d.resolve("out/snapshot_000");
            SnapshotFile f = SnapshotFile.open(snap, 1);
            assertEquals(GasTestIcs.N_GAS, f.header().npart[0]);
            assertEquals(GasTestIcs.N_HALO, f.header().npart[1]);
            int[] ids = f.readIds();
            assertEquals(GasTestIcs.N_TOTAL, java.util.Arrays.stream(ids).distinct().count());
            for (int i = 0; i < GasTestIcs.N_GAS; i++) {
                assertTrue(ids[i] <= GasTestIcs.N_GAS, "gas first: index " + i + " has ID " + ids[i]);
            }
            assertFalse(java.util.Arrays.equals(SnapshotFile.open(d.resolve("ic/gasic_000"), 1).readIds(), ids),
                    "np=" + np + ": the snapshot is in file order, not Peano-Hilbert order");
            // header record: 4 + 256 + 4 bytes
            byte[] header = java.util.Arrays.copyOf(Files.readAllBytes(snap), 264);
            if (reference == null) {
                reference = f;
                referenceHeader = header;
            } else {
                String at = "snapshot_000 of np=" + np + " differs from np=1: ";
                assertArrayEquals(referenceHeader, header, at + "header");
                assertArrayEquals(reference.readIds(), ids, at + "ID");
                for (Block b : new Block[] {Block.POS, Block.VEL, Block.MASS}) {
                    if (reference.has(b)) {
                        assertArrayEquals(reference.readFloats(b), f.readFloats(b), at + b);
                    }
                }
                // density-dependent blocks: round-off in the neighbour sums, at most 1 ulp, mostly identical
                for (Block b : new Block[] {Block.RHO, Block.HSML, Block.U}) {
                    assertWithinOneUlp(reference.readFloats(b), f.readFloats(b), at + b);
                }
            }
        }
    }

    /** Equal as float32 up to 1 ulp, and at least 99 % exactly equal. */
    private static void assertWithinOneUlp(float[] expected, float[] actual, String what) {
        assertEquals(expected.length, actual.length, what);
        int exact = 0;
        for (int i = 0; i < expected.length; i++) {
            long ulps = Math.abs((long) Float.floatToIntBits(expected[i]) - Float.floatToIntBits(actual[i]));
            assertTrue(ulps <= 1, what + "[" + i + "]: " + expected[i] + " vs " + actual[i] + " (" + ulps + " ulp)");
            if (ulps == 0) {
                exact++;
            }
        }
        assertTrue(exact >= 0.99 * expected.length, what + ": only " + exact + " of " + expected.length + " exact");
    }

    /**
     * A gas run at np=2 with {@code JGADGET_DUMP_STEPS=0,1,2} writes, next to every rank's {@code gdump_<step>}, its
     * {@code gdump2_<step>} (header step and time of that step, every gas particle once over the ranks) for those
     * steps alone; the galaxy run (no gas) writes no GDUMP2 file. TimeMax and MaxSizeTimestep are shortened so the
     * run takes a few steps (MaxSizeTimestep below TimeMax - TimeBegin, as C requires).
     */
    @Test
    void runWritesGdump2AtTheDumpSteps(@TempDir Path dir) throws Exception {
        Path param = gasParam(dir);
        String text = replace(Files.readString(param), "TimeMax", RUN_TIME_MAX);
        Files.writeString(param, replace(text, "MaxSizeTimestep", "0.001"));
        Result res = runWorld(2, r -> new String[] {param.toString()}, c -> c,
                Map.of(Main.DUMP_STEPS_VARIABLE, "0,1,2"), RUN_TIMEOUT);
        if (res.world() != null) {
            throw res.world();
        }
        assertArrayEquals(new int[] {0, 0}, res.codes(), res.err()[0] + res.othersErr());
        Path out = dir.resolve("out");
        for (int step = 0; step <= 2; step++) {
            java.util.Set<Long> ids = new java.util.HashSet<>();
            String gdump1Time = null;
            for (int r = 0; r < 2; r++) {
                assertTrue(Files.exists(out.resolve("gdump_" + step + "." + r)), "gdump_" + step + "." + r);
                byte[] g1 = Files.readAllBytes(out.resolve("gdump_" + step + "." + r));
                int nl1 = 0;
                while (g1[nl1] != '\n') {
                    nl1++;
                }
                // GDUMP1 <step> <time> 13 ...
                gdump1Time = new String(g1, 0, nl1, StandardCharsets.US_ASCII).split(" ")[2];
                Path f = out.resolve("gdump2_" + step + "." + r);
                byte[] data = Files.readAllBytes(f);
                int nl = 0;
                while (data[nl] != '\n') {
                    nl++;
                }
                String header = new String(data, 0, nl, StandardCharsets.US_ASCII);
                assertTrue(header.startsWith("GDUMP2 " + step + " " + gdump1Time + " 19 id density "), header);
                java.nio.ByteBuffer b = java.nio.ByteBuffer.wrap(data, nl + 1, data.length - nl - 1)
                        .order(java.nio.ByteOrder.LITTLE_ENDIAN);
                long n = b.getLong();
                assertEquals(n * (8 + 18 * 8), b.remaining(), f.toString());
                for (long i = 0; i < n; i++) {
                    long id = b.getLong();
                    assertTrue(id >= 1 && id <= GasTestIcs.N_GAS, "gas ID " + id);
                    assertTrue(ids.add(id), f + ": duplicate ID " + id);
                    b.position(b.position() + 18 * 8);
                }
            }
            assertEquals(GasTestIcs.N_GAS, ids.size(), "gdump2_" + step);
        }
        assertTrue(Files.exists(out.resolve("snapshot_000")));
        try (java.util.stream.Stream<Path> files = Files.list(out)) {
            List<String> gdump2 = files.map(f -> f.getFileName().toString()).filter(f -> f.startsWith("gdump2_"))
                    .sorted().toList();
            assertEquals(List.of("gdump2_0.0", "gdump2_0.1", "gdump2_1.0", "gdump2_1.1", "gdump2_2.0", "gdump2_2.1"),
                    gdump2);
        }
        assertTrue(count(res.out()[0], "Begin Step 3,") == 1, "the run must go past the last dump step");

        // the galaxy run (no gas, dump steps 0 and 2) writes no GDUMP2 file
        fullRun(1);
        try (java.util.stream.Stream<Path> files = Files.list(runDir(1))) {
            assertFalse(files.anyMatch(f -> f.getFileName().toString().startsWith("gdump2_")));
        }
        assertTrue(Files.exists(runDir(1).resolve("gdump_2.0")));
    }

    /**
     * {@code --dump-step0 <prefix>}: every rank writes its own particles after the first force computation of
     * step 0 to {@code <prefix>.<rank>} and the run stops; the dumps of np=2 hold every particle once.
     */
    @Test
    void dumpStep0WritesOneFilePerRank(@TempDir Path dir) throws Exception {
        Path param = gasParam(dir);
        Path prefix = dir.resolve("out/gdump_0");
        Result res = run(2, param.toString(), "--dump-step0", prefix.toString());
        assertArrayEquals(new int[] {0, 0}, res.codes(), res.err()[0] + res.othersErr());
        assertEquals("", res.err()[0] + res.othersErr());
        assertEquals(GasTestIcs.N_TOTAL,
                dumpCount(dir.resolve("out/gdump_0.0")) + dumpCount(dir.resolve("out/gdump_0.1")));
        assertTrue(Files.readString(dir.resolve("out/gdump_0.0"), StandardCharsets.ISO_8859_1)
                .startsWith("GDUMP1 0 0 13 "));
        assertFalse(Files.exists(dir.resolve("out/snapshot_000")));
        assertFalse(Files.exists(dir.resolve("out/info.txt")));
    }

    /**
     * With gas, {@code --dump-step0} also writes the GDUMP2 dumps next to the GDUMP1 file:
     * {@code gdump2_init.<rank>} (step -1, after the gas start-up) and {@code gdump2_0.<rank>} (step 0, after the
     * step-0 density). Each holds every gas particle once over the ranks. Rank 0 prints in C's order: the statistics
     * of the start-up decomposition before the start-up {@code ngb iteration} lines.
     */
    @Test
    void dumpStep0WritesGdump2Files(@TempDir Path dir) throws Exception {
        Path param = gasParam(dir);
        Path prefix = dir.resolve("out/gdump_0");
        Result res = run(2, param.toString(), "--dump-step0", prefix.toString());
        assertArrayEquals(new int[] {0, 0}, res.codes(), res.err()[0] + res.othersErr());
        assertEquals("", res.err()[0] + res.othersErr());
        for (String name : new String[] {"gdump2_init", "gdump2_0"}) {
            java.util.Set<Long> ids = new java.util.HashSet<>();
            for (int r = 0; r < 2; r++) {
                Path f = dir.resolve("out/" + name + "." + r);
                byte[] data = Files.readAllBytes(f);
                int nl = 0;
                while (data[nl] != '\n') {
                    nl++;
                }
                String header = new String(data, 0, nl, StandardCharsets.US_ASCII);
                assertTrue(header.startsWith("GDUMP2 " + (name.endsWith("init") ? "-1" : "0") + " 0 19 id density "),
                        header);
                java.nio.ByteBuffer b = java.nio.ByteBuffer.wrap(data, nl + 1, data.length - nl - 1)
                        .order(java.nio.ByteOrder.LITTLE_ENDIAN);
                long n = b.getLong();
                assertEquals(n * (8 + 18 * 8), b.remaining(), f.toString());
                for (long i = 0; i < n; i++) {
                    long id = b.getLong();
                    assertTrue(id >= 1 && id <= GasTestIcs.N_GAS, "gas ID " + id);
                    assertTrue(ids.add(id), name + ": duplicate ID " + id);
                    double density = b.getDouble();
                    double hsml = b.getDouble();
                    assertTrue(density > 0 && hsml > 0, name + " ID " + id);
                    b.position(b.position() + 16 * 8);
                }
            }
            assertEquals(GasTestIcs.N_GAS, ids.size(), name);
        }
        assertFalse(Files.exists(dir.resolve("out/gdump2_init.2")));
        String o = res.out()[0];
        assertEquals(2, count(o, "domain decomposition done."), o);
        assertTrue(o.contains("ngb iteration"), o);
        assertTrue(o.indexOf("domain decomposition done.") < o.indexOf("ngb iteration"), o);
    }

    /**
     * The hydro force is in the step-0 dump: in {@code gdump2_0.*} (np=2) every gas particle has a positive
     * {@code maxsigvel} and at least one has a non-zero {@code hax}, while {@code gdump2_init.*} (before any hydro
     * force) still has them all zero.
     */
    @Test
    void dumpStep0HydroFieldsAreNonZero(@TempDir Path dir) throws Exception {
        Path param = gasParam(dir);
        Path prefix = dir.resolve("out/gdump_0");
        Result res = run(2, param.toString(), "--dump-step0", prefix.toString());
        assertArrayEquals(new int[] {0, 0}, res.codes(), res.err()[0] + res.othersErr());
        for (String name : new String[] {"gdump2_init", "gdump2_0"}) {
            boolean init = name.endsWith("init");
            boolean anyHax = false;
            long total = 0;
            for (int r = 0; r < 2; r++) {
                byte[] data = Files.readAllBytes(dir.resolve("out/" + name + "." + r));
                int nl = 0;
                while (data[nl] != '\n') {
                    nl++;
                }
                java.nio.ByteBuffer b = java.nio.ByteBuffer.wrap(data, nl + 1, data.length - nl - 1)
                        .order(java.nio.ByteOrder.LITTLE_ENDIAN);
                long n = b.getLong();
                total += n;
                for (long i = 0; i < n; i++) {
                    long id = b.getLong();
                    double[] f = new double[18];
                    for (int k = 0; k < 18; k++) {
                        f[k] = b.getDouble();
                    }
                    // fields after the ID: density hsml entropy dtentropy pressure hax hay haz divvel curlvel dhsml
                    // numngb maxsigvel ...
                    if (init) {
                        assertEquals(0.0, f[12], name + " ID " + id + ": maxsigvel");
                    } else {
                        assertTrue(f[12] > 0, name + " ID " + id + ": maxsigvel " + f[12]);
                    }
                    anyHax |= f[5] != 0 || f[6] != 0 || f[7] != 0;
                }
            }
            assertEquals(GasTestIcs.N_GAS, total, name);
            assertEquals(!init, anyHax, name + ": any non-zero hax");
        }
    }

    /** ID -> {pos, vel, mass} at float32, as stored in a snapshot file. */
    private static Map<Integer, float[]> byId(Path file) throws IOException {
        SnapshotFile f = SnapshotFile.open(file, 1);
        int[] ids = f.readIds();
        float[] pos = f.readFloats(Block.POS);
        float[] vel = f.readFloats(Block.VEL);
        float[] massBlock = f.has(Block.MASS) ? f.readFloats(Block.MASS) : new float[0];
        // per particle (file order: types ascending): the header mass, or the next MASS entry if it is 0
        GadgetHeader h = f.header();
        float[] mass = new float[ids.length];
        int i0 = 0;
        int k = 0;
        for (int t = 0; t < 6; t++) {
            for (int j = 0; j < h.npart[t]; j++) {
                mass[i0++] = h.mass[t] != 0 ? (float) h.mass[t] : massBlock[k++];
            }
        }
        assertEquals(ids.length, i0);
        assertEquals(massBlock.length, k);
        Map<Integer, float[]> m = new HashMap<>();
        for (int i = 0; i < ids.length; i++) {
            float[] v = {pos[3 * i], pos[3 * i + 1], pos[3 * i + 2], vel[3 * i], vel[3 * i + 1], vel[3 * i + 2],
                mass[i]};
            assertTrue(m.put(ids[i], v) == null, "duplicate ID " + ids[i]);
        }
        return m;
    }

    @Test
    void initialSnapshotHasSameParticlesAsIcs(@TempDir Path dir) throws Exception {
        Path param = galaxyParam(dir, Map.of());
        Result res = run(4, param.toString(), "--write-initial-snapshot");
        assertEquals(0, res.codes()[0], res.err()[0]);
        Map<Integer, float[]> ics = byId(TestResources.path("ics/galaxy_littleendian.dat"));
        Map<Integer, float[]> snap = byId(dir.resolve("out/snapshot_000"));
        assertEquals(60000, ics.size());
        assertEquals(ics.keySet(), snap.keySet());
        // same set, but in Peano-Hilbert order as C's, not in the order of the file
        assertFalse(java.util.Arrays.equals(SnapshotFile.open(TestResources.path("ics/galaxy_littleendian.dat"), 1)
                .readIds(), SnapshotFile.open(dir.resolve("out/snapshot_000"), 1).readIds()));
        for (Map.Entry<Integer, float[]> e : ics.entrySet()) {
            assertArrayEquals(e.getValue(), snap.get(e.getKey()), "ID " + e.getKey());
        }
    }

    /** Rank 0's communicator, deleting the given files right before its first broadcast. */
    private static Communicator deletingBeforeFirstBcast(Communicator c, Path... files) {
        boolean[] done = {false};
        return new ForwardingCommunicator(c) {
            private void deleteOnce() {
                if (!done[0]) {
                    done[0] = true;
                    for (Path f : files) {
                        try {
                            Files.delete(f);
                        } catch (IOException e) {
                            throw new UncheckedIOException(e);
                        }
                    }
                }
            }

            @Override
            public void bcast(byte[] b, int off, int n, int root) {
                deleteOnce();
                super.bcast(b, off, n, root);
            }

            @Override
            public void bcast(int[] b, int off, int n, int root) {
                deleteOnce();
                super.bcast(b, off, n, root);
            }

            @Override
            public void bcast(double[] b, int off, int n, int root) {
                deleteOnce();
                super.bcast(b, off, n, root);
            }
        };
    }

    @Test
    void parametersAreBroadcast(@TempDir Path dir) throws Exception {
        Path param = galaxyParam(dir, Map.of());
        Path config = dir.resolve("Config.sh");
        Files.writeString(config, "PEANOHILBERT\nWALLCLOCK\n");
        String[] rank0 = {param.toString(), "--config", config.toString(), "--write-initial-snapshot"};
        // ranks > 0 are given paths that do not exist: they must never open them
        String[] others = {dir.resolve("absent.param").toString(), "--config", dir.resolve("absent.sh").toString(),
            "--write-initial-snapshot"};
        Result res = run(4, r -> r == 0 ? rank0 : others,
                c -> c.rank() == 0 ? deletingBeforeFirstBcast(c, param, config) : c);
        assertArrayEquals(new int[] {0, 0, 0, 0}, res.codes(), res.err()[0]);
        assertFalse(Files.exists(param));
        assertTrue(Files.exists(dir.resolve("out/snapshot_000")));
    }

    @Test
    void missingParameterFileFailsEveryRankWithOneMessage(@TempDir Path dir) {
        Path absent = dir.resolve("absent.param");
        Result res = run(3, absent.toString(), "--write-initial-snapshot");
        assertArrayEquals(new int[] {1, 1, 1}, res.codes());
        assertEquals("Parameter file " + absent + " not found." + System.lineSeparator(), res.err()[0]);
        assertEquals("", res.othersErr());
    }

    @Test
    void errorInOneRankFailsAll(@TempDir Path dir) throws Exception {
        Path param = galaxyParam(dir, Map.of("PartAllocFactor", "0.5"));
        long t0 = System.nanoTime();
        Result res = run(4, param.toString(), "--write-initial-snapshot");
        assertTrue(System.nanoTime() - t0 < 10_000_000_000L, "took more than 10 s");
        assertArrayEquals(new int[] {1, 1, 1, 1}, res.codes());
        String err = res.err()[0];
        assertEquals(1, err.lines().count(), err);
        assertTrue(err.contains("too many particles"), err);
        assertEquals("", res.othersErr());
        assertFalse(Files.exists(dir.resolve("out/snapshot_000")));
    }

    /**
     * read_ic.c's capacity check fails on rank 0 alone (galaxy at np=7: rank 0 gets 8573 particles, rank 1 8572,
     * MaxPart = (int) (1.0002 * 8571) = 8572). Every rank must fail with exit code 1 and rank 0 alone prints one
     * message, instead of the others waiting forever for rank 0 (the deadlock detector would end this world).
     */
    @Test
    void capacityOverflowOnRankZeroAloneFailsEveryRank(@TempDir Path dir) throws Exception {
        Path param = galaxyParam(dir, Map.of("PartAllocFactor", "1.0002"));
        long t0 = System.nanoTime();
        Result res = runWorld(7, r -> new String[] {param.toString(), "--write-initial-snapshot"}, c -> c);
        assertTrue(System.nanoTime() - t0 < 4_000_000_000L, "took more than 4 s");
        assertEquals(null, res.world(), () -> "world aborted: " + res.world().getMessage());
        assertArrayEquals(new int[] {1, 1, 1, 1, 1, 1, 1}, res.codes());
        String err = res.err()[0];
        assertEquals(1, err.lines().count(), err);
        assertTrue(err.contains("too many particles: 8573 exceed MaxPart 8572 on task 0"), err);
        assertEquals("", res.othersErr());
        assertFalse(Files.exists(dir.resolve("out/snapshot_000")));
    }

    /** Rank 1's communicator, throwing {@code failure} from its first barrier (a failure it alone sees). */
    private static Communicator failingAtFirstBarrier(Communicator c, RuntimeException failure) {
        return new ForwardingCommunicator(c) {
            private boolean done;

            @Override
            public void barrier() {
                if (!done) {
                    done = true;
                    throw failure;
                }
                super.barrier();
            }
        };
    }

    /**
     * A failure that one rank alone sees inside the collective section (a broken communicator, a bug) cannot be
     * reported collectively: the failing rank prints it, prefixed with its rank, to its own stderr and aborts the
     * world, which ends quickly instead of leaving the others waiting.
     */
    @Test
    void rankLocalFailureAbortsTheWorld(@TempDir Path dir) throws Exception {
        Path param = galaxyParam(dir, Map.of());
        RuntimeException[] failures = {new CommException("injected transport failure"),
            new NullPointerException("injected bug")};
        for (RuntimeException failure : failures) {
            long t0 = System.nanoTime();
            Result res = runWorld(3, r -> new String[] {param.toString(), "--write-initial-snapshot"},
                    c -> c.rank() == 1 ? failingAtFirstBarrier(c, failure) : c);
            assertTrue(System.nanoTime() - t0 < 4_000_000_000L, "took more than 4 s");
            assertTrue(res.world() != null, "the world must be aborted");
            assertTrue(res.world().getMessage().contains("rank 1 called abort(1)"), res.world().getMessage());
            assertTrue(res.err()[1].startsWith("rank 1: "), res.err()[1]);
            assertTrue(res.err()[1].contains(failure.getMessage()), res.err()[1]);
        }
    }

    @Test
    void threadsFlagWarns(@TempDir Path dir) throws Exception {
        Path param = galaxyParam(dir, Map.of());
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        int rc = Main.run(new String[] {param.toString(), "--threads", "2", "--write-initial-snapshot"},
                new PrintStream(out, true, StandardCharsets.UTF_8), new PrintStream(err, true, StandardCharsets.UTF_8));
        String e = err.toString(StandardCharsets.UTF_8);
        String o = out.toString(StandardCharsets.UTF_8);
        assertEquals(0, rc, e);
        assertEquals("thread backend: not for benchmarks" + System.lineSeparator(), e);
        assertEquals(1, count(o, "Wrote snapshot 000 to "), o);
        assertEquals(1, count(o, "domain decomposition done."), o);
        assertTrue(Files.exists(dir.resolve("out/snapshot_000")));
    }

    @Test
    void threadsFlagReturnsOneWhenTheRanksFail(@TempDir Path dir) throws Exception {
        Path param = galaxyParam(dir, Map.of("PartAllocFactor", "0.5"));
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        int rc = Main.run(new String[] {param.toString(), "--threads", "3", "--write-initial-snapshot"},
                new PrintStream(new ByteArrayOutputStream()), new PrintStream(err, true, StandardCharsets.UTF_8));
        String e = err.toString(StandardCharsets.UTF_8);
        assertEquals(1, rc);
        assertEquals(2, e.lines().count(), e);
        assertEquals(1, count(e, "too many particles"), e);
    }

    /** 4 steps of 3/2048 after step 0 (the C reference step grid of galaxy). */
    private static final String RUN_TIME_MAX = "0.005859375";
    /** Deadlock timeout of the full runs. */
    private static final Duration RUN_TIMEOUT = Duration.ofSeconds(120);

    @TempDir
    static Path runsDir;
    private static final Map<Integer, Result> RUNS = new HashMap<>();

    /**
     * A short galaxy run on {@code np} thread ranks (cached): 5 steps, energy statistics every 0.002, snapshots at
     * 0 and at the end, GDUMP1 dumps of steps 0 and 2. Its files are in {@code runDir(np)}.
     */
    private static synchronized Result fullRun(int np) throws IOException {
        Result res = RUNS.get(np);
        if (res == null) {
            Path d = Files.createDirectories(runDir(np).getParent());
            Map<String, String> o = new LinkedHashMap<>();
            o.put("TimeMax", RUN_TIME_MAX);
            o.put("MaxSizeTimestep", "0.004");
            o.put("TimeBetSnapshot", "1");
            o.put("TimeBetStatistics", "0.002");
            o.put("BufferSize", "4");
            Path param = galaxyParam(d, o);
            res = runWorld(np, r -> new String[] {param.toString()}, c -> c,
                    Map.of(Main.DUMP_STEPS_VARIABLE, "0,2"), RUN_TIMEOUT);
            if (res.world() != null) {
                throw res.world();
            }
            for (int r = 0; r < np; r++) {
                assertEquals(0, res.codes()[r], "np=" + np + " rank " + r + ": " + res.err()[0] + res.othersErr());
            }
            RUNS.put(np, res);
        }
        return res;
    }

    private static Path runDir(int np) {
        return runsDir.resolve("np" + np).resolve("out");
    }

    @Test
    void fullRunWritesSameFilesAsSerial() throws Exception {
        fullRun(1);
        Result res = fullRun(3);
        Path out = runDir(3);
        for (String f : new String[] {"info.txt", "energy.txt", "cpu.txt", "timings.txt", "parameters-usedvalues",
            "snapshot_000", "snapshot_001", "gdump_0.0", "gdump_0.1", "gdump_0.2", "gdump_2.0", "gdump_2.1",
            "gdump_2.2"}) {
            assertTrue(Files.exists(out.resolve(f)), f);
        }
        assertFalse(Files.exists(out.resolve("gdump_0.3")));
        assertFalse(Files.exists(out.resolve("gdump_1.0")));
        // energy.txt: the same %g text as with one rank
        String energy = Files.readString(out.resolve("energy.txt"));
        assertEquals(Files.readString(runDir(1).resolve("energy.txt")), energy);
        assertTrue(energy.lines().count() >= 3, energy);
        // info.txt and the global force counts of timings.txt do not depend on np
        assertEquals(Files.readString(runDir(1).resolve("info.txt")), Files.readString(out.resolve("info.txt")));
        assertEquals(lines(runDir(1).resolve("timings.txt"), "Nf= ", "  ex-frac"),
                lines(out.resolve("timings.txt"), "Nf= ", "  ex-frac"));
        String cpu = Files.readString(out.resolve("cpu.txt"));
        assertTrue(cpu.startsWith("Step 0, Time: 0, CPUs: 3\n"), cpu);
        // the dumps of every rank together hold every particle once
        long total = 0;
        for (int r = 0; r < 3; r++) {
            total += dumpCount(out.resolve("gdump_0." + r));
        }
        assertEquals(60000, total);
        assertEquals(60000, dumpCount(runDir(1).resolve("gdump_0.0")));

        // stdout: rank 0 alone prints the steps and the statistics of every decomposition, the start-up ones
        // (init and step 0) included, and np does not change them
        String o = res.out()[0];
        assertEquals("", res.othersOut());
        assertEquals(5, count(o, "Begin Step "), o);
        int decompositions = count(o, "domain decomposition done.");
        assertEquals(count(fullRun(1).out()[0], "domain decomposition done."), decompositions);
        assertTrue(decompositions >= 2, o);
        int step0 = o.indexOf("\nBegin Step 0,");
        int step1 = o.indexOf("\nBegin Step 1,");
        assertTrue(o.indexOf("domain decomposition done.") < step0, o);
        int second = o.indexOf("domain decomposition done.", o.indexOf("domain decomposition done.") + 1);
        assertTrue(step0 < second && second < step1, o);
    }

    /** The lines of {@code file} starting with {@code prefix}, each cut before {@code end}. */
    private static java.util.List<String> lines(Path file, String prefix, String end) throws IOException {
        return Files.readAllLines(file).stream().filter(l -> l.startsWith(prefix))
                .map(l -> l.substring(0, l.indexOf(end))).toList();
    }

    /** The particle count of a GDUMP1 file (the 8 bytes after the header line). */
    private static long dumpCount(Path file) throws IOException {
        byte[] data = Files.readAllBytes(file);
        int nl = 0;
        while (data[nl] != '\n') {
            nl++;
        }
        return java.nio.ByteBuffer.wrap(data, nl + 1, 8).order(java.nio.ByteOrder.LITTLE_ENDIAN).getLong();
    }

    /** The records of timings.txt of a run, as the lines of each block. */
    private static java.util.List<String[]> timingBlocks(int np) throws IOException {
        java.util.List<String[]> blocks = new java.util.ArrayList<>();
        for (String b : Files.readString(runDir(np).resolve("timings.txt")).split("\n\n")) {
            blocks.add(b.split("\n"));
        }
        return blocks;
    }

    private static double field(String line, String name) {
        Matcher m = Pattern.compile(Pattern.quote(name) + "\\s*(\\S+)").matcher(line);
        assertTrue(m.find(), name + " in " + line);
        return Double.parseDouble(m.group(1));
    }

    @Test
    void timingsTxtHasMultiRankFields() throws Exception {
        fullRun(1);
        fullRun(3);
        java.util.List<String[]> one = timingBlocks(1);
        java.util.List<String[]> three = timingBlocks(3);
        assertEquals(6, three.size()); // two passes at step 0, then one per step
        assertEquals(one.size(), three.size());
        for (int k = 0; k < three.size(); k++) {
            String[] b = three.get(k);
            assertEquals(6, b.length, String.join("\n", b));
            assertTrue(field(b[1], "ex-frac=") > 0, b[1]);
            assertTrue(b[1].endsWith("  iter= 1"), b[1]);
            assertTrue(field(b[2], "work-load balance:") >= 1, b[2]);
            assertTrue(field(b[3], "particle-load balance:") >= 1, b[3]);
            assertTrue(field(b[4], "filled:") > 0, b[4]);
            // the interactions summed over the ranks are those of one rank (C np=1 and np=4: 1117.03 both)
            assertEquals(field(one.get(k)[5], "ia/part="), field(b[5], "ia/part="), 1e-5 * field(b[5], "ia/part="),
                    b[5]);
            String[] s = one.get(k);
            assertTrue(s[1].endsWith("ex-frac= 0  iter= 1"), s[1]);
            assertEquals("particle-load balance: 1", s[3]);
        }
    }

    @Test
    void onlyRank0WritesLogs() throws Exception {
        Result res = fullRun(3);
        assertEquals("", res.othersOut());
        assertEquals("", res.othersErr());
        java.util.Set<String> names;
        try (java.util.stream.Stream<Path> files = Files.list(runDir(3))) {
            names = files.map(f -> f.getFileName().toString()).collect(java.util.stream.Collectors.toSet());
        }
        java.util.Set<String> expected = new java.util.TreeSet<>(java.util.List.of("info.txt", "energy.txt",
                "cpu.txt", "timings.txt", "parameters-usedvalues", "restart.0", "restart.1", "restart.2",
                "snapshot_000", "snapshot_001"));
        for (int step : new int[] {0, 2}) {
            for (int r = 0; r < 3; r++) {
                expected.add("gdump_" + step + "." + r);
            }
        }
        assertEquals(expected, new java.util.TreeSet<>(names));
    }

    @Test
    void snapshotDueIsCollectiveAndPeanoOrdered() throws Exception {
        fullRun(1);
        fullRun(3);
        // snapshot 000 (time 0, after the start-up decomposition): the same bytes, in Peano-Hilbert order
        byte[] first = Files.readAllBytes(runDir(3).resolve("snapshot_000"));
        assertArrayEquals(Files.readAllBytes(runDir(1).resolve("snapshot_000")), first);
        assertFalse(java.util.Arrays.equals(SnapshotFile.open(TestResources.path("ics/galaxy_littleendian.dat"), 1)
                .readIds(), SnapshotFile.open(runDir(3).resolve("snapshot_000"), 1).readIds()));
        // the final snapshot: the same particles by ID
        Map<Integer, float[]> one = byId(runDir(1).resolve("snapshot_001"));
        Map<Integer, float[]> three = byId(runDir(3).resolve("snapshot_001"));
        assertEquals(60000, three.size());
        assertEquals(one.keySet(), three.keySet());
        for (Map.Entry<Integer, float[]> e : one.entrySet()) {
            assertArrayEquals(e.getValue(), three.get(e.getKey()), "ID " + e.getKey());
        }
    }

    /**
     * A rank-local failure in the run ends the whole world with a non-zero exit code instead of leaving the other
     * rank waiting. With TreeAllocFactor 0.329 on two ranks the tree of rank 0 alone overflows MaxNodes in the
     * first build (14805 nodes; rank 1's tree fits and it waits in the next collective), so the failure really is
     * one rank's. The value is pinned to the galaxy decomposition: if a change of the tree makes both ranks fail
     * or neither, this test fails explicitly (it never hangs).
     */
    @Test
    void rankLocalFailureAborts(@TempDir Path dir) throws Exception {
        Map<String, String> o = new LinkedHashMap<>();
        o.put("TreeAllocFactor", "0.329");
        o.put("BufferSize", "4");
        o.put("TimeMax", RUN_TIME_MAX);
        o.put("MaxSizeTimestep", "0.004");
        Path param = galaxyParam(dir, o);
        ByteArrayOutputStream err = new ByteArrayOutputStream();
        long t0 = System.nanoTime();
        int rc = Main.run(new String[] {param.toString(), "--threads", "2"},
                new PrintStream(new ByteArrayOutputStream()), new PrintStream(err, true, StandardCharsets.UTF_8));
        assertTrue(System.nanoTime() - t0 < 30_000_000_000L, "took more than 30 s");
        String e = err.toString(StandardCharsets.UTF_8);
        assertEquals(1, rc, e);
        assertTrue(e.contains("rank 0: maximum number 14805 of tree-nodes reached"), e);
        assertFalse(e.contains("rank 1: maximum number"), e);
        assertTrue(e.contains("rank 0 called abort(1)"), e);
    }

    /**
     * OutputDir is a string prefix, as in C ({@code sprintf("%s%s_%03d", OutputDir, SnapshotFileBase, num)},
     * io.c:101), but read_parameter_file first appends a '/' to a non-empty OutputDir that lacks one
     * (begrun.c:645-648, before the MPI_Bcast of All). So "out/" and "out" both put the files in out/.
     */
    @Test
    void outputDirIsAPrefixWithTheSlashAddedLikeC(@TempDir Path dir) throws Exception {
        Map<String, String> noSlash = new LinkedHashMap<>();
        noSlash.put("OutputDir", dir.resolve("a").resolve("out").toString());
        Path pa = galaxyParam(Files.createDirectories(dir.resolve("a")), noSlash);
        Result a = run(2, pa.toString(), "--write-initial-snapshot");
        assertEquals(0, a.codes()[0], a.err()[0]);
        assertTrue(Files.exists(dir.resolve("a/out/snapshot_000")));
        assertTrue(Files.exists(dir.resolve("a/out/parameters-usedvalues")));
        assertFalse(Files.exists(dir.resolve("a/outsnapshot_000")));

        Path pb = galaxyParam(Files.createDirectories(dir.resolve("b")), Map.of());
        Result b = run(2, pb.toString(), "--write-initial-snapshot");
        assertEquals(0, b.codes()[0], b.err()[0]);
        assertArrayEquals(Files.readAllBytes(dir.resolve("a/out/snapshot_000")),
                Files.readAllBytes(dir.resolve("b/out/snapshot_000")));
    }

    /** A communicator forwarding every call (tests override what they instrument). */
    private static class ForwardingCommunicator implements Communicator {
        private final Communicator c;

        ForwardingCommunicator(Communicator c) {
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
}
