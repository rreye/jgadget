// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.restart;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.SerialCommunicator;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.BuildOptions;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterException;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import java.io.IOException;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** The multi-rank tests catch the failure inside every rank: one left waiting would trip the deadlock timeout. */
class RestartFilesTest {

    private static final BuildOptions NONE = BuildOptions.none();

    @TempDir
    Path dir;

    private Parameters params(int parallelFiles) throws Exception {
        return ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.OutputDir, dir.toString())
                .withOverride(Param.RestartFile, "restart")
                .withOverride(Param.NumFilesWrittenInParallel, Integer.toString(parallelFiles));
    }

    private static BuildOptions options(String text) throws Exception {
        return BuildOptions.parse(text, "test");
    }

    private Path file(int rank) {
        return dir.resolve("restart." + rank);
    }

    private Path bak(int rank) {
        return dir.resolve("restart." + rank + ".bak");
    }

    private Path tmp(int rank) {
        return dir.resolve("restart." + rank + ".tmp");
    }

    /** Writes a set whose payload is {@code rank + 0.1 * step}. */
    private static void write(Communicator c, Parameters p, BuildOptions o, long step) throws Exception {
        RestartFiles.write(c, p, RestartHeader.of(c.size(), o, step),
                out -> out.writeDouble(c.rank() + 0.1 * step));
    }

    private static double read(Communicator c, Parameters p, BuildOptions o) throws Exception {
        double[] value = new double[1];
        RestartFiles.read(c, p, o, (header, in) -> value[0] = in.readDouble());
        return value[0];
    }

    private interface RankAction {
        void run(Communicator c) throws Exception;
    }

    /** Runs {@code action} on {@code np} ranks; every rank must fail, all with the same message, which is returned. */
    private static String failure(int np, Class<? extends Exception> type, RankAction action) {
        List<String> messages = ThreadCommunicator.map(np, c -> {
            try {
                action.run(c);
                return "no failure";
            } catch (Exception e) {
                return e.getClass().getName() + "|" + e.getMessage();
            }
        });
        for (String m : messages) {
            assertEquals(messages.get(0), m);
        }
        assertTrue(messages.get(0).startsWith(type.getName() + "|"), messages.get(0));
        return messages.get(0).substring(type.getName().length() + 1);
    }

    private static void assertContains(String text, String part) {
        assertTrue(text.contains(part), text);
    }

    private static void truncate(Path file, long bytesLess) throws IOException {
        try (FileChannel ch = FileChannel.open(file, StandardOpenOption.WRITE)) {
            ch.truncate(Math.max(0, ch.size() - bytesLess));
        }
    }

    private void assertNoTemporaries() throws IOException {
        try (var files = Files.list(dir)) {
            assertEquals(List.of(), files.filter(f -> f.toString().endsWith(".tmp")).toList());
        }
    }

    @Test
    void roundTripHeader() throws Exception {
        BuildOptions o = options("PERIODIC\nPMGRID=128\nENLARGEREGION=1.2\nUNEQUALSOFTENINGS\n");
        for (int np : new int[] {1, 2, 3, 5}) {
            for (int parallel = 1; parallel <= np; parallel++) {
                Parameters p = params(parallel);
                RestartHeader header = RestartHeader.of(np, o, 5_000_000_000L);
                ThreadCommunicator.run(np, c -> {
                    RestartFiles.write(c, p, header, out -> out.writeDouble(-0.0 + c.rank()));
                    double[] value = new double[1];
                    RestartHeader back = RestartFiles.read(c, p, o, (h, in) -> {
                        assertEquals(header, h);
                        value[0] = in.readDouble();
                    });
                    assertEquals(header, back);
                    assertEquals(c.rank(), value[0], 0.0);
                });
            }
        }
        assertNoTemporaries();
    }

    @Test
    void emptyBodyIsValid() throws Exception {
        Parameters p = params(1);
        SerialCommunicator c = new SerialCommunicator();
        RestartFiles.write(c, p, RestartHeader.of(1, NONE, 0), out -> { });
        assertEquals(0, RestartFiles.read(c, p, NONE, (h, in) -> { }).step());
    }

    /** NTask = 5 and 2 parallel files: groups of 3, so at most 2 ranks work at the same time (restart.c). */
    @Test
    void groupsLimitTheParallelAccesses() throws Exception {
        Parameters p = params(2);
        AtomicInteger busy = new AtomicInteger();
        AtomicInteger most = new AtomicInteger();
        ThreadCommunicator.run(5, c -> {
            RestartFiles.write(c, p, RestartHeader.of(5, NONE, 1), out -> work(busy, most));
            RestartFiles.read(c, p, NONE, (h, in) -> work(busy, most));
        });
        assertTrue(most.get() <= 2, "ranks at the same time: " + most.get());
    }

    private static void work(AtomicInteger busy, AtomicInteger most) {
        most.accumulateAndGet(busy.incrementAndGet(), Math::max);
        try {
            Thread.sleep(20);
        } catch (InterruptedException e) {
            throw new IllegalStateException(e);
        }
        busy.decrementAndGet();
    }

    @Test
    void previousFileBecomesBak() throws Exception {
        Parameters p = params(1);
        ThreadCommunicator.run(2, c -> write(c, p, NONE, 1));
        assertFalse(Files.exists(bak(0)));
        List<byte[]> first = List.of(Files.readAllBytes(file(0)), Files.readAllBytes(file(1)));
        ThreadCommunicator.run(2, c -> write(c, p, NONE, 2));
        ThreadCommunicator.run(2, c -> assertEquals(c.rank() + 0.1 * 2, read(c, p, NONE)));
        for (int r = 0; r < 2; r++) {
            assertArrayEquals(first.get(r), Files.readAllBytes(bak(r)));
        }
        assertNoTemporaries();
    }

    @Test
    void truncatedFileFailsOnAllRanks() throws Exception {
        for (int parallel : new int[] {1, 2, 3}) {
            Parameters p = params(parallel);
            for (long cut : new long[] {1, 8, 40, Long.MAX_VALUE / 2}) {
                ThreadCommunicator.run(3, c -> write(c, p, NONE, 1));
                truncate(file(2), cut);
                AtomicInteger bodies = new AtomicInteger();
                String m = failure(3, IOException.class,
                        c -> RestartFiles.read(c, p, NONE, (h, in) -> bodies.incrementAndGet()));
                assertContains(m, "task 2");
                assertContains(m, "restart.2");
                assertContains(m, "truncated");
                assertEquals(0, bodies.get(), "no body is read when a file is rejected");
            }
        }
    }

    @Test
    void trailingBytesRejected() throws Exception {
        Parameters p = params(1);
        ThreadCommunicator.run(2, c -> write(c, p, NONE, 1));
        Files.write(file(1), new byte[3], StandardOpenOption.APPEND);
        assertContains(failure(2, IOException.class, c -> read(c, p, NONE)), "task 1");
    }

    @Test
    void missingFileFailsOnAllRanks() throws Exception {
        Parameters p = params(1);
        ThreadCommunicator.run(3, c -> write(c, p, NONE, 1));
        Files.delete(file(1));
        String m = failure(3, IOException.class, c -> read(c, p, NONE));
        assertContains(m, "restart.1");
        assertContains(m, "not found");
    }

    @Test
    void otherVersionAndForeignFileRejected() throws Exception {
        Parameters p = params(1);
        ThreadCommunicator.run(2, c -> RestartFiles.write(c, p,
                new RestartHeader(c.rank() == 1 ? RestartHeader.VERSION + 1 : RestartHeader.VERSION, 2,
                        NONE.canonical(), 1), out -> out.writeDouble(1)));
        assertContains(failure(2, IOException.class, c -> read(c, p, NONE)),
                "version " + (RestartHeader.VERSION + 1));
        Files.write(file(1), new byte[200]);
        assertContains(failure(2, IOException.class, c -> read(c, p, NONE)), "not a jgadget restart file");
    }

    @Test
    void fileOfAnotherTaskRejected() throws Exception {
        Parameters p = params(1);
        ThreadCommunicator.run(2, c -> write(c, p, NONE, 1));
        Files.copy(file(0), file(1), StandardCopyOption.REPLACE_EXISTING);
        assertContains(failure(2, IOException.class, c -> read(c, p, NONE)), "task 0");
    }

    @Test
    void otherNpRejected() throws Exception {
        Parameters p = params(1);
        ThreadCommunicator.run(2, c -> write(c, p, NONE, 1));
        for (int np : new int[] {1, 3}) {
            String m = failure(np, IOException.class, c -> read(c, p, NONE));
            assertContains(m, "written by 2 tasks");
            assertContains(m, "this run has " + np);
        }
    }

    @Test
    void otherBuildOptionsRejected() throws Exception {
        Parameters p = params(1);
        ThreadCommunicator.run(2, c -> write(c, p, options("PMGRID=64\nENLARGEREGION=1.2"), 1));
        for (String other : new String[] {"", "PMGRID=128\nENLARGEREGION=1.2", "PMGRID=64\nENLARGEREGION=1.3",
            "PMGRID=64\nENLARGEREGION=1.2\nPERIODIC", "PMGRID=64\nENLARGEREGION=1.2\nUNEQUALSOFTENINGS",
            "PMGRID=64\nENLARGEREGION=1.2\nCOMPUTE_POTENTIAL_ENERGY"}) {
            String m = failure(2, IOException.class, c -> read(c, p, options(other)));
            assertContains(m, "PMGRID=64");
            assertContains(m, options(other).canonical());
        }
        // options without effect in jgadget do not matter
        ThreadCommunicator.run(2, c -> read(c, p, options("PEANOHILBERT\nENLARGEREGION=1.2\nPMGRID=64")));
    }

    @Test
    void ranksAtDifferentStepsRejected() throws Exception {
        Parameters p = params(1);
        ThreadCommunicator.run(3, c -> write(c, p, NONE, 1));
        ThreadCommunicator.run(3, c -> write(c, p, NONE, 2));
        Files.move(bak(2), file(2), StandardCopyOption.REPLACE_EXISTING);
        String m = failure(3, IOException.class, c -> read(c, p, NONE));
        assertContains(m, "task 2");
        assertContains(m, "step 1");
        assertContains(m, "step 2");
    }

    /** With several files of a later step, each message leads to one of them, that of task 0 included (README.md). */
    @Test
    void laterFilesAreFoundOneByOne() throws Exception {
        Parameters p = params(1);
        ThreadCommunicator.run(3, c -> write(c, p, NONE, 1));
        ThreadCommunicator.run(3, c -> write(c, p, NONE, 2));
        Files.move(bak(2), file(2), StandardCopyOption.REPLACE_EXISTING);
        String notConsistent = ", not consistent with the one on task 0, of step ";
        assertEquals("task 2: the restart file " + file(2) + " is of step 1" + notConsistent + 2,
                failure(3, IOException.class, c -> read(c, p, NONE)));
        Files.copy(bak(0), file(0), StandardCopyOption.REPLACE_EXISTING);
        assertEquals("task 1: the restart file " + file(1) + " is of step 2" + notConsistent + 1,
                failure(3, IOException.class, c -> read(c, p, NONE)));
        Files.copy(bak(1), file(1), StandardCopyOption.REPLACE_EXISTING);
        ThreadCommunicator.run(3, c -> assertEquals(c.rank() + 0.1, read(c, p, NONE)));

        // two later files at once: the lowest task is named first, the other one when that is mended
        ThreadCommunicator.run(3, c -> write(c, p, NONE, 2));
        for (int r = 0; r < 3; r++) {
            Files.copy(bak(r), file(r), StandardCopyOption.REPLACE_EXISTING);
            if (r < 2) {
                int later = r + 1;
                assertEquals("task " + later + ": the restart file " + file(later) + " is of step 2" + notConsistent
                        + 1, failure(3, IOException.class, c -> read(c, p, NONE)));
            }
        }
        ThreadCommunicator.run(3, c -> assertEquals(c.rank() + 0.1, read(c, p, NONE)));
    }

    @Test
    void fewerRanksThanParallelWritesRejected() throws Exception {
        Parameters p = params(3);
        assertContains(failure(2, ParameterException.class, c -> write(c, p, NONE, 1)), "NumFilesWrittenInParallel");
        assertContains(failure(2, ParameterException.class, c -> read(c, p, NONE)), "NumFilesWrittenInParallel");
        Parameters zero = params(0);
        failure(2, ParameterException.class, c -> write(c, zero, NONE, 1));
        assertFalse(Files.exists(file(0)));
    }

    @Test
    void failedWriteKeepsBak() throws Exception {
        for (int parallel : new int[] {1, 2, 3}) {
            for (int bad = 0; bad < 3; bad++) {
                for (boolean unchecked : new boolean[] {false, true}) {
                    Parameters p = params(parallel);
                    final int badRank = bad;
                    ThreadCommunicator.run(3, c -> write(c, p, NONE, 1));
                    ThreadCommunicator.run(3, c -> write(c, p, NONE, 2));
                    List<byte[]> before = contents(3);
                    String m = failure(3, IOException.class, c -> RestartFiles.write(c, p,
                            RestartHeader.of(3, NONE, 3), out -> {
                                out.write(new byte[100_000]);
                                if (c.rank() == badRank) {
                                    if (unchecked) {
                                        throw new IllegalStateException("disk full");
                                    }
                                    throw new IOException("disk full");
                                }
                            }));
                    assertContains(m, "task " + bad);
                    assertContains(m, "disk full");
                    assertSameContents(before, contents(3));
                    assertNoTemporaries();
                    ThreadCommunicator.run(3, c -> assertEquals(c.rank() + 0.1 * 2, read(c, p, NONE)));
                }
            }
        }
    }

    /** The temporary of rank 1 cannot be created. */
    @Test
    void unwritableTemporaryKeepsBak() throws Exception {
        Parameters p = params(1);
        ThreadCommunicator.run(2, c -> write(c, p, NONE, 1));
        ThreadCommunicator.run(2, c -> write(c, p, NONE, 2));
        List<byte[]> before = contents(2);
        Files.createDirectories(dir.resolve("restart.1.tmp/x"));
        assertContains(failure(2, IOException.class, c -> write(c, p, NONE, 3)), "restart.1");
        assertSameContents(before, contents(2));
    }

    /** Rank 1 cannot replace its .bak: the renames of rank 0 are undone, so the previous set stays whole. */
    @Test
    void failedRenameRestoresThePreviousSet() throws Exception {
        Parameters p = params(1);
        ThreadCommunicator.run(2, c -> write(c, p, NONE, 1));
        Files.createDirectories(bak(1).resolve("x"));
        failure(2, IOException.class, c -> write(c, p, NONE, 2));
        ThreadCommunicator.run(2, c -> assertEquals(c.rank() + 0.1, read(c, p, NONE)));
        assertNoTemporaries();
    }

    /**
     * The new file of rank 1 can't take its final name, once the previous one is already the .bak: the temporary has
     * been removed while it was written.
     */
    @Test
    void failedFinalRenameRestoresThePreviousFile() throws Exception {
        Parameters p = params(1);
        ThreadCommunicator.run(2, c -> write(c, p, NONE, 1));
        List<byte[]> before = List.of(Files.readAllBytes(file(0)), Files.readAllBytes(file(1)));
        String m = failure(2, IOException.class, c -> RestartFiles.write(c, p, RestartHeader.of(2, NONE, 2), out -> {
            if (c.rank() == 1) {
                Files.delete(tmp(1));
            }
        }));
        assertContains(m, "task 1: ");
        assertContains(m, "restart.1.tmp");
        assertFalse(m.contains("could not move back"), m);
        for (int r = 0; r < 2; r++) {
            assertArrayEquals(before.get(r), Files.readAllBytes(file(r)));
            assertFalse(Files.exists(bak(r)));
        }
        ThreadCommunicator.run(2, c -> assertEquals(c.rank() + 0.1, read(c, p, NONE)));
        assertNoTemporaries();
    }

    /**
     * One rank can't rename its previous file, and another can't undo its own renames: a directory that is not empty
     * has taken the place of its new file. Every rank says both things, and the third one undoes its renames.
     */
    @Test
    void failedRollbackIsReported() throws Exception {
        for (int[] ranks : new int[][] {{0, 1, 2}, {1, 2, 0}, {2, 0, 1}}) {
            int stuck = ranks[0];
            int failing = ranks[1];
            int good = ranks[2];
            Parameters p = params(1);
            ThreadCommunicator.run(3, c -> write(c, p, NONE, 1));
            byte[] previous = Files.readAllBytes(file(stuck));
            Files.deleteIfExists(bak(failing));
            Files.createDirectories(bak(failing).resolve("x"));
            String m = failure(3, IOException.class,
                    c -> RestartFiles.write(c, p, RestartHeader.of(3, NONE, 2), out -> {
                        if (c.rank() == stuck) {
                            Files.delete(tmp(stuck));
                            Files.createDirectories(tmp(stuck).resolve("x"));
                        }
                    }));
            assertTrue(m.startsWith("task " + failing + ": "), m);
            assertContains(m, "restart." + failing + ".bak");
            assertContains(m, "; task " + stuck + ": could not move back the previous restart file, which is in "
                    + bak(stuck) + " (");
            assertTrue(m.endsWith("; other tasks may be in the same state"), m);
            assertFalse(m.contains("task " + good), m);
            assertArrayEquals(previous, Files.readAllBytes(bak(stuck)));

            // what the message says is enough to get the previous set back
            Files.delete(file(stuck).resolve("x"));
            Files.delete(file(stuck));
            Files.move(bak(stuck), file(stuck));
            ThreadCommunicator.run(3, c -> assertEquals(c.rank() + 0.1, read(c, p, NONE)));
            assertNoTemporaries();
            Files.delete(bak(failing).resolve("x"));
            Files.delete(bak(failing));
        }
    }

    /** What one rank can't allocate is a failure of all of them, with a message. */
    @Test
    void outOfMemoryWhileReadingFailsOnAllRanks() throws Exception {
        Parameters p = params(1);
        ThreadCommunicator.run(3, c -> write(c, p, NONE, 7));
        String m = failure(3, IOException.class, c -> RestartFiles.read(c, p, NONE, (h, in) -> {
            in.readDouble();
            if (c.rank() == 1) {
                throw new OutOfMemoryError("Java heap space");
            }
        }));
        assertContains(m, "task 1: not enough memory");
        assertContains(m, "PartAllocFactor");
    }

    @Test
    void bodyReadPastItsEndOrNotToItsEndFailsOnAllRanks() throws Exception {
        for (int parallel : new int[] {1, 3}) {
            Parameters p = params(parallel);
            ThreadCommunicator.run(3, c -> write(c, p, NONE, 1));
            assertContains(failure(3, IOException.class, c -> RestartFiles.read(c, p, NONE, (h, in) -> {
                in.readDouble();
                if (c.rank() == 1) {
                    in.readByte();
                }
            })), "task 1");
            assertContains(failure(3, IOException.class, c -> RestartFiles.read(c, p, NONE, (h, in) -> {
                if (c.rank() != 1) {
                    in.readDouble();
                }
            })), "task 1");
            assertContains(failure(3, IOException.class, c -> RestartFiles.read(c, p, NONE, (h, in) -> {
                in.readDouble();
                if (c.rank() == 2) {
                    throw new IllegalArgumentException("PartAllocFactor is too small");
                }
            })), "PartAllocFactor is too small");
        }
    }

    @Test
    void writeRejectsAHeaderOfAnotherNp() throws Exception {
        Parameters p = params(1);
        failure(2, IllegalArgumentException.class,
                c -> RestartFiles.write(c, p, RestartHeader.of(3, NONE, 1), out -> { }));
    }

    /** The current file and the .bak of every rank. */
    private List<byte[]> contents(int np) throws IOException {
        List<byte[]> all = new ArrayList<>();
        for (int r = 0; r < np; r++) {
            all.add(Files.readAllBytes(file(r)));
            all.add(Files.readAllBytes(bak(r)));
        }
        return all;
    }

    private static void assertSameContents(List<byte[]> expected, List<byte[]> actual) {
        for (int i = 0; i < expected.size(); i++) {
            assertArrayEquals(expected.get(i), actual.get(i));
        }
    }
}
