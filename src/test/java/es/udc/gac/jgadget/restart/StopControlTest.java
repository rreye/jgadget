// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.restart;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.SerialCommunicator;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.restart.StopControl.Action;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class StopControlTest {

    @TempDir
    Path dir;

    private Parameters params(String timeLimit, String betweenRestarts) throws Exception {
        return ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.OutputDir, dir.toString()).withOverride(Param.TimeLimitCPU, timeLimit)
                .withOverride(Param.CpuTimeBetRestartFile, betweenRestarts);
    }

    private StopControl serial(String timeLimit, String betweenRestarts) throws Exception {
        return new StopControl(new SerialCommunicator(), params(timeLimit, betweenRestarts), OptionalInt.empty(), null);
    }

    @Test
    void stopFileRemoved() throws Exception {
        StopControl s = serial("1000", "1000");
        s.begin();
        assertEquals(Action.NONE, s.decide(1));
        Files.createFile(dir.resolve("stop"));
        assertEquals(Action.STOP_FILE, s.decide(2));
        assertFalse(Files.exists(dir.resolve("stop")));
    }

    /** Said once, by rank 0, and only for a real file: the development variable has none. */
    @Test
    void stopFileIsReported() throws Exception {
        Parameters p = params("1000", "1000");
        for (int np : new int[] {1, 3}) {
            ByteArrayOutputStream log = new ByteArrayOutputStream();
            ThreadCommunicator.run(np, c -> {
                StopControl s = new StopControl(c, p, OptionalInt.of(1), new PrintStream(log));
                assertEquals(Action.NONE, s.decide(1));
                assertEquals(Action.STOP_FILE, s.decide(2));
                assertEquals("", log.toString(), "the variable");
                c.barrier();
                if (c.rank() == 0) {
                    Files.createFile(dir.resolve("stop"));
                }
                assertEquals(Action.STOP_FILE, s.decide(3));
            });
            assertEquals("stop file found. stopping.\n", log.toString(), "np " + np);
        }
    }

    /** A stop file left from before the run is not removed at the start: it stops the run after its first step, as in C. */
    @Test
    void beginRemovesOnlyTheContinueFile() throws Exception {
        Files.createFile(dir.resolve("stop"));
        Files.createFile(dir.resolve("cont"));
        serial("1000", "1000").begin();
        assertTrue(Files.exists(dir.resolve("stop")));
        assertFalse(Files.exists(dir.resolve("cont")));
    }

    @Test
    void timeLimitIsBeyond85PerCent() throws Exception {
        StopControl s = serial("100", "1000");
        s.addCpu(60);
        s.addCpu(25);
        assertEquals(Action.NONE, s.decide(1), "exactly 85 %");
        s.addCpu(0.001);
        assertEquals(Action.TIME_LIMIT, s.decide(2));
    }

    /** With both, C stops for the time limit (stopflag 2), and has removed the stop file. */
    @Test
    void timeLimitWinsOverTheStopFile() throws Exception {
        ByteArrayOutputStream log = new ByteArrayOutputStream();
        StopControl s = new StopControl(new SerialCommunicator(), params("100", "0"), OptionalInt.empty(),
                new PrintStream(log));
        s.addCpu(90);
        Files.createFile(dir.resolve("stop"));
        assertEquals(Action.TIME_LIMIT, s.decide(1));
        assertFalse(Files.exists(dir.resolve("stop")));
        assertEquals("reaching time-limit. stopping.\n", log.toString());
    }

    /** The interval counts from the last write; the start-up counts in the first one, as in C. */
    @Test
    void periodicCountsFromTheLastWrite() throws Exception {
        StopControl s = serial("1000", "10");
        s.addCpu(9);
        assertEquals(Action.NONE, s.decide(1));
        s.addCpu(3);
        assertEquals(Action.PERIODIC, s.decide(2));
        s.addCpu(9);
        assertEquals(Action.NONE, s.decide(3));
        s.addCpu(1);
        assertEquals(Action.PERIODIC, s.decide(4), "exactly the interval");
    }

    /** Only after the kick of that step: a run resumed with the variable still set goes on. */
    @Test
    void stopFileAtStep() throws Exception {
        StopControl s = new StopControl(new SerialCommunicator(), params("1000", "1000"), OptionalInt.of(4), null);
        assertEquals(Action.NONE, s.decide(4));
        assertEquals(Action.STOP_FILE, s.decide(5));
        assertEquals(Action.NONE, s.decide(6));
    }

    /** The clocks of the ranks differ; that of rank 0 decides, and only it touches the files. */
    @Test
    void rankZeroDecides() throws Exception {
        Parameters p = params("100", "1000");
        for (int slow : new int[] {0, 1}) {
            List<Action> actions = ThreadCommunicator.map(3, c -> {
                StopControl s = new StopControl(c, p, OptionalInt.empty(), null);
                s.addCpu(c.rank() == slow ? 90 : 10);
                return s.decide(1);
            });
            Action want = slow == 0 ? Action.TIME_LIMIT : Action.NONE;
            assertEquals(List.of(want, want, want), actions);
        }
    }

    /** C ignores that a file can't be created or removed; here it is reported, and all the ranks go on. */
    @Test
    void fileFailuresDoNotEscape() throws Exception {
        Files.createDirectories(dir.resolve("stop/occupied"));
        Files.createDirectories(dir.resolve("cont/occupied"));
        ByteArrayOutputStream log = new ByteArrayOutputStream();
        Parameters p = params("100", "1000");
        List<Action> actions = ThreadCommunicator.map(2, c -> {
            StopControl s = new StopControl(c, p, OptionalInt.empty(), new PrintStream(log));
            s.begin();
            Action a = s.decide(1);
            s.writeContinueFile();
            return a;
        });
        assertEquals(List.of(Action.STOP_FILE, Action.STOP_FILE), actions);
        assertEquals(3, log.toString().lines().filter(l -> l.startsWith("could not ")).count(), log.toString());
    }

    @Test
    void continueFile() throws Exception {
        ThreadCommunicator.run(2, c ->
                new StopControl(c, params("1", "1"), OptionalInt.empty(), null).writeContinueFile());
        assertEquals(0, Files.size(dir.resolve("cont")));
    }
}
