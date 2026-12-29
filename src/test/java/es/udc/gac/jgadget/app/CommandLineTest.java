// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.app;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Path;
import org.junit.jupiter.api.Test;

class CommandLineTest {

    @Test
    void defaultsRestartFlagZero() {
        CommandLine c = CommandLine.parse(new String[] {"a.param"});
        assertEquals(Path.of("a.param"), c.parameterFile());
        assertEquals(0, c.restartFlag());
        assertTrue(c.configFile().isEmpty());
        assertFalse(c.writeInitialSnapshot());
    }

    @Test
    void parsesConfigAndFlag() {
        CommandLine c = CommandLine.parse(
                new String[] {"a.param", "2", "--config", "cfg.txt", "--write-initial-snapshot"});
        assertEquals(2, c.restartFlag());
        assertEquals(Path.of("cfg.txt"), c.configFile().orElseThrow());
        assertTrue(c.writeInitialSnapshot());
    }

    @Test
    void rejectsMissingParameterFile() {
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> CommandLine.parse(new String[] {}));
        assertEquals("Call with <ParameterFile> [<RestartFlag>] [--config <file>]"
                + " [--write-initial-snapshot | --dump-step0 <file-prefix>] [--threads <n>]", e.getMessage());
        assertThrows(IllegalArgumentException.class,
                () -> CommandLine.parse(new String[] {"a.param", "--config"}));
        assertThrows(IllegalArgumentException.class,
                () -> CommandLine.parse(new String[] {"a.param", "x"}));
    }

    @Test
    void dumpStep0Option() {
        assertTrue(CommandLine.parse(new String[] {"a.param"}).dumpStep0().isEmpty());
        CommandLine c = CommandLine.parse(new String[] {"a.param", "--dump-step0", "out/gdump_0"});
        assertEquals(Path.of("out/gdump_0"), c.dumpStep0().orElseThrow());
        assertFalse(c.writeInitialSnapshot());
        for (String[] bad : new String[][] {
                {"a.param", "--dump-step0"},
                {"a.param", "--dump-step0", "a", "--dump-step0", "b"},
                {"a.param", "--dump-step0", "a", "--write-initial-snapshot"}}) {
            IllegalArgumentException e = assertThrows(IllegalArgumentException.class, () -> CommandLine.parse(bad));
            assertEquals(CommandLine.USAGE, e.getMessage());
        }
    }

    @Test
    void threadsOption() {
        assertTrue(CommandLine.parse(new String[] {"a.param"}).threads().isEmpty());
        CommandLine c = CommandLine.parse(new String[] {"a.param", "--threads", "4", "--write-initial-snapshot"});
        assertEquals(4, c.threads().getAsInt());
        assertTrue(c.writeInitialSnapshot());
        assertEquals(1, CommandLine.parse(new String[] {"--threads", "1", "a.param"}).threads().getAsInt());
        for (String[] bad : new String[][] {
                {"a.param", "--threads", "0"},
                {"a.param", "--threads", "-2"},
                {"a.param", "--threads", "two"},
                {"a.param", "--threads", "1.5"},
                {"a.param", "--threads"},
                {"a.param", "--threads", "2", "--threads", "2"}}) {
            IllegalArgumentException e = assertThrows(IllegalArgumentException.class, () -> CommandLine.parse(bad));
            assertEquals(CommandLine.USAGE, e.getMessage());
        }
    }
}
