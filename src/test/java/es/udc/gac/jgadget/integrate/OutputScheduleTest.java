// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.integrate;

import static es.udc.gac.jgadget.units.PhysicalConstants.TIMEBASE;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.cosmology.Timeline;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class OutputScheduleTest {

    /** galaxy.param (OutputListOn 0) with the snapshot spacing overridden. */
    private static Parameters params(double first, double bet) throws Exception {
        return ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.TimeOfFirstSnapshot, Double.toString(first))
                .withOverride(Param.TimeBetSnapshot, Double.toString(bet));
    }

    /** The integer time of {@code time}, computed as in find_next_outputtime. */
    private static int ti(Timeline t, double time) {
        return t.comoving()
                ? (int) (Math.log(time / t.timeBegin()) / t.timebaseInterval())
                : (int) ((time - t.timeBegin()) / t.timebaseInterval());
    }

    @Test
    void geometricComoving() throws Exception {
        Timeline t = Timeline.create(true, 0.1, 1.0);
        OutputSchedule s = OutputSchedule.create(params(0.2, 2.0), t);

        List<Integer> expected = List.of(ti(t, 0.2), ti(t, 0.4), ti(t, 0.8));
        assertEquals(expected, s.all());
        assertEquals(expected.get(0), s.next(0));
        assertEquals(expected.get(1), s.next(expected.get(0) + 1));
        assertEquals(expected.get(2), s.next(expected.get(1) + 1));
        assertEquals(-1, s.next(expected.get(2) + 1));
        assertTrue(s.warnings().isEmpty());
    }

    @Test
    void arithmeticNewtonian() throws Exception {
        Timeline t = Timeline.create(false, 0.0, 2.0);
        OutputSchedule s = OutputSchedule.create(params(0.5, 0.5), t);

        assertEquals(List.of(TIMEBASE / 4, TIMEBASE / 2, 3 * (TIMEBASE / 4), TIMEBASE), s.all());
        assertEquals(TIMEBASE / 4, s.next(0));
        assertEquals(TIMEBASE / 2, s.next(TIMEBASE / 4 + 1));
        assertEquals(TIMEBASE, s.next(3 * (TIMEBASE / 4) + 1));
        assertEquals(-1, s.next(TIMEBASE + 1));
    }

    @Test
    void unsortedListIsSortedAndFiltered(@TempDir Path dir) throws Exception {
        Path list = dir.resolve("outputs.txt");
        Files.writeString(list, "0.9\n0.2\n5.0\n-1\n");
        Parameters params = ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.OutputListOn, "1")
                .withOverride(Param.OutputListFilename, list.toString());
        Timeline t = Timeline.create(false, 0.0, 1.0);

        OutputSchedule s = OutputSchedule.create(params, t);

        assertEquals(List.of(ti(t, 0.2), ti(t, 0.9)), s.all());
        assertEquals(ti(t, 0.2), s.next(0));
        assertEquals(ti(t, 0.9), s.next(ti(t, 0.2) + 1));
        assertEquals(-1, s.next(ti(t, 0.9) + 1));
        List<String> warnings = s.warnings();
        assertEquals(2, warnings.size());
        assertTrue(warnings.get(0).contains("5"), warnings.get(0));
        assertTrue(warnings.get(1).contains("-1"), warnings.get(1));
    }
}
