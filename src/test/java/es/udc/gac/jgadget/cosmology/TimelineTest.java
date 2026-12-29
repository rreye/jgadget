// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.cosmology;

import static es.udc.gac.jgadget.units.PhysicalConstants.TIMEBASE;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.config.ParameterException;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import org.junit.jupiter.api.Test;

class TimelineTest {

    @Test
    void comovingEndpoints() {
        Timeline t = Timeline.create(true, 0.1, 1.0);
        assertEquals((Math.log(1.0) - Math.log(0.1)) / TIMEBASE, t.timebaseInterval(), 1e-20);
        assertEquals(0.1, t.time(0), 1e-14);
        assertEquals(1.0, t.time(TIMEBASE), 1e-14);
    }

    @Test
    void newtonianLinear() {
        Timeline t = Timeline.create(false, 2.0, 6.0);
        assertEquals(2.0, t.time(0), 1e-14);
        assertEquals(4.0, t.time(TIMEBASE / 2), 1e-14);
        assertEquals(6.0, t.time(TIMEBASE), 1e-14);
    }

    /** The interval is saved, not found again: after an extension of TimeMax it is not that of {@code create}. */
    @Test
    void stateRoundTrip() throws Exception {
        Timeline t = new Timeline(true, 0.1, 0.7, 3.0e-9 / 7);
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        t.writeState(new DataOutputStream(bytes));
        DataInputStream in = new DataInputStream(new ByteArrayInputStream(bytes.toByteArray()));
        assertEquals(t, Timeline.readState(in));
        assertEquals(0, in.available());
    }

    /** The span grows from 1 to 3, so two halvings are needed: at 2 per TIMEBASE the end does not fit yet. */
    @Test
    void halvesTicksUntilFit() throws Exception {
        Timeline.Readjusted r = Timeline.create(false, 0, 1).readjust(3);
        assertEquals(4, r.tickDivisor());
        assertEquals(new Timeline(false, 0, 3, 4.0 / TIMEBASE), r.timeline());

        // the timeline now reaches 4: up to there only TimeMax changes, and from the stored interval
        Timeline.Readjusted again = r.timeline().readjust(4);
        assertEquals(1, again.tickDivisor());
        assertEquals(new Timeline(false, 0, 4, 4.0 / TIMEBASE), again.timeline());
        assertEquals(2, again.timeline().readjust(4.1).tickDivisor());
    }

    @Test
    void readjustComovingUsesLogarithms() throws Exception {
        Timeline t = Timeline.create(true, 0.1, 0.2);
        // ln(0.7 / 0.1) / ln 2 = 2.8, although (0.7 - 0.1) / (0.2 - 0.1) = 6
        Timeline.Readjusted r = t.readjust(0.7);
        assertEquals(4, r.tickDivisor());
        assertEquals(new Timeline(true, 0.1, 0.7, 4 * t.timebaseInterval()), r.timeline());
    }

    @Test
    void reducingTimeMaxRejected() {
        String m = assertThrows(ParameterException.class, () -> Timeline.create(false, 0, 2).readjust(1.5))
                .getMessage();
        assertTrue(m.contains("not allowed to reduce TimeMax: it is 1.5 in the parameter file and 2.0"), m);
    }
}
