// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.integrate;

import static es.udc.gac.jgadget.units.PhysicalConstants.TIMEBASE;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.cosmology.Timeline;
import es.udc.gac.jgadget.particles.Particles;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

class SyncPointTest {

    /** galaxy.param with snapshots every {@code bet} from {@code first} (OutputListOn 0). */
    private static Parameters params(double first, double bet) throws Exception {
        return ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.TimeOfFirstSnapshot, Double.toString(first))
                .withOverride(Param.TimeBetSnapshot, Double.toString(bet));
    }

    /** Two particles moving with constant velocities, ending their steps at the given times. */
    private static Particles two(int tiEnd0, int tiEnd1) {
        Particles p = Particles.allocate(2, 0);
        p.setCounts(2, 0);
        for (int i = 0; i < 2; i++) {
            p.mass()[i] = 1.0;
            p.id()[i] = i + 1;
            p.type()[i] = 1;
            p.pos()[3 * i] = 1.0 + i;
            p.pos()[3 * i + 1] = -2.0;
            p.pos()[3 * i + 2] = 0.5;
            p.vel()[3 * i] = 3.0;
            p.vel()[3 * i + 1] = -1.5 * (i + 1);
            p.vel()[3 * i + 2] = 0.25;
        }
        p.tiEndStep()[0] = tiEnd0;
        p.tiEndStep()[1] = tiEnd1;
        return p;
    }

    @Test
    void multipleOutputsInOneStep() throws Exception {
        // Newtonian [0, 1]: the interval is exactly 2^-28 and the times below are exact.
        Timeline t = Timeline.create(false, 0.0, 1.0);
        double dti = t.timebaseInterval();
        OutputSchedule schedule = OutputSchedule.create(params(0.125, 0.25), t);
        int o1 = TIMEBASE / 8;
        int o2 = 3 * (TIMEBASE / 8);
        int o3 = 5 * (TIMEBASE / 8);
        int min = TIMEBASE / 2;
        Particles p = two(min, TIMEBASE);

        SyncPoint sp = new SyncPoint(t, null, p, schedule);
        List<Double> drifts = new ArrayList<>();
        sp.setDriftListener(drifts::add);
        assertEquals(o1, sp.tiNextOutput());

        assertEquals(min, sp.findNext(p, p.count()));
        assertFalse(sp.fullStep());
        assertEquals(1, sp.activeCount());

        List<Integer> outputs = new ArrayList<>();
        List<Double> times = new ArrayList<>();
        List<Double> x0 = new ArrayList<>();
        sp.advanceTo(min, (ti, time) -> {
            outputs.add(ti);
            times.add(time);
            x0.add(p.pos()[0]);
        });

        assertEquals(List.of(o1, o2), outputs);
        assertEquals(List.of(0.125, 0.375), times);
        assertEquals(List.of(1.0 + 3.0 * 0.125, 1.0 + 3.0 * 0.375), x0);
        assertEquals(List.of(o1 * dti, (o2 - o1) * dti, (min - o2) * dti), drifts);
        assertEquals(min, sp.tiCurrent());
        assertEquals(0.5, sp.time());
        assertEquals(0.5, sp.timeStep());
        assertEquals(o3, sp.tiNextOutput());
        assertEquals(1.0 + 3.0 * 0.5, p.pos()[0]);
    }

    @Test
    void outputAtSyncPointStillDriftsZeroSegment() throws Exception {
        Timeline t = Timeline.create(false, 0.0, 1.0);
        OutputSchedule schedule = OutputSchedule.create(params(0.5, 0.5), t);
        int min = TIMEBASE / 2;
        Particles p = two(min, min);

        SyncPoint sp = new SyncPoint(t, null, p, schedule);
        List<Double> drifts = new ArrayList<>();
        sp.setDriftListener(drifts::add);
        assertEquals(min, sp.findNext(p, p.count()));
        assertEquals(true, sp.fullStep());
        assertEquals(2, sp.activeCount());

        List<Integer> outputs = new ArrayList<>();
        sp.advanceTo(min, (ti, time) -> outputs.add(ti));

        assertEquals(List.of(min), outputs);
        assertEquals(List.of(0.5, 0.0), drifts);
        assertEquals(TIMEBASE, sp.tiNextOutput());
    }

    @Test
    void driftIsExactForConstantVelocity() throws Exception {
        Timeline t = Timeline.create(false, 0.0, 3.0);
        Particles p = two(0, 0);
        double[] pos0 = p.pos().clone();
        SyncPoint sp = new SyncPoint(t, null, p, OutputSchedule.create(params(0.0, 0.5), t));
        int ti0 = 12345;
        int ti1 = 98765432;

        sp.drift(ti0, ti1);

        double dt = t.time(ti1) - t.time(ti0);
        for (int k = 0; k < 6; k++) {
            assertEquals(pos0[k] + p.vel()[k] * dt, p.pos()[k], 1e-14);
        }
    }

    @Test
    void gasHookRunsBeforeTheTreeListener() throws Exception {
        Timeline t = Timeline.create(false, 0.0, 1.0);
        Particles p = two(0, 0);
        SyncPoint sp = new SyncPoint(t, null, p, OutputSchedule.create(params(0.0, 0.5), t));
        List<String> calls = new ArrayList<>();
        List<Double> xAtHook = new ArrayList<>();
        sp.setGasDrift((ti0, ti1, dt) -> {
            calls.add("gas " + ti0 + " " + ti1 + " " + dt);
            xAtHook.add(p.pos()[0]);
        });
        sp.setDriftListener(dt -> calls.add("tree " + dt));

        int ti0 = TIMEBASE / 4;
        int ti1 = TIMEBASE / 2;
        sp.drift(ti0, ti1);

        double dt = (ti1 - ti0) * t.timebaseInterval();
        assertEquals(List.of("gas " + ti0 + " " + ti1 + " " + dt, "tree " + dt), calls);
        // the hook sees the positions already drifted
        assertEquals(List.of(1.0 + 3.0 * dt), xAtHook);
    }

    @Test
    void gasHookRunsOnZeroLengthDrift() throws Exception {
        Timeline t = Timeline.create(false, 0.0, 1.0);
        Particles p = two(0, 0);
        SyncPoint sp = new SyncPoint(t, null, p, OutputSchedule.create(params(0.0, 0.5), t));
        List<Double> dts = new ArrayList<>();
        sp.setGasDrift((ti0, ti1, dt) -> dts.add(dt));
        sp.drift(777, 777);
        assertEquals(List.of(0.0), dts);
    }

    @Test
    void gasFreeSyncPointBehavesAsBefore() throws Exception {
        Timeline t = Timeline.create(false, 0.0, 1.0);
        Particles p = two(0, 0);
        SyncPoint sp = new SyncPoint(t, null, p, OutputSchedule.create(params(0.0, 0.5), t));
        double dt = 1000 * t.timebaseInterval();
        sp.drift(0, 1000);
        assertEquals(1.0 + 3.0 * dt, p.pos()[0]);
        sp.setGasDrift(null);
        sp.drift(0, 1000);
        assertEquals(1.0 + 3.0 * dt + 3.0 * dt, p.pos()[0]);
    }

    /** Particles ending their steps at the given integer times. */
    private static Particles ending(int... tiEnd) {
        Particles p = Particles.allocate(Math.max(1, tiEnd.length), 0);
        p.setCounts(tiEnd.length, 0);
        for (int i = 0; i < tiEnd.length; i++) {
            p.mass()[i] = 1.0;
            p.id()[i] = i + 1;
            p.type()[i] = 1;
            p.tiEndStep()[i] = tiEnd[i];
        }
        return p;
    }

    /** A PM step state with {@code beg = 0} and {@code end = step}. */
    private static PmSteps pmEndingAt(Timeline t, int step) {
        PmSteps pm = new PmSteps(t, null);
        pm.advance(0, step * t.timebaseInterval());
        assertEquals(step, pm.endStep());
        return pm;
    }

    @Test
    void clampsMinGlobAndForcesFullStep() throws Exception {
        Timeline t = Timeline.create(false, 0.0, 1.0);
        OutputSchedule schedule = OutputSchedule.create(params(0.5, 0.5), t);

        // every particle ends beyond the PM step end: minGlob is clamped, nobody is active
        Particles p = ending(12, 16);
        SyncPoint sp = new SyncPoint(t, null, p, schedule);
        PmSteps pm = pmEndingAt(t, 8);
        sp.setPmSteps(pm);
        assertEquals(8, sp.findNext(p, p.count()));
        assertTrue(sp.fullStep());
        assertEquals(0, sp.activeCount());
        assertTrue(pm.clampedLast());

        // the active count is taken with the clamped minGlob
        Particles q = ending(8, 12, 16, 8);
        SyncPoint sq = new SyncPoint(t, null, q, schedule);
        PmSteps pmq = pmEndingAt(t, 8);
        sq.setPmSteps(pmq);
        assertEquals(8, sq.findNext(q, q.count()));
        assertTrue(sq.fullStep());
        assertEquals(2, sq.activeCount());
        assertFalse(pmq.clampedLast());

        // minGlob below the PM step end: nothing changes
        Particles r = ending(4, 12);
        SyncPoint sr = new SyncPoint(t, null, r, schedule);
        sr.setPmSteps(pmEndingAt(t, 8));
        assertEquals(4, sr.findNext(r, r.count()));
        assertFalse(sr.fullStep());
        assertEquals(1, sr.activeCount());
    }

    @Test
    void noPmStepsChangesNothing() throws Exception {
        Timeline t = Timeline.create(false, 0.0, 1.0);
        OutputSchedule schedule = OutputSchedule.create(params(0.5, 0.5), t);
        Particles p = ending(12, 16);
        SyncPoint sp = new SyncPoint(t, null, p, schedule);
        assertEquals(12, sp.findNext(p, p.count()));
        assertFalse(sp.fullStep());
        assertEquals(1, sp.activeCount());

        // clearing the PM steps restores that behaviour
        sp.setPmSteps(pmEndingAt(t, 8));
        sp.setPmSteps(null);
        assertEquals(12, sp.findNext(p, p.count()));
        assertFalse(sp.fullStep());
        assertEquals(1, sp.activeCount());
    }

    @Test
    void clampIsCollective() throws Exception {
        Timeline t = Timeline.create(false, 0.0, 1.0);
        OutputSchedule schedule = OutputSchedule.create(params(0.5, 0.5), t);
        for (int pmEnd : new int[] {8, 16, 32}) {
            // rank 0 ends at 16, rank 1 has no particles, rank 2 ends at 24 and 16
            List<long[]> res = ThreadCommunicator.map(3, c -> {
                Particles p = c.rank() == 0 ? ending(16) : c.rank() == 1 ? ending() : ending(24, 16);
                int n = c.rank() == 1 ? 0 : p.count();
                SyncPoint sp = new SyncPoint(c, t, null, p, schedule);
                sp.setPmSteps(pmEndingAt(t, pmEnd));
                int min = sp.findNext(p, n);
                return new long[] {min, sp.fullStep() ? 1 : 0, sp.activeCount()};
            });
            // clamped (8), exactly at the end (16: full step although rank 2 has a particle at 24), below it (32)
            int expectMin = Math.min(16, pmEnd);
            boolean full = pmEnd <= 16;
            long active = pmEnd < 16 ? 0 : 2;
            for (int r = 0; r < 3; r++) {
                assertEquals(expectMin, res.get(r)[0], "min, pmEnd " + pmEnd + " rank " + r);
                assertEquals(full ? 1 : 0, res.get(r)[1], "fullStep, pmEnd " + pmEnd + " rank " + r);
                assertEquals(active, res.get(r)[2], "active, pmEnd " + pmEnd + " rank " + r);
            }
        }
    }

    /**
     * The time is taken as saved, not found from {@code Ti_Current}, and the next output is the first one at or after
     * {@code Ti_Current}: stopping at an output time repeats it, as C.
     */
    @Test
    void restoreFindsTheNextOutputFromTiCurrent() throws Exception {
        Parameters params = ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.TimeOfFirstSnapshot, "0").withOverride(Param.TimeBetSnapshot, "0.25");
        Timeline t = Timeline.create(false, 0, 1);
        Particles p = Particles.allocate(1, 0);
        SyncPoint sp = new SyncPoint(t, null, p, OutputSchedule.create(params, t));
        int quarter = TIMEBASE / 4;
        sp.advanceTo(quarter, (ti, time) -> { });
        assertEquals(2 * quarter, sp.tiNextOutput());
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        sp.writeState(new DataOutputStream(bytes));
        SyncPoint.State saved = SyncPoint.State.read(
                new DataInputStream(new ByteArrayInputStream(bytes.toByteArray())));
        assertEquals(new SyncPoint.State(quarter, 0.25, 0.25), saved);

        SyncPoint other = new SyncPoint(t, null, p, OutputSchedule.create(params, t));
        other.restore(saved);
        assertEquals(quarter, other.tiNextOutput());
        other.restore(new SyncPoint.State(quarter + 1, 0.3, 0.01));
        assertEquals(quarter + 1, other.tiCurrent());
        assertEquals(0.3, other.time());
        assertEquals(0.01, other.timeStep());
        assertEquals(2 * quarter, other.tiNextOutput());
    }

    /** {@code find_next_outputtime(Ti_Current + 1)}: only an output at tick 0 is skipped, not one at tick 1. */
    @Test
    void skipOutputAtStartSkipsTickZeroOnly() throws Exception {
        Timeline t = Timeline.create(false, 0.0, 1.0);
        double dti = t.timebaseInterval();
        Particles p = two(0, 0);

        SyncPoint atZero = new SyncPoint(t, null, p, OutputSchedule.create(params(0.0, 0.5), t));
        assertEquals(0, atZero.tiNextOutput());
        atZero.skipOutputAtStart();
        assertEquals(TIMEBASE / 2, atZero.tiNextOutput());

        SyncPoint atOne = new SyncPoint(t, null, p, OutputSchedule.create(params(dti, 0.5), t));
        assertEquals(1, atOne.tiNextOutput());
        atOne.skipOutputAtStart();
        assertEquals(1, atOne.tiNextOutput());

        // no output is left
        SyncPoint none = new SyncPoint(t, null, p, OutputSchedule.create(params(0.0, 2.0), t));
        none.skipOutputAtStart();
        assertEquals(-1, none.tiNextOutput());
    }
}
