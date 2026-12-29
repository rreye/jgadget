// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (run.c, find_next_outputtime), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.integrate;

import es.udc.gac.jgadget.config.OutputList;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterException;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.cosmology.Timeline;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Locale;

/**
 * The snapshot times on the integer timeline ({@code find_next_outputtime} of {@code run.c}).
 *
 * <p>With {@code OutputListOn} the times come from {@code OutputListFilename} (relative to the
 * working directory); entries outside {@code [TimeBegin, TimeMax]} are discarded, as in C, and
 * reported through {@link #warnings()}. The list does not need to be sorted. Otherwise the times
 * start at {@code TimeOfFirstSnapshot} and grow by the factor {@code TimeBetSnapshot} when
 * comoving, or by the increment {@code TimeBetSnapshot} when not.
 *
 * <p>All times are converted to integers once, exactly as C does at each call (truncation of
 * {@code log(time/TimeBegin)/interval} or {@code (time-TimeBegin)/interval}). Since these
 * integers never decrease with the time and C asks for the next output from
 * {@code Ti_nextoutput + 1}, a sorted array without duplicates gives the same sequence.
 */
public final class OutputSchedule {

    /** Iteration limit of the {@code TimeBetSnapshot} loops in C. */
    private static final int MAX_ITER = 1000000;

    private final int[] ti;
    private final List<String> warnings;

    private OutputSchedule(int[] ti, List<String> warnings) {
        this.ti = ti;
        this.warnings = Collections.unmodifiableList(warnings);
    }

    /**
     * Builds the schedule from the parameters. The begin, end and kind (comoving or not) of the
     * timeline are taken from {@code timeline}.
     *
     * @throws ParameterException if the output list can't be read, or if {@code TimeBetSnapshot}
     *     is not {@code > 1} (comoving) or {@code > 0} (Newtonian) (C: {@code endrun(13123)})
     * @throws IllegalStateException if more than a million snapshot times are needed to reach
     *     {@code TimeBegin} or {@code TimeMax} (C: {@code endrun(110)} and {@code endrun(111)})
     */
    public static OutputSchedule create(Parameters params, Timeline timeline)
            throws ParameterException, IOException {
        List<String> warnings = new ArrayList<>();
        int[] all;
        if (params.getInt(Param.OutputListOn) != 0) {
            double[] times = OutputList.read(Path.of(params.getString(Param.OutputListFilename)));
            all = fromList(times, timeline, warnings);
        } else {
            all = fromSpacing(params.getDouble(Param.TimeOfFirstSnapshot),
                    params.getDouble(Param.TimeBetSnapshot), timeline);
        }
        return new OutputSchedule(all, warnings);
    }

    private static int[] fromList(double[] times, Timeline timeline, List<String> warnings) {
        int[] all = new int[times.length];
        int n = 0;
        for (double time : times) {
            if (time >= timeline.timeBegin() && time <= timeline.timeMax()) {
                all[n++] = toInteger(time, timeline);
            } else {
                warnings.add(String.format(Locale.ROOT,
                        "output time %g in the output list is outside [TimeBegin, TimeMax] = [%g, %g]"
                                + " and is discarded",
                        time, timeline.timeBegin(), timeline.timeMax()));
            }
        }
        return sortedUnique(all, n);
    }

    private static int[] fromSpacing(double first, double bet, Timeline timeline)
            throws ParameterException {
        boolean comoving = timeline.comoving();
        if (comoving ? bet <= 1.0 : bet <= 0.0) {
            throw new ParameterException(String.format(Locale.ROOT,
                    "TimeBetSnapshot > %s required for your simulation (Gadget-2 endrun 13123)",
                    comoving ? "1.0" : "0.0"));
        }
        double time = first;
        int iter = 0;
        while (time < timeline.timeBegin()) {
            time = comoving ? time * bet : time + bet;
            if (++iter > MAX_ITER) {
                throw new IllegalStateException("Can't determine next output time (Gadget-2 endrun 110)");
            }
        }
        int[] all = new int[16];
        int n = 0;
        while (time <= timeline.timeMax()) {
            if (n == all.length) {
                all = Arrays.copyOf(all, 2 * n);
            }
            all[n++] = toInteger(time, timeline);
            time = comoving ? time * bet : time + bet;
            if (++iter > MAX_ITER) {
                throw new IllegalStateException("Can't determine next output time (Gadget-2 endrun 111)");
            }
        }
        return sortedUnique(all, n);
    }

    /** The integer time of {@code time}, with C's truncating conversion. */
    private static int toInteger(double time, Timeline timeline) {
        return timeline.comoving()
                ? (int) (Math.log(time / timeline.timeBegin()) / timeline.timebaseInterval())
                : (int) ((time - timeline.timeBegin()) / timeline.timebaseInterval());
    }

    private static int[] sortedUnique(int[] a, int n) {
        int[] s = Arrays.copyOf(a, n);
        Arrays.sort(s);
        int m = 0;
        for (int i = 0; i < n; i++) {
            if (m == 0 || s[i] != s[m - 1]) {
                s[m++] = s[i];
            }
        }
        return Arrays.copyOf(s, m);
    }

    /**
     * {@code find_next_outputtime(tiMin)}: the first output time {@code >= tiMin}, or {@code -1}
     * if there is none (C returns {@code 2*TIMEBASE} and prints "There is no valid time for a
     * further snapshot file"; the caller may print that).
     */
    public int next(int tiMin) {
        int k = Arrays.binarySearch(ti, tiMin);
        if (k < 0) {
            k = -k - 1;
        }
        return k < ti.length ? ti[k] : -1;
    }

    /** All output times, ascending and without duplicates. */
    public List<Integer> all() {
        List<Integer> list = new ArrayList<>(ti.length);
        for (int t : ti) {
            list.add(t);
        }
        return Collections.unmodifiableList(list);
    }

    /** Messages about discarded output-list entries, for the caller to print. */
    public List<String> warnings() {
        return warnings;
    }
}
