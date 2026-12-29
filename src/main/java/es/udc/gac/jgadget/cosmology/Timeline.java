// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (init.c, run.c, begrun.c, restart.c), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.cosmology;

import static es.udc.gac.jgadget.units.PhysicalConstants.TIMEBASE;

import es.udc.gac.jgadget.config.ParameterException;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;

/** Mapping of the integer timeline [0, TIMEBASE] onto the simulated time (or ln a) span. */
public record Timeline(boolean comoving, double timeBegin, double timeMax, double timebaseInterval) {

    public static Timeline create(boolean comoving, double timeBegin, double timeMax) {
        double interval = comoving
                ? (Math.log(timeMax) - Math.log(timeBegin)) / TIMEBASE
                : (timeMax - timeBegin) / TIMEBASE;
        return new Timeline(comoving, timeBegin, timeMax, interval);
    }

    /**
     * Writes the timeline. {@code timebaseInterval} is saved because it need not be that of {@link #create}: extending
     * {@code TimeMax} changes it by powers of two.
     */
    public void writeState(DataOutput out) throws IOException {
        out.writeBoolean(comoving);
        out.writeDouble(timeBegin);
        out.writeDouble(timeMax);
        out.writeDouble(timebaseInterval);
    }

    /** Reads what {@link #writeState} wrote. */
    public static Timeline readState(DataInput in) throws IOException {
        return new Timeline(in.readBoolean(), in.readDouble(), in.readDouble(), in.readDouble());
    }

    /**
     * The result of {@link #readjust}.
     *
     * @param tickDivisor the power of two by which every integer time of the old timeline must be divided, truncating
     */
    public record Readjusted(Timeline timeline, long tickDivisor) {
    }

    /**
     * The timeline that ends at {@code newTimeMax} ({@code readjust_timebase}): the interval is doubled until the new
     * end fits in {@code TIMEBASE}, so the new end is in general not at {@code TIMEBASE} but before it.
     *
     * @throws ParameterException if {@code newTimeMax} is smaller than {@code timeMax} (C: {@code endrun(556)})
     */
    public Readjusted readjust(double newTimeMax) throws ParameterException {
        if (newTimeMax < timeMax) {
            throw new ParameterException("It is not allowed to reduce TimeMax: it is " + newTimeMax
                    + " in the parameter file and " + timeMax + " in the restart file");
        }
        double interval = timebaseInterval;
        long tiEnd = (long) (comoving
                ? Math.log(newTimeMax / timeBegin) / interval
                : (newTimeMax - timeBegin) / interval);
        long divisor = 1;
        while (tiEnd > TIMEBASE) {
            interval *= 2.0;
            tiEnd /= 2;
            divisor *= 2;
        }
        return new Readjusted(new Timeline(comoving, timeBegin, newTimeMax, interval), divisor);
    }

    /** Physical time (or expansion factor if comoving) at integer time {@code ti}. */
    public double time(int ti) {
        return comoving
                ? timeBegin * Math.exp(ti * timebaseInterval)
                : timeBegin + ti * timebaseInterval;
    }
}
