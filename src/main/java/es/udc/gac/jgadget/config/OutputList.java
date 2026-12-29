// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from Gadget-2 (begrun.c, read_outputlist), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.config;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;

/** Reader for the list of output times used when {@code OutputListOn} is 1. */
public final class OutputList {

    /** Maximum number of output times ({@code MAXLEN_OUTPUTLIST} in Gadget-2). */
    public static final int MAX_LENGTH = 500;

    private OutputList() {
    }

    /**
     * Reads white-space separated times, stopping at the first token that is
     * not a number (like Gadget-2's {@code fscanf} loop). Unlike Gadget-2,
     * which silently ignores entries beyond the maximum, a longer list is an
     * error.
     */
    public static double[] read(Path file) throws ParameterException, IOException {
        String text;
        try {
            text = Files.readString(file);
        } catch (NoSuchFileException e) {
            throw new ParameterException("can't read output list in file '" + file + "'");
        }
        String[] tok = text.trim().isEmpty() ? new String[0] : text.trim().split("\\s+");
        double[] times = new double[Math.min(tok.length, MAX_LENGTH + 1)];
        int n = 0;
        for (String t : tok) {
            double v;
            try {
                v = Double.parseDouble(t);
            } catch (NumberFormatException e) {
                break;
            }
            if (n == MAX_LENGTH) {
                throw new ParameterException("output list '" + file + "' has more than "
                        + MAX_LENGTH + " entries");
            }
            times[n++] = v;
        }
        return java.util.Arrays.copyOf(times, n);
    }
}
