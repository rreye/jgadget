// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from Gadget-2 (begrun.c, read_parameter_file), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.config;

import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;
import java.math.BigDecimal;
import java.math.MathContext;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * The values of a parsed parameter file. Immutable.
 *
 * <p>Numeric values follow C's {@code atof}/{@code atoi}: the longest valid
 * numeric prefix of the token is used ({@code "1.0"} as an integer is 1).
 * {@code OutputDir} always ends with {@code '/'}, as in Gadget-2.
 */
public final class Parameters {

    private static final Pattern REAL_PREFIX =
            Pattern.compile("^[+-]?(\\d+\\.?\\d*|\\.\\d+)([eE][+-]?\\d+)?");
    private static final Pattern INT_PREFIX = Pattern.compile("^[+-]?\\d+");

    /** Values as typed in the file, in parameter-file order (what C writes back). */
    private final Map<Param, String> typed;
    /** Same as {@link #typed} but with the trailing slash appended to OutputDir. */
    private final Map<Param, String> raw;

    Parameters(Map<Param, String> values) {
        this.typed = Collections.unmodifiableMap(new LinkedHashMap<>(values));
        Map<Param, String> copy = new LinkedHashMap<>(values);
        String dir = copy.get(Param.OutputDir);
        if (dir != null && !dir.isEmpty() && !dir.endsWith("/")) {
            copy.put(Param.OutputDir, dir + "/");
        }
        this.raw = Collections.unmodifiableMap(copy);
    }

    public String getString(Param p) {
        check(p, ParamType.STRING);
        return raw.get(p);
    }

    public double getDouble(Param p) {
        check(p, ParamType.REAL);
        return atof(raw.get(p));
    }

    /** The value of any parameter as typed in the file: no slash is appended to {@code OutputDir}. */
    public String typed(Param p) {
        return typed.get(p);
    }

    /** Side of the periodic box ({@code BoxSize}), or 0 unless {@code PeriodicBoundariesOn} is 1. */
    public double periodicBox() {
        return getInt(Param.PeriodicBoundariesOn) == 1 ? getDouble(Param.BoxSize) : 0;
    }

    public int getInt(Param p) {
        check(p, ParamType.INT);
        return atoi(raw.get(p));
    }

    /** {@code OutputDir} as a path (without the trailing slash): the directory to create. */
    public Path outputDir() {
        return Path.of(getString(Param.OutputDir));
    }

    /**
     * The output file {@code name}: {@code OutputDir + name} by string concatenation, as C's
     * {@code sprintf("%s%s", All.OutputDir, name)} (OutputDir ends with '/' unless it is empty).
     */
    public Path outputFile(String name) {
        return Path.of(getString(Param.OutputDir) + name);
    }

    /** Equal when both hold the same values as typed, in the same order. */
    @Override
    public boolean equals(Object o) {
        return o instanceof Parameters other && List.copyOf(typed.entrySet()).equals(List.copyOf(other.typed.entrySet()));
    }

    @Override
    public int hashCode() {
        return typed.hashCode();
    }

    /** Returns a copy with one value replaced (for scripts and tests). */
    public Parameters withOverride(Param p, String value) {
        Map<Param, String> copy = new LinkedHashMap<>(typed);
        copy.put(p, value);
        return new Parameters(copy);
    }

    /** Writes the values as typed, in order: the text, so that nothing is rounded. */
    public void writeState(DataOutput out) throws IOException {
        out.writeInt(typed.size());
        for (Map.Entry<Param, String> e : typed.entrySet()) {
            out.writeUTF(e.getKey().name());
            out.writeUTF(e.getValue());
        }
    }

    /** Reads what {@link #writeState} wrote. */
    public static Parameters readState(DataInput in) throws IOException {
        int n = in.readInt();
        Map<Param, String> values = new LinkedHashMap<>();
        for (int i = 0; i < n; i++) {
            String name = in.readUTF();
            try {
                values.put(Param.valueOf(name), in.readUTF());
            } catch (IllegalArgumentException e) {
                throw new IOException("unknown parameter " + name + " in the restart file", e);
            }
        }
        return new Parameters(values);
    }

    /**
     * Checks the run-time constraints Gadget-2 applies after reading the file.
     *
     * @param nTask number of MPI processes
     */
    public void validate(int nTask) throws ParameterException {
        List<String> errors = new ArrayList<>();
        int nWrite = getInt(Param.NumFilesWrittenInParallel);
        if (nWrite < 1) {
            errors.add("NumFilesWrittenInParallel MUST be at least 1");
        }
        if (nWrite > nTask) {
            errors.add("NumFilesWrittenInParallel MUST be smaller than number of processors");
        }
        if (getInt(Param.TypeOfTimestepCriterion) >= 1) {
            errors.add("The specified timestep criterion is not valid");
        }
        if (!errors.isEmpty()) {
            throw new ParameterException(String.join("\n", errors));
        }
    }

    /**
     * Writes the values as Gadget-2's {@code parameters-usedvalues}: one
     * {@code "%-35s<value>"} line per tag, in parameter-file order, reals
     * printed with C's {@code %g}.
     */
    public void writeUsedValues(Path file) throws IOException {
        List<String> lines = new ArrayList<>();
        for (Map.Entry<Param, String> e : typed.entrySet()) {
            Param p = e.getKey();
            String v;
            switch (p.type()) {
                case REAL -> v = formatG(atof(e.getValue()));
                case INT -> v = Integer.toString(atoi(e.getValue()));
                default -> v = e.getValue();
            }
            lines.add(String.format(Locale.ROOT, "%-35s%s", p.name(), v));
        }
        Files.write(file, lines);
    }

    /** Formats a double like C's {@code printf("%g")}. */
    public static String formatG(double x) {
        if (x == 0) {
            return "0";
        }
        if (Double.isNaN(x) || Double.isInfinite(x)) {
            return Double.toString(x).toLowerCase(Locale.ROOT);
        }
        final int precision = 6;
        BigDecimal rounded = new BigDecimal(x).round(new MathContext(precision));
        int exp = rounded.precision() - rounded.scale() - 1;
        String s;
        if (exp < -4 || exp >= precision) {
            s = String.format(Locale.ROOT, "%." + (precision - 1) + "e", x);
            int e = s.indexOf('e');
            String mant = stripZeros(s.substring(0, e));
            String ex = s.substring(e + 1);
            char sign = ex.charAt(0);
            String digits = ex.substring(1).replaceFirst("^0+(?=\\d\\d)", "");
            if (digits.length() < 2) {
                digits = "0" + digits;
            }
            s = mant + "e" + sign + digits;
        } else {
            s = stripZeros(String.format(Locale.ROOT, "%." + (precision - 1 - exp) + "f", x));
        }
        return s;
    }

    private static String stripZeros(String s) {
        if (s.indexOf('.') < 0) {
            return s;
        }
        s = s.replaceFirst("0+$", "");
        return s.endsWith(".") ? s.substring(0, s.length() - 1) : s;
    }

    static double atof(String s) {
        Matcher m = REAL_PREFIX.matcher(s);
        return m.find() ? Double.parseDouble(m.group()) : 0.0;
    }

    /** Returns true if the integer prefix of {@code s} fits in an {@code int}. */
    static boolean fitsInt(String s) {
        Matcher m = INT_PREFIX.matcher(s);
        if (!m.find()) {
            return true;
        }
        try {
            Integer.parseInt(m.group());
            return true;
        } catch (NumberFormatException e) {
            return false;
        }
    }

    /** C's {@code atoi}, except that leading white space is not skipped: the integer prefix of {@code s}, or 0. */
    public static int atoi(String s) {
        Matcher m = INT_PREFIX.matcher(s);
        return m.find() ? Integer.parseInt(m.group()) : 0;
    }

    private static void check(Param p, ParamType expected) {
        if (p.type() != expected) {
            throw new IllegalArgumentException(p + " is of type " + p.type() + ", not " + expected);
        }
    }
}
