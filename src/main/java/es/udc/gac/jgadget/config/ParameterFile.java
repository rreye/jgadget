// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from Gadget-2 (begrun.c, read_parameter_file), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.config;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Parser for Gadget-2 parameter files.
 *
 * <p>Same rules as Gadget-2: each line is split on white space; lines with
 * fewer than two tokens, or whose first token starts with {@code %}, are
 * ignored; the first token is the tag, the second its value, and anything
 * after it is a comment. Every tag must appear exactly once. Unlike the old
 * JGadget port, no {@code EOF} line is needed.
 */
public final class ParameterFile {

    private ParameterFile() {
    }

    /**
     * Parses a parameter file.
     *
     * @throws ParameterException listing every problem found (unknown,
     *     duplicate or missing tags), or if the file does not exist
     */
    public static Parameters parse(Path file) throws ParameterException, IOException {
        String text;
        try {
            text = Files.readString(file);
        } catch (NoSuchFileException e) {
            throw new ParameterException(notFoundMessage(file));
        }
        return parse(text, file.toString());
    }

    /** The message for a parameter file that does not exist (C: "Parameter file %s not found."). */
    public static String notFoundMessage(Path file) {
        return "Parameter file " + file + " not found.";
    }

    /**
     * Parses the text of a parameter file, as read from the file named {@code fileName} (used in the error
     * messages only, so that every rank of a parallel run can parse the text broadcast by rank 0 and fail with
     * the same messages as {@link #parse(Path)}). Lines are split as {@link Files#readAllLines} does.
     *
     * @throws ParameterException listing every problem found (unknown, duplicate or missing tags)
     */
    public static Parameters parse(String text, String fileName) throws ParameterException {
        String file = fileName;
        List<String> lines = text.lines().toList();
        Map<Param, String> values = new LinkedHashMap<>();
        Set<Param> seen = EnumSet.noneOf(Param.class);
        List<String> errors = new ArrayList<>();
        for (String line : lines) {
            String[] tok = line.trim().split("\\s+");
            if (tok.length < 2 || tok[0].startsWith("%")) {
                continue;
            }
            Param p = lookup(tok[0]);
            if (p == null || !seen.add(p)) {
                errors.add("Error in file " + file + ":   Tag '" + tok[0]
                        + "' not allowed or multiple defined.");
                continue;
            }
            if (p.type() == ParamType.INT && !Parameters.fitsInt(tok[1])) {
                errors.add("Error in file " + file + ":   Value '" + tok[1] + "' of tag '"
                        + tok[0] + "' is out of range for an integer.");
            }
            values.put(p, tok[1]);
        }
        for (Param p : Param.values()) {
            if (!seen.contains(p)) {
                errors.add("Error. I miss a value for tag '" + p.name() + "' in parameter file '"
                        + file + "'.");
            }
        }
        if (!errors.isEmpty()) {
            throw new ParameterException(String.join("\n", errors));
        }
        return new Parameters(values);
    }

    private static Param lookup(String tag) {
        try {
            return Param.valueOf(tag);
        } catch (IllegalArgumentException e) {
            return null;
        }
    }
}
