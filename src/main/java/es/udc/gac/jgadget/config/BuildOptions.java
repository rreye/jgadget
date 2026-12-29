// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.config;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Set;
import java.util.StringJoiner;

/**
 * The Gadget-2 compile-time options supported by jgadget, chosen at run
 * time from a gadget4-style {@code Config.sh} file: one option per line
 * ({@code PERIODIC}, {@code PMGRID=128}), {@code #} starts a comment. {@code PMGRID} must be a power of 2
 * of at least 8 (the isolated PM mesh of {@code 2 * PMGRID} cells needs more than 10 per dimension), and
 * {@code ENLARGEREGION=<x>} needs {@code x > 0}.
 *
 * <p>{@code PEANOHILBERT}, {@code WALLCLOCK}, {@code SYNCHRONIZATION},
 * {@code DOUBLEPRECISION} and {@code DOUBLEPRECISION_FFTW} are accepted and
 * have no effect: jgadget always behaves as if they were set.
 * {@code COMPUTE_POTENTIAL_ENERGY} computes the potential of all particles
 * with the tree whenever the energy statistics are written, so that
 * {@code energy.txt} contains the potential energy.
 */
public final class BuildOptions {

    private static final Set<String> ALWAYS_ON = Set.of(
            "PEANOHILBERT", "WALLCLOCK", "SYNCHRONIZATION", "DOUBLEPRECISION", "DOUBLEPRECISION_FFTW");
    private static final List<String> SUPPORTED = List.of(
            "PERIODIC", "PMGRID=<n>", "ENLARGEREGION=<x>", "UNEQUALSOFTENINGS", "PEANOHILBERT", "WALLCLOCK",
            "SYNCHRONIZATION", "DOUBLEPRECISION", "DOUBLEPRECISION_FFTW", "COMPUTE_POTENTIAL_ENERGY");

    private final boolean periodic;
    private final int pmGrid;
    private final double enlargeRegion;
    private final boolean unequalSoftenings;
    private final boolean computePotentialEnergy;

    private BuildOptions(boolean periodic, int pmGrid, double enlargeRegion, boolean unequalSoftenings,
            boolean computePotentialEnergy) {
        this.periodic = periodic;
        this.pmGrid = pmGrid;
        this.enlargeRegion = enlargeRegion;
        this.unequalSoftenings = unequalSoftenings;
        this.computePotentialEnergy = computePotentialEnergy;
    }

    /** No options: non-periodic, tree-only gravity, equal softenings. */
    public static BuildOptions none() {
        return new BuildOptions(false, 0, 0.0, false, false);
    }

    public static BuildOptions parse(Path configFile) throws ParameterException, IOException {
        return parse(Files.readString(configFile), configFile.toString());
    }

    /**
     * Parses the text of a configuration file read from {@code configFile} (the name is used in the error
     * messages only). Lines are split as {@link Files#readAllLines} does.
     */
    public static BuildOptions parse(String text, String configFile) throws ParameterException {
        boolean periodic = false;
        boolean unequal = false;
        boolean potentialEnergy = false;
        int pmGrid = 0;
        double enlargeRegion = 0.0;
        for (String line : text.lines().toList()) {
            int hash = line.indexOf('#');
            String opt = (hash >= 0 ? line.substring(0, hash) : line).trim();
            if (opt.isEmpty()) {
                continue;
            }
            if (opt.equals("PERIODIC")) {
                periodic = true;
            } else if (opt.equals("UNEQUALSOFTENINGS")) {
                unequal = true;
            } else if (opt.equals("COMPUTE_POTENTIAL_ENERGY")) {
                potentialEnergy = true;
            } else if (opt.startsWith("PMGRID")) {
                pmGrid = parsePmGrid(opt, configFile);
            } else if (opt.startsWith("ENLARGEREGION")) {
                enlargeRegion = parseEnlargeRegion(opt, configFile);
            } else if (!ALWAYS_ON.contains(opt)) {
                throw new ParameterException("Unsupported option '" + opt + "' in " + configFile
                        + ". Supported options: " + String.join(", ", SUPPORTED));
            }
        }
        return new BuildOptions(periodic, pmGrid, enlargeRegion, unequal, potentialEnergy);
    }

    private static int parsePmGrid(String opt, String file) throws ParameterException {
        String[] kv = opt.split("=", 2);
        try {
            if (kv.length == 2 && kv[0].trim().equals("PMGRID")) {
                int n = Integer.parseInt(kv[1].trim());
                if (n > 0) {
                    if ((n & (n - 1)) != 0) {
                        throw new ParameterException("Invalid option '" + opt + "' in " + file
                                + ": PMGRID=" + n + " is not a power of 2");
                    }
                    if (n < 8) {
                        throw new ParameterException("Invalid option '" + opt + "' in " + file
                                + ": PMGRID=" + n + " is smaller than 8");
                    }
                    return n;
                }
            }
        } catch (NumberFormatException e) {
            // reported below
        }
        throw new ParameterException("Invalid option '" + opt + "' in " + file
                + ": expected PMGRID=<positive integer>");
    }

    private static double parseEnlargeRegion(String opt, String file) throws ParameterException {
        String[] kv = opt.split("=", 2);
        try {
            if (kv.length == 2 && kv[0].trim().equals("ENLARGEREGION")) {
                double x = Double.parseDouble(kv[1].trim());
                if (x > 0.0 && Double.isFinite(x)) {
                    return x;
                }
            }
        } catch (NumberFormatException e) {
            // reported below
        }
        throw new ParameterException("Invalid option '" + opt + "' in " + file
                + ": expected ENLARGEREGION=<positive number>");
    }

    public boolean periodic() {
        return periodic;
    }

    /** Size of the PM mesh per dimension, or 0 when TreePM is off. */
    public int pmGrid() {
        return pmGrid;
    }

    /**
     * Factor that multiplies the side length of the PM mesh region (Gadget-2 {@code ENLARGEREGION},
     * {@code TotalMeshSize *= ENLARGEREGION} in pm_nonperiodic.c), or 0 when the option is absent and
     * the side length is not multiplied.
     */
    public double enlargeRegion() {
        return enlargeRegion;
    }

    public boolean unequalSoftenings() {
        return unequalSoftenings;
    }

    /** Whether the potential energy is computed for the energy statistics. */
    public boolean computePotentialEnergy() {
        return computePotentialEnergy;
    }

    /**
     * The options that have an effect, in a fixed order and separated by spaces (empty if there are none): equal
     * texts mean equal options. Written to the restart files, so every new option must be added here.
     */
    public String canonical() {
        StringJoiner s = new StringJoiner(" ");
        if (periodic) {
            s.add("PERIODIC");
        }
        if (pmGrid > 0) {
            s.add("PMGRID=" + pmGrid);
        }
        if (enlargeRegion != 0) {
            s.add("ENLARGEREGION=" + enlargeRegion);
        }
        if (unequalSoftenings) {
            s.add("UNEQUALSOFTENINGS");
        }
        if (computePotentialEnergy) {
            s.add("COMPUTE_POTENTIAL_ENERGY");
        }
        return s.toString();
    }

    /**
     * Same checks as Gadget-2 between the options and the parameter file, plus one that Gadget-2 does not make:
     * {@code PERIODIC} needs {@code BoxSize > 0}.
     */
    public void checkConsistency(Parameters p) throws ParameterException {
        int on = p.getInt(Param.PeriodicBoundariesOn);
        if (periodic && on == 0) {
            throw new ParameterException("Code was compiled with periodic boundary conditions switched on.\n"
                    + "You must set `PeriodicBoundariesOn=1', or recompile the code.");
        }
        if (!periodic && on == 1) {
            throw new ParameterException("Code was compiled with periodic boundary conditions switched off.\n"
                    + "You must set `PeriodicBoundariesOn=0', or recompile the code.");
        }
        final double boxSize = p.getDouble(Param.BoxSize);
        if (periodic && !(boxSize > 0)) { // also rejects NaN
            throw new ParameterException("PERIODIC needs a positive BoxSize, got BoxSize=" + boxSize);
        }
    }
}
