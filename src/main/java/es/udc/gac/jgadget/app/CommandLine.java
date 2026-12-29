// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.app;

import java.nio.file.Path;
import java.util.Optional;
import java.util.OptionalInt;

/**
 * Parsed command line: {@code <ParameterFile> [<RestartFlag>] [--config <file>] [--write-initial-snapshot |
 * --dump-step0 <file-prefix>] [--threads <n>]}. The build options of {@code --config} include {@code PMGRID=<n>}
 * (TreePM). {@code PERIODIC} needs {@code PMGRID}; a full run with {@code PERIODIC} also needs gas, and a full run
 * with gas and {@code PMGRID} needs {@code PERIODIC} (see {@link Simulation}). The environment variables
 * {@code JGADGET_DUMP_STEPS} and the development aids {@code JGADGET_STOP_AFTER_STEP} and
 * {@code JGADGET_STOP_FILE_AT_STEP} are read by {@link Main}, not here.
 *
 * <p>{@code RestartFlag} 0, the default, starts from the initial conditions, 1 resumes from the restart files and 2
 * starts a new run from the snapshot {@code InitCondFile}. {@link Main} rejects any other value, 1 with
 * {@code --write-initial-snapshot} or {@code --dump-step0}, and 2 with {@code --write-initial-snapshot}.
 */
public final class CommandLine {

    public static final String USAGE = "Call with <ParameterFile> [<RestartFlag>] [--config <file>]"
            + " [--write-initial-snapshot | --dump-step0 <file-prefix>] [--threads <n>]";

    private final Path parameterFile;
    private final int restartFlag;
    private final Optional<Path> configFile;
    private final boolean writeInitialSnapshot;
    private final Optional<Path> dumpStep0;
    private final OptionalInt threads;

    private CommandLine(Path parameterFile, int restartFlag, Optional<Path> configFile, boolean writeInitialSnapshot,
            Optional<Path> dumpStep0, OptionalInt threads) {
        this.parameterFile = parameterFile;
        this.restartFlag = restartFlag;
        this.configFile = configFile;
        this.writeInitialSnapshot = writeInitialSnapshot;
        this.dumpStep0 = dumpStep0;
        this.threads = threads;
    }

    /** @throws IllegalArgumentException with the usage text when the arguments are not valid */
    public static CommandLine parse(String[] args) {
        Path param = null;
        Integer restart = null;
        Path config = null;
        boolean write = false;
        Path dump = null;
        Integer threads = null;
        for (int i = 0; i < args.length; i++) {
            String a = args[i];
            if (a.equals("--config")) {
                if (i + 1 >= args.length || config != null) {
                    throw new IllegalArgumentException(USAGE);
                }
                config = Path.of(args[++i]);
            } else if (a.equals("--threads")) {
                if (i + 1 >= args.length || threads != null) {
                    throw new IllegalArgumentException(USAGE);
                }
                threads = parsePositive(args[++i]);
            } else if (a.equals("--write-initial-snapshot")) {
                write = true;
            } else if (a.equals("--dump-step0")) {
                if (i + 1 >= args.length || dump != null) {
                    throw new IllegalArgumentException(USAGE);
                }
                dump = Path.of(args[++i]);
            } else if (a.startsWith("--")) {
                throw new IllegalArgumentException(USAGE);
            } else if (param == null) {
                param = Path.of(a);
            } else if (restart == null) {
                try {
                    restart = Integer.parseInt(a);
                } catch (NumberFormatException e) {
                    throw new IllegalArgumentException(USAGE);
                }
            } else {
                throw new IllegalArgumentException(USAGE);
            }
        }
        if (param == null || (write && dump != null)) {
            throw new IllegalArgumentException(USAGE);
        }
        return new CommandLine(param, restart == null ? 0 : restart, Optional.ofNullable(config), write,
                Optional.ofNullable(dump), threads == null ? OptionalInt.empty() : OptionalInt.of(threads));
    }

    private static int parsePositive(String s) {
        try {
            int n = Integer.parseInt(s);
            if (n >= 1) {
                return n;
            }
        } catch (NumberFormatException e) {
            // reported below
        }
        throw new IllegalArgumentException(USAGE);
    }

    /** Whether {@code args} ask for {@code --threads}, without parsing the rest (used before choosing a backend). */
    static boolean hasThreadsOption(String[] args) {
        for (String a : args) {
            if (a.equals("--threads")) {
                return true;
            }
        }
        return false;
    }

    public Path parameterFile() {
        return parameterFile;
    }

    public int restartFlag() {
        return restartFlag;
    }

    public Optional<Path> configFile() {
        return configFile;
    }

    /**
     * {@code --write-initial-snapshot}: write the initial conditions as snapshot 000 and stop
     * without running the simulation (to check that the files are read and written correctly).
     */
    public boolean writeInitialSnapshot() {
        return writeInitialSnapshot;
    }

    /**
     * {@code --dump-step0 <file-prefix>} (a development aid): run step 0 up to its first force computation,
     * write the {@code GDUMP1} dump of every rank to {@code <file-prefix>.<rank>} (with gas also the {@code GDUMP2}
     * dumps {@code gdump2_init.<rank>} and {@code gdump2_0.<rank>} in the directory of the prefix) and stop. Excludes
     * {@code --write-initial-snapshot}.
     */
    public Optional<Path> dumpStep0() {
        return dumpStep0;
    }

    /**
     * {@code --threads N} ({@code N >= 1}): run {@code N} ranks as threads of this process
     * ({@link es.udc.gac.jgadget.comm.ThreadCommunicator}). A development aid, not for benchmarks.
     */
    public OptionalInt threads() {
        return threads;
    }
}
