// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (begrun.c: open_outputfiles; run.c: every_timestep_stuff, energy_statistics;
// gravtree.c: gravity_tree; restart.c), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.app;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.comm.ReduceOp;
import es.udc.gac.jgadget.comm.SerialCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterException;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.gravity.GravitySolver;
import es.udc.gac.jgadget.timing.CpuTimers;
import java.io.Closeable;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;
import java.io.Writer;
import java.math.BigDecimal;
import java.math.RoundingMode;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

/**
 * The log files of Gadget-2, written by the root task: {@code info.txt}, {@code cpu.txt},
 * {@code energy.txt} and {@code timings.txt}, with the formats of the C code. The files are
 * named {@code OutputDir + InfoFile} and so on. A run from initial conditions truncates them
 * when it opens them; a resumed one and one that starts from a snapshot append to them. Every
 * record is flushed, as C does.
 *
 * <p>Parallel runs: every rank opens a {@code RunLogs} and calls every hook, but only rank 0
 * creates and writes the files; the other ranks never touch the disk. {@link #gravityPass} is
 * collective (it gathers the per-rank diagnostics of the pass to rank 0, as gravtree.c does), so
 * every rank must call it for every pass. A failure to write a record happens on rank 0 alone and
 * is raised as a {@link RankLocalException} (with more than one rank), which aborts the run.
 */
public final class RunLogs implements SimulationListener, Closeable {

    private final Communicator c;
    private final int nTask;
    private final boolean comoving;
    private final CpuTimers timers;
    /** The files, {@code null} on every rank but 0. */
    private final Writer info;
    private final Writer cpu;
    private final Writer energy;
    private final Writer timings;
    /** {@code All.TotNumOfForces}, kept on rank 0. */
    private long totNumOfForces;

    // gravityPass buffers, allocated once and sized on every rank
    private final double[] doubleIn = new double[3];
    private final double[] doubleAll;
    private final int[] intIn = new int[2];
    private final int[] intAll;
    private final int[] exportIn = new int[1];
    private final int[] exportSum = new int[1];
    private final double[] imbalanceIn = new double[1];
    private final double[] imbalanceSum = new double[1];

    private RunLogs(Communicator c, boolean comoving, CpuTimers timers, Writer info, Writer cpu, Writer energy,
            Writer timings) {
        this.c = c;
        this.nTask = c.size();
        this.comoving = comoving;
        this.timers = timers;
        this.info = info;
        this.cpu = cpu;
        this.energy = energy;
        this.timings = timings;
        this.doubleAll = new double[3 * nTask];
        this.intAll = new int[2 * nTask];
    }

    /**
     * Creates or truncates the four log files ({@code open_outputfiles} with
     * {@code RestartFlag 0}) of a single-process run. The output directory must exist.
     *
     * @param timers the counters written to {@code cpu.txt}, read at every step
     */
    public static RunLogs open(Parameters params, CpuTimers timers) throws IOException {
        try {
            return open(new SerialCommunicator(), params, timers, false);
        } catch (ParameterException e) {
            throw new IllegalStateException(e); // never: creating the files throws no ParameterException
        }
    }

    /**
     * Opens the logs of rank {@code c.rank()}: rank 0 opens the four log files
     * ({@code open_outputfiles}), creating them if needed, the other ranks open nothing. Collective:
     * the outcome is broadcast, so a failure on rank 0 is raised on every rank. The output directory
     * must exist.
     *
     * @param timers this rank's counters; rank 0 writes them to {@code cpu.txt} at every step and adds
     *     the tree-walk, communication and imbalance times of every gravity pass to them
     * @param append whether to keep what the files hold ({@code RestartFlag} 1 and 2) or to truncate them
     *     ({@code RestartFlag 0})
     */
    public static RunLogs open(Communicator c, Parameters params, CpuTimers timers, boolean append)
            throws IOException, ParameterException {
        boolean comoving = params.getInt(Param.ComovingIntegrationOn) != 0;
        Writer[] files = new Writer[4];
        RootIo.onRoot(c, () -> {
            String dir = params.getString(Param.OutputDir);
            try {
                files[0] = create(dir + params.getString(Param.CpuFile), append);
                files[1] = create(dir + params.getString(Param.InfoFile), append);
                files[2] = create(dir + params.getString(Param.EnergyFile), append);
                files[3] = create(dir + params.getString(Param.TimingsFile), append);
            } catch (IOException e) {
                for (Writer w : files) {
                    closeQuietly(w, e);
                }
                throw e;
            }
        });
        return new RunLogs(c, comoving, timers, files[1], files[0], files[2], files[3]);
    }

    private static Writer create(String file, boolean append) throws IOException {
        return Files.newBufferedWriter(Path.of(file), StandardCharsets.US_ASCII, StandardOpenOption.CREATE,
                append ? StandardOpenOption.APPEND : StandardOpenOption.TRUNCATE_EXISTING, StandardOpenOption.WRITE);
    }

    private static void closeQuietly(Writer w, IOException primary) {
        if (w != null) {
            try {
                w.close();
            } catch (IOException e) {
                primary.addSuppressed(e);
            }
        }
    }

    /** {@code every_timestep_stuff}: the step line of {@code info.txt} and {@code cpu.txt} (rank 0). */
    @Override
    public void stepBegin(int step, double time, double timeStep) throws IOException {
        if (c.rank() == 0) {
            write(info, infoLine(step, time, timeStep, comoving));
            write(cpu, cpuLines(step, time, nTask, timers));
        }
    }

    /** {@code energy_statistics}: one line of {@code energy.txt} (rank 0; the state is global). */
    @Override
    public void energyStatistics(double time, Statistics.SystemState state) throws IOException {
        if (c.rank() == 0) {
            write(energy, energyLine(time, state));
        }
    }

    /**
     * The end of {@code gravity_tree} (gravtree.c:372-438): gathers the walk and communication
     * times, the particle and node counts and the interactions of every rank and reduces the exports
     * and the imbalance times to rank 0, which writes one record of {@code timings.txt} and adds
     * {@code sumt/NTask}, {@code sumcomm/NTask} and {@code sumimbalance/NTask} to its TREE_WALK,
     * COMM_SUM and IMBALANCE counters. Collective.
     */
    @Override
    public void gravityPass(int step, double time, double timeStep, GravitySolver.PassStats pass)
            throws IOException {
        doubleIn[0] = pass.interactions();
        doubleIn[1] = pass.walkSeconds();
        doubleIn[2] = pass.commSeconds();
        intIn[0] = pass.numPart();
        intIn[1] = pass.numNodes();
        exportIn[0] = pass.exported();
        imbalanceIn[0] = pass.imbalanceSeconds();
        c.gather(doubleIn, 3, doubleAll, 0);
        c.gather(intIn, 2, intAll, 0);
        c.reduce(exportIn, exportSum, 1, ReduceOp.SUM, 0);
        c.reduce(imbalanceIn, imbalanceSum, 1, ReduceOp.SUM, 0);
        if (c.rank() != 0) {
            return;
        }
        double costtotal = 0;
        double sumcomm = 0;
        double maxt = doubleAll[1];
        double sumt = 0;
        int maxNumPart = 0;
        long totNumPart = 0;
        int maxNumNodes = 0;
        for (int r = 0; r < nTask; r++) {
            costtotal += doubleAll[3 * r];
            sumcomm += doubleAll[3 * r + 2];
            maxt = Math.max(maxt, doubleAll[3 * r + 1]);
            sumt += doubleAll[3 * r + 1];
            maxNumPart = Math.max(maxNumPart, intAll[2 * r]);
            totNumPart += intAll[2 * r];
            maxNumNodes = Math.max(maxNumNodes, intAll[2 * r + 1]);
        }
        totNumOfForces += pass.activeCount();
        PassTotals totals = new PassTotals(pass.activeCount(), exportSum[0], pass.iterations(), maxt, sumt,
                doubleAll[1], costtotal, maxNumPart, totNumPart, maxNumNodes, pass.nodeCapacity(), nTask);
        write(timings, timingsBlock(step, time, timeStep, totals, totNumOfForces));
        timers.add(CpuTimers.Category.TREE_WALK, sumt / nTask);
        timers.add(CpuTimers.Category.IMBALANCE, imbalanceSum[0] / nTask);
        timers.add(CpuTimers.Category.COMM_SUM, sumcomm / nTask);
    }

    /** Writes {@code All.TotNumOfForces} of this rank: the logs' own part of a restart file. Local. */
    public void writeState(DataOutput out) throws IOException {
        out.writeLong(totNumOfForces);
    }

    /** Reads what {@link #writeState} wrote, for {@link #restore}: the logs are opened after reading the files. */
    public static long readState(DataInput in) throws IOException {
        return in.readLong();
    }

    /**
     * Sets the forces counted before this run, to be called before the first step: the saved total for a resumed run,
     * 0 for any other.
     */
    public void restore(long savedTotNumOfForces) {
        totNumOfForces = savedTotNumOfForces;
    }

    /** Writes and flushes a record on rank 0; a failure is rank-local with more than one rank. */
    private void write(Writer w, String text) throws IOException {
        try {
            w.write(text);
            w.flush();
        } catch (IOException e) {
            if (nTask > 1) {
                throw new RankLocalException("task 0 could not write a log file: " + e);
            }
            throw e;
        }
    }

    @Override
    public void close() throws IOException {
        IOException first = null;
        for (Writer w : new Writer[] {cpu, info, energy, timings}) {
            if (w == null) {
                continue;
            }
            try {
                w.close();
            } catch (IOException e) {
                if (first == null) {
                    first = e;
                } else {
                    first.addSuppressed(e);
                }
            }
        }
        if (first != null) {
            throw first;
        }
    }

    /** The {@code info.txt} record of a step, with its leading empty line. */
    static String infoLine(int step, double time, double timeStep, boolean comoving) {
        if (comoving) {
            double z = 1.0 / time - 1;
            return "\nBegin Step " + step + ", Time: " + g(time) + ", Redshift: " + g(z) + ", Systemstep: "
                    + g(timeStep) + ", Dloga: " + g(Math.log(time) - Math.log(time - timeStep)) + "\n";
        }
        return "\nBegin Step " + step + ", Time: " + g(time) + ", Systemstep: " + g(timeStep) + "\n";
    }

    /** The {@code cpu.txt} record of a step: the header and the 18 counters ({@code %10.2f}). */
    static String cpuLines(int step, double time, int nTask, CpuTimers timers) {
        StringBuilder sb = new StringBuilder(200);
        sb.append("Step ").append(step).append(", Time: ").append(g(time)).append(", CPUs: ").append(nTask)
                .append('\n');
        CpuTimers.Category[] categories = CpuTimers.Category.values();
        for (int k = 0; k < categories.length; k++) {
            if (k > 0) {
                sb.append(' ');
            }
            String v = fixed2(timers.get(categories[k]));
            for (int pad = v.length(); pad < 10; pad++) {
                sb.append(' ');
            }
            sb.append(v);
        }
        return sb.append('\n').toString();
    }

    /** The {@code energy.txt} line: 28 columns {@code %g}, in the order of {@code energy_statistics}. */
    static String energyLine(double time, Statistics.SystemState s) {
        StringBuilder sb = new StringBuilder(300);
        sb.append(g(time)).append(' ').append(g(s.energyInt())).append(' ').append(g(s.energyPot())).append(' ')
                .append(g(s.energyKin()));
        for (int t = 0; t < 6; t++) {
            sb.append(' ').append(g(s.energyIntComp()[t])).append(' ').append(g(s.energyPotComp()[t]))
                    .append(' ').append(g(s.energyKinComp()[t]));
        }
        for (int t = 0; t < 6; t++) {
            sb.append(' ').append(g(s.massComp()[t]));
        }
        return sb.append('\n').toString();
    }

    /**
     * The values of one gravity pass over all the ranks, as rank 0 of {@code gravity_tree} has them
     * after the gather and the reductions.
     *
     * @param nTotal forces computed over all ranks ({@code ntot})
     * @param nExport exports summed over the ranks ({@code nexport})
     * @param iterations export rounds ({@code iter})
     * @param maxWalkSeconds the largest walk time ({@code maxt})
     * @param sumWalkSeconds the walk times summed over the ranks ({@code sumt})
     * @param walkSeconds0 rank 0's walk time ({@code PE0})
     * @param interactions the interactions summed over the ranks ({@code costtotal})
     * @param maxNumPart the particles of the most loaded rank
     * @param totNumPart the particles over all ranks ({@code All.TotNumPart})
     * @param maxNumNodes the nodes of the largest local tree ({@code maxnumnodes})
     * @param nodeCapacity {@code TreeAllocFactor * MaxPart}
     * @param nTask {@code NTask}
     */
    record PassTotals(long nTotal, long nExport, int iterations, double maxWalkSeconds, double sumWalkSeconds,
            double walkSeconds0, double interactions, int maxNumPart, long totNumPart, int maxNumNodes,
            double nodeCapacity, int nTask) {
    }

    /**
     * The {@code timings.txt} record of one gravity pass (gravtree.c:393-424).
     *
     * @param totNumOfForces {@code All.TotNumOfForces}, already including this pass
     */
    static String timingsBlock(int step, double time, double timeStep, PassTotals t, long totNumOfForces) {
        long ntot = t.nTotal();
        int nTask = t.nTask();
        double maxt = t.maxWalkSeconds();
        double sumt = t.sumWalkSeconds();
        double fac = nTask / (double) t.totNumPart();
        double plbMax = t.maxNumPart() * fac;
        double ewaldtot = 0;
        return "Step= " + step + "  t= " + g(time) + "  dt= " + g(timeStep) + " \n"
                + "Nf= " + nf(ntot) + "  total-Nf= " + nf(totNumOfForces) + "  ex-frac= "
                + g(t.nExport() / (double) ntot) + "  iter= " + t.iterations() + "\n"
                + "work-load balance: " + g(maxt / (sumt / nTask)) + "  max=" + g(maxt) + " avg="
                + g(sumt / nTask) + " PE0=" + g(t.walkSeconds0()) + "\n"
                + "particle-load balance: " + g(plbMax) + "\n"
                + "max. nodes: " + t.maxNumNodes() + ", filled: " + g(t.maxNumNodes() / t.nodeCapacity()) + "\n"
                + "part/sec=" + g(ntot / (sumt + 1.0e-20)) + " | " + g(ntot / (maxt * nTask)) + "  ia/part="
                + g(t.interactions() / ntot) + " (" + g(ewaldtot / ntot) + ")\n"
                + "\n";
    }

    /** C's {@code "%d%09d"} of {@code n / 1000000000} and {@code n % 1000000000}. */
    private static String nf(long n) {
        return String.format(java.util.Locale.ROOT, "%d%09d", (int) (n / 1000000000), (int) (n % 1000000000));
    }

    /** C's {@code %.2f}: the exact binary value rounded to 2 decimals, ties to even (glibc). */
    private static String fixed2(double x) {
        if (Double.isNaN(x) || Double.isInfinite(x)) {
            return g(x);
        }
        return new BigDecimal(x).setScale(2, RoundingMode.HALF_EVEN).toPlainString();
    }

    private static String g(double x) {
        return Parameters.formatG(x);
    }
}
