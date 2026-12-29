// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.app;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.gravity.GravitySolver;
import es.udc.gac.jgadget.io.GadgetHeader;
import es.udc.gac.jgadget.io.LoadedIcs;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.timing.CpuTimers;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Formats of the Gadget-2 log files. The expected lines are copied from the C reference run of
 * the galaxy example (1 process), except the info lines, whose values are chosen here.
 */
class RunLogsTest {

    @Test
    void infoLineFormatNewtonian() {
        // 15/1024 and 1.5/1024 are exact in binary.
        assertEquals("\nBegin Step 3, Time: 0.0146484, Systemstep: 0.00146484\n",
                RunLogs.infoLine(3, 15.0 / 1024, 1.5 / 1024, false));
        assertEquals("\nBegin Step 0, Time: 0, Systemstep: 0\n", RunLogs.infoLine(0, 0, 0, false));
    }

    @Test
    void infoLineFormatComoving() {
        assertEquals("\nBegin Step 7, Time: 0.5, Redshift: 1, Systemstep: 0.25, Dloga: 0.693147\n",
                RunLogs.infoLine(7, 0.5, 0.25, true));
        assertEquals("\nBegin Step 0, Time: 0.015625, Redshift: 63, Systemstep: 0, Dloga: 0\n",
                RunLogs.infoLine(0, 0.015625, 0, true));
    }

    @Test
    void energyLineHas28Columns() {
        double[] kin = new double[6];
        double[] mass = new double[6];
        kin[1] = 373911;
        kin[2] = 46906;
        mass[1] = 41.8535;
        mass[2] = 4.65039;
        Statistics.SystemState s = state(420817, kin, mass);
        String line = RunLogs.energyLine(0, s);
        assertEquals("0 0 0 420817 0 0 0 0 0 373911 0 0 46906 0 0 0 0 0 0 0 0 0 0 41.8535 4.65039 0 0 0\n", line);
        assertEquals(28, line.trim().split(" ").length);

        // Column order: time, Int, Pot, Kin, then (Int, Pot, Kin) per type, then the masses.
        double[] pot = new double[6];
        double[] in = new double[6];
        for (int t = 0; t < 6; t++) {
            in[t] = 10 + t;
            pot[t] = 20 + t;
            kin[t] = 30 + t;
            mass[t] = 40 + t;
        }
        Statistics.SystemState all = new Statistics.SystemState(0, 3, 2, 1, 6, new double[4], new double[4],
                new double[4], mass, kin, pot, in, new double[6], new double[6][4], new double[6][4],
                new double[6][4]);
        assertEquals("0.5 1 2 3 10 20 30 11 21 31 12 22 32 13 23 33 14 24 34 15 25 35 40 41 42 43 44 45\n",
                RunLogs.energyLine(0.5, all));
    }

    @Test
    void cpuLineHas18Columns() {
        CpuTimers timers = new CpuTimers();
        timers.add(CpuTimers.Category.TOTAL, 1.12);
        timers.add(CpuTimers.Category.GRAVITY, 1.05);
        timers.add(CpuTimers.Category.DOMAIN, 0.04);
        timers.add(CpuTimers.Category.TREE_WALK, 1.03);
        timers.add(CpuTimers.Category.TREE_CONSTRUCTION, 0.02);
        timers.add(CpuTimers.Category.PEANO, 0.01);
        String expected = "Step 1, Time: 0.00146484, CPUs: 1\n"
                + "      1.12       1.05       0.00       0.04       0.00       0.00       0.00       0.00"
                + "       1.03       0.02       0.00       0.00       0.00       0.00       0.00       0.00"
                + "       0.00       0.01\n";
        String text = RunLogs.cpuLines(1, 1.5 / 1024, 1, timers);
        assertEquals(expected, text);
        assertEquals(18, text.split("\n")[1].trim().split(" +").length);

        // Every category has its own column, in the order of allvars.h / every_timestep_stuff.
        CpuTimers each = new CpuTimers();
        CpuTimers.Category[] order = CpuTimers.Category.values();
        assertEquals(18, order.length);
        for (int k = 0; k < order.length; k++) {
            each.add(order[k], k + 1);
        }
        String[] cols = RunLogs.cpuLines(0, 0, 1, each).split("\n")[1].trim().split(" +");
        for (int k = 0; k < 18; k++) {
            assertEquals(String.format(java.util.Locale.ROOT, "%.2f", (double) (k + 1)), cols[k]);
        }

        // %10.2f rounds the exact binary value, ties to even, as glibc does.
        CpuTimers ties = new CpuTimers();
        ties.add(CpuTimers.Category.TOTAL, 0.125);
        ties.add(CpuTimers.Category.GRAVITY, 2.675);
        ties.add(CpuTimers.Category.HYDRO, 12345.678);
        cols = RunLogs.cpuLines(0, 0, 1, ties).split("\n")[1].trim().split(" +");
        assertEquals("0.12", cols[0]);
        assertEquals("2.67", cols[1]);
        assertEquals("12345.68", cols[2]);
    }

    @Test
    void timingsBlockMatchesGravityTree() {
        // the single-task record of the C np=1 galaxy run
        RunLogs.PassTotals pass = new RunLogs.PassTotals(60000, 0, 1, 0.644701, 0.644701, 0.644701,
                1117.03 * 60000, 60000, 60000, 29325, 0.8 * 90000, 1);
        assertEquals("Step= 0  t= 0  dt= 0 \n"
                + "Nf= 0000060000  total-Nf= 0000060000  ex-frac= 0  iter= 1\n"
                + "work-load balance: 1  max=0.644701 avg=0.644701 PE0=0.644701\n"
                + "particle-load balance: 1\n"
                + "max. nodes: 29325, filled: 0.407292\n"
                + "part/sec=93066.4 | 93066.4  ia/part=1117.03 (0)\n"
                + "\n", RunLogs.timingsBlock(0, 0, 0, pass, 60000));
        assertTrue(RunLogs.timingsBlock(0, 0, 0, pass, 3_000_000_123L)
                .contains("total-Nf= 3000000123  "));
    }

    /**
     * The first record of the C np=4 galaxy run, field by field: exports summed over the tasks, the maximum and
     * the average walk time, PE0's own time, the particle-load balance of the most loaded task against
     * {@code TotNumPart / NTask}, the largest tree and the interactions summed over the tasks.
     */
    @Test
    void timingsBlockMatchesGravityTreeOnFourTasks() {
        // MaxPart = 1.5 * 60000 / 4 = 22500, TreeAllocFactor 0.8; the times are chosen within the rounding of
        // the six printed digits of max, avg and both part/sec values
        RunLogs.PassTotals pass = new RunLogs.PassTotals(60000, 180000, 1, 0.2364763, 0.6843061, 0.18525,
                1117.03 * 60000, 15152, 60000, 7815, 0.8 * 22500, 4);
        assertEquals("Step= 0  t= 0  dt= 0 \n"
                + "Nf= 0000060000  total-Nf= 0000060000  ex-frac= 3  iter= 1\n"
                + "work-load balance: 1.38228  max=0.236476 avg=0.171077 PE0=0.18525\n"
                + "particle-load balance: 1.01013\n"
                + "max. nodes: 7815, filled: 0.434167\n"
                + "part/sec=87680.1 | 63431.3  ia/part=1117.03 (0)\n"
                + "\n", RunLogs.timingsBlock(0, 0, 0, pass, 60000));
    }

    /**
     * {@code gravityPass} on three ranks: the per-rank values are gathered and reduced to rank 0, which alone
     * writes the record and adds {@code sumt/NTask}, {@code sumcomm/NTask} and {@code sumimbalance/NTask} to
     * its counters; the other ranks never create the log files.
     */
    @Test
    void gravityPassGathersEveryRank(@TempDir Path dir) throws Exception {
        Parameters params = ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.OutputDir, dir.toString());
        CpuTimers[] timers = new CpuTimers[3];
        ThreadCommunicator.run(3, c -> {
            int r = c.rank();
            timers[r] = new CpuTimers();
            try (RunLogs logs = RunLogs.open(c, params, timers[r], false)) {
                // rank r: walk 1+r s, comm 0.5 r s, imbalance 0.25 s, 100 r exports, 1000 + 10 r particles
                GravitySolver.PassStats pass = new GravitySolver.PassStats(3000, 1000 + 10 * r, 1000.0 * (r + 1),
                        500 + r, 0.8 * 1515, 1.0 + r, 0.0, 100 * r, 2, 0.5 * r, 0.25);
                logs.stepBegin(0, 0, 0);
                logs.gravityPass(0, 0, 0, pass);
            }
        });
        // ntot 3000, nexport 300, sumt 6, maxt 3, PE0 1, particles 1000+1010+1020 = 3030 (max 1020),
        // nodes max 502, interactions 6000
        assertEquals("Step= 0  t= 0  dt= 0 \n"
                + "Nf= 0000003000  total-Nf= 0000003000  ex-frac= 0.1  iter= 2\n"
                + "work-load balance: 1.5  max=3 avg=2 PE0=1\n"
                + "particle-load balance: 1.0099\n"
                + "max. nodes: 502, filled: 0.414191\n"
                + "part/sec=500 | 333.333  ia/part=2 (0)\n"
                + "\n", Files.readString(dir.resolve("timings.txt")));
        assertTrue(Files.readString(dir.resolve("cpu.txt")).startsWith("Step 0, Time: 0, CPUs: 3\n"));
        assertEquals(2.0, timers[0].get(CpuTimers.Category.TREE_WALK));
        assertEquals(0.5, timers[0].get(CpuTimers.Category.COMM_SUM));
        assertEquals(0.25, timers[0].get(CpuTimers.Category.IMBALANCE));
        for (int r = 1; r < 3; r++) {
            assertEquals(0.0, timers[r].get(CpuTimers.Category.TREE_WALK));
            assertEquals(0.0, timers[r].get(CpuTimers.Category.COMM_SUM));
            assertEquals(0.0, timers[r].get(CpuTimers.Category.IMBALANCE));
        }
        try (java.util.stream.Stream<Path> files = Files.list(dir)) {
            assertEquals(java.util.Set.of("info.txt", "cpu.txt", "energy.txt", "timings.txt"),
                    files.map(f -> f.getFileName().toString()).collect(java.util.stream.Collectors.toSet()));
        }
    }

    @Test
    void shortRunWritesTruncatedLogFiles(@TempDir Path dir) throws Exception {
        Parameters params = ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.OutputDir, dir.toString())
                .withOverride(Param.GravityConstantInternal, "1")
                .withOverride(Param.TimeMax, "0.05")
                .withOverride(Param.MaxSizeTimestep, "0.01")
                .withOverride(Param.TimeBetSnapshot, "1")
                .withOverride(Param.TimeBetStatistics, "0.02");
        for (String name : new String[] {"info.txt", "cpu.txt", "energy.txt", "timings.txt"}) {
            // Longer than what the run writes, so that a missing truncation shows.
            Files.writeString(dir.resolve(name), "stale content\n".repeat(10000));
        }
        Simulation sim = Simulation.create(params, es.udc.gac.jgadget.config.BuildOptions.none(), binary());
        try (RunLogs logs = RunLogs.open(params, sim.cpuTimers())) {
            sim.run(logs);
        }
        int steps = sim.step();
        assertTrue(steps >= 5, "steps " + steps);

        String info = Files.readString(dir.resolve("info.txt"));
        assertFalse(info.contains("stale"));
        assertTrue(info.startsWith("\nBegin Step 0, Time: 0, Systemstep: 0\n"));
        assertEquals(steps, count(info, "Begin Step "));

        String cpu = Files.readString(dir.resolve("cpu.txt"));
        assertFalse(cpu.contains("stale"));
        assertEquals(2 * steps, cpu.split("\n").length);
        assertTrue(cpu.startsWith("Step 0, Time: 0, CPUs: 1\n"));

        String energy = Files.readString(dir.resolve("energy.txt"));
        assertFalse(energy.contains("stale"));
        String[] lines = energy.split("\n");
        assertTrue(lines.length >= 3);
        for (String l : lines) {
            assertEquals(28, l.split(" ").length);
        }

        // galaxy uses TypeOfOpeningCriterion 1: step 0 has two gravity passes, the others one.
        String timings = Files.readString(dir.resolve("timings.txt"));
        assertFalse(timings.contains("stale"));
        assertEquals(2, count(timings, "Step= 0  "));
        assertEquals(steps + 1, count(timings, "Step= "));
        assertTrue(timings.contains("Nf= 0000000002  total-Nf= 0000000004  "));
        assertTrue(sim.cpuTimers().get(CpuTimers.Category.TOTAL) > 0);
        assertTrue(sim.cpuTimers().get(CpuTimers.Category.GRAVITY)
                >= sim.cpuTimers().get(CpuTimers.Category.TREE_WALK));
        assertEquals(0.0, sim.cpuTimers().get(CpuTimers.Category.COMM_SUM));
    }

    private static int count(String text, String what) {
        int n = 0;
        for (int i = text.indexOf(what); i >= 0; i = text.indexOf(what, i + 1)) {
            n++;
        }
        return n;
    }

    private static Statistics.SystemState state(double kin, double[] kinComp, double[] massComp) {
        return new Statistics.SystemState(0, kin, 0, 0, kin, new double[4], new double[4], new double[4],
                massComp, kinComp, new double[6], new double[6], new double[6], new double[6][4],
                new double[6][4], new double[6][4]);
    }

    /** Two unit masses at separation 1 on a circular orbit (G = 1). */
    private static LoadedIcs binary() {
        double v = Math.sqrt(0.5);
        Particles p = Particles.allocate(2, 0);
        p.setCounts(2, 0);
        double[][] pos = {{0.5, 0, 0}, {-0.5, 0, 0}};
        double[][] vel = {{0, v, 0}, {0, -v, 0}};
        for (int i = 0; i < 2; i++) {
            for (int k = 0; k < 3; k++) {
                p.pos()[3 * i + k] = pos[i][k];
                p.vel()[3 * i + k] = vel[i][k];
            }
            p.mass()[i] = 1.0;
            p.id()[i] = i + 1;
            p.type()[i] = 1;
        }
        GadgetHeader h = new GadgetHeader();
        h.npart[1] = 2;
        h.npartTotal[1] = 2;
        return new LoadedIcs(h, p, new double[6], 2, 0);
    }

    /** The total of forces goes on from the saved one (it does not fit in an int). */
    @Test
    void restoredTotalOfForcesGoesOn(@TempDir Path dir) throws Exception {
        Parameters params = ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.OutputDir, dir.toString());
        GravitySolver.PassStats pass = new GravitySolver.PassStats(3000, 1000, 1000.0, 500, 1200, 1.0, 0.0, 0, 1, 0,
                0);
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        try (RunLogs logs = RunLogs.open(params, new CpuTimers())) {
            logs.restore(5_000_000_000L);
            logs.gravityPass(0, 0, 0, pass);
            logs.writeState(new DataOutputStream(bytes));
        }
        DataInputStream in = new DataInputStream(new ByteArrayInputStream(bytes.toByteArray()));
        long saved = RunLogs.readState(in);
        assertEquals(0, in.available());
        assertEquals(5_000_003_000L, saved);
        try (RunLogs logs = RunLogs.open(params, new CpuTimers())) {
            logs.restore(saved);
            logs.gravityPass(1, 0, 0, pass);
        }
        assertTrue(Files.readString(dir.resolve("timings.txt")).contains("  total-Nf= 5000006000  "));
    }
}
