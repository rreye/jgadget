// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.fft;

import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Locale;

import es.udc.gac.jgadget.comm.ByteView;
import es.udc.gac.jgadget.comm.MpiCommunicator;
import es.udc.gac.jgadget.comm.ReduceOp;

/**
 * Validation driver of {@link Rfftw3dMpi} on FastMPJ. Not a JUnit test: it does what the C
 * driver of FFTW 2.1.5 used to compare the transforms does (that driver is not part of this repository).
 * Every rank fills its slab with {@link FftTestData#input}, runs the forward real-to-complex transform and
 * the unnormalised inverse, and writes {@code <outDir>/fft_<nx>_<ny>_<nz>.<rank>} in the FFTDUMP1 format (little
 * endian): the ASCII header line
 * {@code FFTDUMP1 nx ny nz np rank local_nx local_x_start local_ny local_y_start total_local_size},
 * then {@code local_ny * nx * (nz/2+1) * 2} doubles of the forward output (transposed layout,
 * complex index {@code (yl * nx + x) * (nz/2+1) + k}, no padding) and then
 * {@code local_nx * ny * nz} doubles of the inverse output (order {@code (xl * ny + y) * nz + z},
 * without the z padding).
 *
 * <p>Timing mode: {@code FftRun bench <nx> <ny> <nz>} writes nothing; it times {@link #BENCH_REPS} repetitions of one
 * forward plus one inverse transform after {@link #BENCH_WARMUP} warm-up repetition and rank 0 prints one
 * {@code BENCH java ...} line (see {@link #bench}). The default mode and its dumps are not affected.
 *
 * <p>Launch: {@code JGADGET_MAIN=es.udc.gac.jgadget.fft.FftRun JGADGET_CP=target/test-classes
 * bin/jgadget <np> <nx> <ny> <nz> <outDir>}. The arguments are read from
 * {@link MpiCommunicator#args()}, i.e. what is left after {@code MPI.Init} consumed the
 * MPJ-specific ones.
 */
public final class FftRun {

    /** Warm-up repetitions of the timing mode, not counted. */
    static final int BENCH_WARMUP = 1;
    /** Timed repetitions of the timing mode. */
    static final int BENCH_REPS = 5;

    private FftRun() {
    }

    /**
     * Entry point.
     *
     * @param args {@code <nx> <ny> <nz> <outDir>} (run and write the dumps) or
     *     {@code bench <nx> <ny> <nz>} (timing mode), together with the arguments MPJ itself consumes
     */
    public static void main(String[] args) {
        MpiCommunicator c = MpiCommunicator.init(args);
        int status = 0;
        try {
            String[] a = c.args();
            if (a.length == 4 && a[0].equals("bench")) {
                bench(c, Integer.parseInt(a[1]), Integer.parseInt(a[2]), Integer.parseInt(a[3]));
            } else if (a.length == 4) {
                run(c, Integer.parseInt(a[0]), Integer.parseInt(a[1]), Integer.parseInt(a[2]), Paths.get(a[3]));
            } else {
                throw new IllegalArgumentException("usage: FftRun <nx> <ny> <nz> <outDir> | FftRun bench <nx> <ny> <nz>");
            }
        } catch (IOException | RuntimeException | Error e) {
            e.printStackTrace();
            status = 1;
        }
        if (status != 0) {
            c.abort(status);
        }
        c.finish();
    }

    private static void run(MpiCommunicator c, int nx, int ny, int nz, Path outDir) throws IOException {
        // every rank may create it; createDirectories tolerates an existing directory, including a lost race
        Files.createDirectories(outDir);
        Rfftw3dMpi fwd = Rfftw3dMpi.createPlan(c, nx, ny, nz, Direction.REAL_TO_COMPLEX);
        Rfftw3dMpi bwd = Rfftw3dMpi.createPlan(c, nx, ny, nz, Direction.COMPLEX_TO_REAL);
        LocalSizes s = fwd.localSizes();
        int total = s.totalLocalSize();
        int nzc = nz / 2 + 1;
        int pad = 2 * nzc;
        double[] data = new double[Math.max(1, total)];
        double[] work = new double[Math.max(1, total)];
        fill(data, s, nx, ny, nz);
        fwd.transform(data, work);
        Path file = outDir.resolve("fft_" + nx + "_" + ny + "_" + nz + "." + c.rank());
        try (OutputStream out = Files.newOutputStream(file)) {
            String header = "FFTDUMP1 " + nx + " " + ny + " " + nz + " " + c.size() + " " + c.rank() + " "
                    + s.localNx() + " " + s.localXStart() + " " + s.localNyAfterTranspose() + " "
                    + s.localYStartAfterTranspose() + " " + total + "\n";
            out.write(header.getBytes(StandardCharsets.US_ASCII));
            writeDoubles(out, data, 0, s.localNyAfterTranspose() * nx * pad);
            bwd.transform(data, work);
            for (int xl = 0; xl < s.localNx(); xl++) {
                for (int y = 0; y < ny; y++) {
                    writeDoubles(out, data, (xl * ny + y) * pad, nz);
                }
            }
        }
        c.barrier();
    }

    /** Fills the local slab of {@code data} (padded rows) with the deterministic input. */
    private static void fill(double[] data, LocalSizes s, int nx, int ny, int nz) {
        int pad = 2 * (nz / 2 + 1);
        for (int xl = 0; xl < s.localNx(); xl++) {
            for (int y = 0; y < ny; y++) {
                for (int z = 0; z < nz; z++) {
                    long i = FftTestData.index(nx, ny, nz, xl + s.localXStart(), y, z);
                    data[(xl * ny + y) * pad + z] = FftTestData.input(nx, ny, nz, i);
                }
            }
        }
    }

    /**
     * Times one forward plus one inverse transform, {@link #BENCH_WARMUP} warm-up repetition and then
     * {@link #BENCH_REPS} timed ones. The slab is refilled before every repetition, outside the timed
     * region; the timed region is a barrier, the two transforms and a barrier. The time of a repetition is
     * the maximum over ranks. Rank 0 prints {@code BENCH java nx ny nz np reps mean_s min_s max_s
     * rep1_s ... repN_s}; nothing is written to disk.
     */
    private static void bench(MpiCommunicator c, int nx, int ny, int nz) {
        Rfftw3dMpi fwd = Rfftw3dMpi.createPlan(c, nx, ny, nz, Direction.REAL_TO_COMPLEX);
        Rfftw3dMpi bwd = Rfftw3dMpi.createPlan(c, nx, ny, nz, Direction.COMPLEX_TO_REAL);
        LocalSizes s = fwd.localSizes();
        int total = s.totalLocalSize();
        double[] data = new double[Math.max(1, total)];
        double[] work = new double[Math.max(1, total)];
        double[] times = new double[BENCH_REPS];
        double[] mine = new double[1];
        double[] max = new double[1];
        for (int rep = -BENCH_WARMUP; rep < BENCH_REPS; rep++) {
            fill(data, s, nx, ny, nz);
            c.barrier();
            double t0 = c.wtime();
            fwd.transform(data, work);
            bwd.transform(data, work);
            c.barrier();
            mine[0] = c.wtime() - t0;
            c.allreduce(mine, max, 1, ReduceOp.MAX);
            if (rep >= 0) {
                times[rep] = max[0];
            }
        }
        if (c.rank() == 0) {
            double sum = 0;
            double lo = Double.MAX_VALUE;
            double hi = 0;
            StringBuilder reps = new StringBuilder();
            for (double t : times) {
                sum += t;
                lo = Math.min(lo, t);
                hi = Math.max(hi, t);
                reps.append(' ').append(String.format(Locale.ROOT, "%.6f", t));
            }
            System.out.println(String.format(Locale.ROOT, "BENCH java %d %d %d %d %d %.6f %.6f %.6f", nx, ny, nz,
                    c.size(), BENCH_REPS, sum / BENCH_REPS, lo, hi) + reps);
        }
    }

    private static void writeDoubles(OutputStream out, double[] v, int from, int count) throws IOException {
        byte[] buf = new byte[8 * count];
        for (int i = 0; i < count; i++) {
            ByteView.putDouble(buf, 8 * i, v[from + i]);
        }
        out.write(buf);
    }
}
