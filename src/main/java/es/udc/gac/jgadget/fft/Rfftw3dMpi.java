// SPDX-License-Identifier: GPL-3.0-or-later
// Layout and plan semantics follow FFTW 2.1.5 (mpi/rfftwnd_mpi.c), (c) MIT.
package es.udc.gac.jgadget.fft;

import es.udc.gac.jgadget.comm.Communicator;
import java.util.Arrays;

/**
 * Distributed 3D real FFT with the contract of FFTW 2.1.5 {@code rfftw3d_mpi_create_plan} and
 * {@code rfftwnd_mpi} in transposed order.
 *
 * <p>Input of the forward transform (real): the x slab of the process, with the real value
 * {@code (xl, y, z)} at {@code data[(xl * ny + y) * 2 * (nz/2 + 1) + z]}; the positions
 * {@code z >= nz} of each row are padding and are not read. Output (complex, transposed):
 * interleaved (re, im) pairs, the coefficient {@code (yl, x, k)} at complex index
 * {@code (yl * nx + x) * (nz/2 + 1) + k}, with {@code yl} local to the y slab of the process and
 * {@code 0 <= k <= nz/2}. The inverse transform goes from that transposed layout back to the real
 * input layout. The forward sign is {@code exp(-i...)}, the inverse one {@code exp(+i...)}; no
 * normalisation, so inverse(forward(f)) = {@code nx * ny * nz * f}.
 *
 * <p>Algorithm (forward): real-to-complex transforms along z of every local row; complex
 * transforms along y of the local slab; distributed x-y transposition ({@link SlabTranspose});
 * complex transforms along x of the transposed slab. The inverse runs the reverse steps. The lines
 * are transformed in blocks ({@link Radix2Fft#transformBlock}), with the same operations as one at a time.
 * Each line transform and the transposition do not depend on the number of processes, so the output is
 * bit-identical at every process count.
 *
 * <p>{@link #transform} is collective: every process of the communicator calls it, including
 * those without a slab. A plan allocates the buffers of its blocks in each call and is used by one
 * process (thread) only.
 * The array checks of {@link #transform} are local to each process and run before the collective
 * part: if one process throws, the others stay blocked in the exchange, so the caller must abort the
 * whole run (as {@code Main} and {@code FftRun} do). The transposition sends on the communicator
 * of the caller with the tag {@code SlabTranspose.TAG} ({@code 0x5F54}; FFTW duplicates the
 * communicator instead), so no message with that tag may be pending on it during {@link #transform}.
 * After the inverse transform the padding positions {@code z >= nz} of each row hold unspecified
 * values.
 */
public final class Rfftw3dMpi {

    private static final int BLOCK = Radix2Fft.BLOCK;

    private final int nx;
    private final int ny;
    private final int nz;
    private final int nc;
    private final Direction direction;
    private final LocalSizes sizes;
    private final Radix2Fft fftX;
    private final Radix2Fft fftY;
    private final Radix2Fft fftZ;
    private final SlabTranspose transpose;
    /** Real parts of a block of lines: element {@code j} of line {@code b} at {@code re[j][b]}. */
    private double[][] re;
    /** Imaginary parts of the block. */
    private double[][] im;

    private Rfftw3dMpi(Communicator c, int nx, int ny, int nz, Direction d) {
        this.nx = nx;
        this.ny = ny;
        this.nz = nz;
        this.nc = nz / 2 + 1;
        this.direction = d;
        int np = c.size();
        int rank = c.rank();
        SlabLayout.Range rx = SlabLayout.range(nx, rank, np);
        SlabLayout.Range ry = SlabLayout.range(ny, rank, np);
        this.sizes = new LocalSizes(rx.local(), rx.start(), ry.local(), ry.start(),
                SlabLayout.storageDoubles(nx, ny, nz, rank, np));
        this.fftX = Radix2Fft.of(nx);
        this.fftY = Radix2Fft.of(ny);
        this.fftZ = Radix2Fft.of(nz);
        this.transpose = new SlabTranspose(c, nx, ny, 2 * nc);
    }

    /**
     * Creates a plan ({@code rfftw3d_mpi_create_plan}). Not collective.
     *
     * @param c communicator of the processes that share the transform
     * @param nx size along x (distributed in the input), a power of two of at least 2
     * @param ny size along y (distributed in the transposed output), a power of two of at least 2
     * @param nz size along z (the real dimension), a power of two of at least 2
     * @param d direction of the transform
     * @return the plan
     * @throws IllegalArgumentException if a size is not a power of two of at least 2; the message
     *     names the dimension
     */
    public static Rfftw3dMpi createPlan(Communicator c, int nx, int ny, int nz, Direction d) {
        requireSize(nx, "nx");
        requireSize(ny, "ny");
        requireSize(nz, "nz");
        if (c == null || d == null) {
            throw new IllegalArgumentException("communicator and direction must not be null");
        }
        return new Rfftw3dMpi(c, nx, ny, nz, d);
    }

    /**
     * Local sizes of this process ({@code rfftwnd_mpi_local_sizes}).
     *
     * @return the slab ranges and the required storage
     */
    public LocalSizes localSizes() {
        return sizes;
    }

    /**
     * Runs the transform in place on {@code data} ({@code rfftwnd_mpi} with transposed order).
     * Collective.
     *
     * @param data the local slab, of at least {@link LocalSizes#totalLocalSize()} doubles
     * @param work scratch, of at least {@link LocalSizes#totalLocalSize()} doubles; contents lost
     * @throws IllegalArgumentException if an array is shorter than the required size or
     *     {@code data == work}. The check is local to the process and precedes the collective part, so
     *     a process that throws leaves the others blocked: the caller must abort the run.
     */
    public void transform(double[] data, double[] work) {
        if (data == work) {
            throw new IllegalArgumentException("data and work must be distinct arrays");
        }
        int need = sizes.totalLocalSize();
        if (data.length < need || work.length < need) {
            throw new IllegalArgumentException("data and work need at least " + need
                    + " doubles, got " + data.length + " and " + work.length);
        }
        // New rows in each call, to have those of this process together in memory. When the processes are threads of
        // one JVM, the garbage collector may leave old rows mixed with those of other processes, and then the line
        // transforms take 2 to 3 times longer until the end of the run.
        int longest = Math.max(nz, Math.max(nx, ny));
        re = new double[longest][BLOCK];
        im = new double[longest][BLOCK];
        if (direction == Direction.REAL_TO_COMPLEX) {
            forward(data, work);
        } else {
            inverse(data, work);
        }
    }

    private void forward(double[] data, double[] work) {
        int lnx = sizes.localNx();
        for (int r = 0; r < lnx * ny; r += BLOCK) {
            realToComplexZ(data, r, Math.min(BLOCK, lnx * ny - r));
        }
        for (int xl = 0; xl < lnx; xl++) {
            transformPlane(fftY, data, xl * ny * nc, true);
        }
        transpose.forward(data, work);
        int lny = sizes.localNyAfterTranspose();
        for (int yl = 0; yl < lny; yl++) {
            transformPlane(fftX, data, yl * nx * nc, true);
        }
    }

    private void inverse(double[] data, double[] work) {
        int lny = sizes.localNyAfterTranspose();
        for (int yl = 0; yl < lny; yl++) {
            transformPlane(fftX, data, yl * nx * nc, false);
        }
        transpose.backward(data, work);
        int lnx = sizes.localNx();
        for (int xl = 0; xl < lnx; xl++) {
            transformPlane(fftY, data, xl * ny * nc, false);
        }
        for (int r = 0; r < lnx * ny; r += BLOCK) {
            complexToRealZ(data, r, Math.min(BLOCK, lnx * ny - r));
        }
    }

    /**
     * The transforms of the {@code nc} lines of a plane of {@code n x nc} complex values that starts at
     * the complex index {@code base}, {@code n} being the length of {@code fft}: line {@code k} has its
     * elements at {@code base + j * nc + k}.
     */
    private void transformPlane(Radix2Fft fft, double[] data, int base, boolean forward) {
        int n = fft.length();
        for (int k = 0; k < nc; k += BLOCK) {
            int lines = Math.min(BLOCK, nc - k);
            for (int j = 0; j < n; j++) {
                double[] rj = re[j];
                double[] ij = im[j];
                int p = 2 * (base + j * nc + k);
                for (int b = 0; b < lines; b++) {
                    rj[b] = data[p + 2 * b];
                    ij[b] = data[p + 2 * b + 1];
                }
            }
            fft.transformBlock(re, im, lines, forward);
            for (int j = 0; j < n; j++) {
                double[] rj = re[j];
                double[] ij = im[j];
                int p = 2 * (base + j * nc + k);
                for (int b = 0; b < lines; b++) {
                    data[p + 2 * b] = rj[b];
                    data[p + 2 * b + 1] = ij[b];
                }
            }
        }
    }

    /** Forward real-to-complex transforms of {@code lines} padded rows of {@code data}, from {@code row} on. */
    private void realToComplexZ(double[] data, int row, int lines) {
        for (int z = 0; z < nz; z++) {
            double[] rz = re[z];
            for (int b = 0; b < lines; b++) {
                rz[b] = data[(row + b) * 2 * nc + z];
            }
            Arrays.fill(im[z], 0, lines, 0.0);
        }
        fftZ.transformBlock(re, im, lines, true);
        for (int k = 0; k < nc; k++) {
            double[] rk = re[k];
            double[] ik = im[k];
            for (int b = 0; b < lines; b++) {
                int p = (row + b) * 2 * nc + 2 * k;
                data[p] = rk[b];
                data[p + 1] = ik[b];
            }
        }
    }

    /**
     * Inverse complex-to-real transforms of {@code lines} rows, from {@code row} on: rebuilds each
     * Hermitian line {@code X[nz - k] = conj(X[k])}, transforms it and keeps the real part. The
     * imaginary parts of {@code X[0]} and {@code X[nz/2]} only reach the imaginary part of the
     * result, so they are ignored, as in FFTW. The padding positions are left as they are (their
     * values after the transform are unspecified). The Hermitian reconstruction is checked on
     * arbitrary, non-Hermitian spectra (including nonzero imaginary parts at {@code kz = 0} and
     * {@code kz = nz/2}) against a direct formula by
     * {@code Rfftw3dMpiTest.inverseOfArbitrarySpectrumMatchesDirectFormula}.
     */
    private void complexToRealZ(double[] data, int row, int lines) {
        for (int k = 0; k < nc; k++) {
            double[] rk = re[k];
            double[] ik = im[k];
            for (int b = 0; b < lines; b++) {
                int p = (row + b) * 2 * nc + 2 * k;
                rk[b] = data[p];
                ik[b] = data[p + 1];
            }
            if (k > 0 && k < nz / 2) {
                double[] rc = re[nz - k];
                double[] ic = im[nz - k];
                for (int b = 0; b < lines; b++) {
                    rc[b] = rk[b];
                    ic[b] = -ik[b];
                }
            }
        }
        fftZ.transformBlock(re, im, lines, false);
        for (int z = 0; z < nz; z++) {
            double[] rz = re[z];
            for (int b = 0; b < lines; b++) {
                data[(row + b) * 2 * nc + z] = rz[b];
            }
        }
    }

    private static void requireSize(int n, String name) {
        if (n < 2 || (n & (n - 1)) != 0) {
            throw new IllegalArgumentException(name + " must be a power of two >= 2: " + n);
        }
    }
}
