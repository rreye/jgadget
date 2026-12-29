// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.fft;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.comm.Communicator;
import es.udc.gac.jgadget.comm.SerialCommunicator;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import java.time.Duration;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;

class Rfftw3dMpiTest {

    private static final Duration TIMEOUT = Duration.ofSeconds(20);
    private static final int[] NPS = {1, 2, 3, 4, 8};

    /** Local result of one rank: its sizes and the arrays after the transform(s). */
    private record Local(LocalSizes sizes, double[] forward, double[] inverse) {
    }

    /** Global forward and round-trip results assembled from the ranks. */
    private record Global(double[] spectrum, double[] real) {
    }

    /** Fills a rank's input: NaN everywhere (padding and unused tail), data at {@code z < nz}. */
    private static double[] input(int nx, int ny, int nz, LocalSizes ls) {
        double[] data = new double[ls.totalLocalSize()];
        Arrays.fill(data, Double.NaN);
        int row = 2 * (nz / 2 + 1);
        for (int xl = 0; xl < ls.localNx(); xl++) {
            for (int y = 0; y < ny; y++) {
                for (int z = 0; z < nz; z++) {
                    long i = FftTestData.index(nx, ny, nz, ls.localXStart() + xl, y, z);
                    data[(xl * ny + y) * row + z] = FftTestData.input(nx, ny, nz, i);
                }
            }
        }
        return data;
    }

    /**
     * Runs forward and then inverse on {@code np} ranks; returns the global spectrum
     * {@code [y][x][k]} (complex, interleaved) and the global real output {@code [x][y][z]}.
     */
    private static Global run(int nx, int ny, int nz, int np) {
        List<Local> locals = ThreadCommunicator.map(np, c -> {
            Rfftw3dMpi fwd = Rfftw3dMpi.createPlan(c, nx, ny, nz, Direction.REAL_TO_COMPLEX);
            Rfftw3dMpi inv = Rfftw3dMpi.createPlan(c, nx, ny, nz, Direction.COMPLEX_TO_REAL);
            LocalSizes ls = fwd.localSizes();
            assertEquals(ls, inv.localSizes());
            double[] data = input(nx, ny, nz, ls);
            double[] work = new double[ls.totalLocalSize()];
            Arrays.fill(work, Double.NaN);
            fwd.transform(data, work);
            double[] forward = data.clone();
            inv.transform(data, work);
            return new Local(ls, forward, data.clone());
        });
        int nc = nz / 2 + 1;
        int row = 2 * nc;
        double[] spectrum = new double[ny * nx * row];
        double[] real = new double[nx * ny * nz];
        Arrays.fill(spectrum, Double.NaN);
        Arrays.fill(real, Double.NaN);
        for (Local l : locals) {
            LocalSizes ls = l.sizes();
            for (int yl = 0; yl < ls.localNyAfterTranspose(); yl++) {
                int y = yl + ls.localYStartAfterTranspose();
                for (int x = 0; x < nx; x++) {
                    System.arraycopy(l.forward(), (yl * nx + x) * row, spectrum, (y * nx + x) * row, row);
                }
            }
            for (int xl = 0; xl < ls.localNx(); xl++) {
                int x = xl + ls.localXStart();
                for (int y = 0; y < ny; y++) {
                    System.arraycopy(l.inverse(), (xl * ny + y) * row, real, (x * ny + y) * nz, nz);
                }
            }
        }
        return new Global(spectrum, real);
    }

    /**
     * Direct 3D DFT {@code F(kx, ky, kz) = sum f(x, y, z) exp(-2 pi i (...))} for
     * {@code kz <= nz/2}, laid out as the assembled spectrum {@code [ky][kx][kz]}. Independent of
     * {@link Radix2Fft}: per-axis tables of {@code Math.cos/sin} with exact integer phase reduction.
     */
    private static double[] directDft(int nx, int ny, int nz) {
        double[][] ex = table(nx);
        double[][] ey = table(ny);
        double[][] ez = table(nz);
        int nc = nz / 2 + 1;
        double[] f = new double[nx * ny * nz];
        for (int i = 0; i < f.length; i++) {
            f[i] = FftTestData.input(nx, ny, nz, i);
        }
        double[] out = new double[ny * nx * nc * 2];
        for (int ky = 0; ky < ny; ky++) {
            for (int kx = 0; kx < nx; kx++) {
                for (int kz = 0; kz < nc; kz++) {
                    double sr = 0;
                    double si = 0;
                    for (int x = 0; x < nx; x++) {
                        int px = (x * kx) % nx;
                        for (int y = 0; y < ny; y++) {
                            int py = (y * ky) % ny;
                            double ar = ex[0][px] * ey[0][py] - ex[1][px] * ey[1][py];
                            double ai = ex[0][px] * ey[1][py] + ex[1][px] * ey[0][py];
                            for (int z = 0; z < nz; z++) {
                                int pz = (z * kz) % nz;
                                double wr = ar * ez[0][pz] - ai * ez[1][pz];
                                double wi = ar * ez[1][pz] + ai * ez[0][pz];
                                double v = f[(x * ny + y) * nz + z];
                                sr += v * wr;
                                si += v * wi;
                            }
                        }
                    }
                    int o = ((ky * nx + kx) * nc + kz) * 2;
                    out[o] = sr;
                    out[o + 1] = si;
                }
            }
        }
        return out;
    }

    /** {@code [0][p] = cos(2 pi p / n)}, {@code [1][p] = -sin(2 pi p / n)}. */
    private static double[][] table(int n) {
        double[][] t = new double[2][n];
        for (int p = 0; p < n; p++) {
            t[0][p] = Math.cos(2 * Math.PI * p / n);
            t[1][p] = -Math.sin(2 * Math.PI * p / n);
        }
        return t;
    }

    private static double maxAbs(double[] a) {
        double m = 0;
        for (double v : a) {
            m = Math.max(m, Math.abs(v));
        }
        return m;
    }

    @Test
    void forwardMatchesDirectDft() {
        int[][] shapes = {{4, 4, 4}, {8, 4, 16}, {2, 4, 8}, {2, 2, 2}};
        double worst = 0;
        for (int[] s : shapes) {
            double[] ref = directDft(s[0], s[1], s[2]);
            double scale = maxAbs(ref);
            for (int np : NPS) {
                double[] got = run(s[0], s[1], s[2], np).spectrum();
                double err = 0;
                for (int i = 0; i < ref.length; i++) {
                    assertTrue(Double.isFinite(got[i]),
                            Arrays.toString(s) + " np=" + np + ": non-finite output at " + i);
                    err = Math.max(err, Math.abs(got[i] - ref[i]));
                }
                worst = Math.max(worst, err / scale);
                assertTrue(err <= 1e-12 * scale,
                        Arrays.toString(s) + " np=" + np + ": max error " + err + " vs scale " + scale);
            }
        }
        System.out.println("forwardMatchesDirectDft: max error / max|ref| = " + worst);
    }

    @Test
    void inverseOfForwardRecoversInputTimesN() {
        int[][] shapes = {{4, 4, 4}, {8, 4, 16}, {16, 8, 4}, {4, 16, 8}, {2, 2, 2}};
        double worst = 0;
        for (int[] s : shapes) {
            int nx = s[0];
            int ny = s[1];
            int nz = s[2];
            double n = (double) nx * ny * nz;
            for (int np : NPS) {
                double[] got = run(nx, ny, nz, np).real();
                double err = 0;
                double scale = 0;
                for (int i = 0; i < got.length; i++) {
                    double want = n * FftTestData.input(nx, ny, nz, i);
                    assertTrue(Double.isFinite(got[i]), Arrays.toString(s) + " np=" + np + " at " + i);
                    err = Math.max(err, Math.abs(got[i] - want));
                    scale = Math.max(scale, Math.abs(want));
                }
                worst = Math.max(worst, err / scale);
                assertTrue(err <= 1e-13 * scale,
                        Arrays.toString(s) + " np=" + np + ": max error " + err + " vs scale " + scale);
            }
        }
        System.out.println("inverseOfForwardRecoversInputTimesN: max error / max|N f| = " + worst);
    }

    private static void assertBitIdentical(double[] want, double[] got, String what) {
        assertEquals(want.length, got.length, what);
        for (int i = 0; i < want.length; i++) {
            assertEquals(Double.doubleToRawLongBits(want[i]), Double.doubleToRawLongBits(got[i]),
                    what + " at " + i + ": " + want[i] + " vs " + got[i]);
        }
    }

    /**
     * The inverse transform of an arbitrary (not Hermitian-symmetric, random) spectrum, with nonzero
     * imaginary parts at {@code kz = 0} and {@code kz = nz/2}, against the direct formula: with
     * {@code g(x, y, k) = sum_{kx, ky} S(ky, kx, k) exp(+2 pi i (kx x / nx + ky y / ny))},
     * {@code f(x, y, z) = sum_{k = 0}^{nz/2} w_k Re(g(x, y, k) exp(+2 pi i k z / nz))} with
     * {@code w_k = 1} at {@code k = 0} and {@code k = nz/2} and 2 elsewhere. This is what the
     * spectrum modified in k of the PM path needs: the forward-inverse round trip only exercises
     * Hermitian spectra.
     */
    @Test
    void inverseOfArbitrarySpectrumMatchesDirectFormula() {
        int nx = 8;
        int ny = 4;
        int nz = 16;
        int nc = nz / 2 + 1;
        int row = 2 * nc;
        java.util.Random rnd = new java.util.Random(5);
        double[] spec = new double[ny * nx * row];
        for (int i = 0; i < spec.length; i++) {
            spec[i] = rnd.nextDouble() - 0.5;
        }
        double[][] ex = table(nx);
        double[][] ey = table(ny);
        double[][] ez = table(nz);
        double[] want = new double[nx * ny * nz];
        for (int x = 0; x < nx; x++) {
            for (int y = 0; y < ny; y++) {
                for (int z = 0; z < nz; z++) {
                    double f = 0;
                    for (int k = 0; k < nc; k++) {
                        double gr = 0;
                        double gi = 0;
                        for (int ky = 0; ky < ny; ky++) {
                            for (int kx = 0; kx < nx; kx++) {
                                int o = ((ky * nx + kx) * nc + k) * 2;
                                int px = (kx * x) % nx;
                                int py = (ky * y) % ny;
                                // exp(+i phase) = (cos, -table[1])
                                double cr = ex[0][px] * ey[0][py] - ex[1][px] * ey[1][py];
                                double ci = -ex[0][px] * ey[1][py] - ex[1][px] * ey[0][py];
                                gr += spec[o] * cr - spec[o + 1] * ci;
                                gi += spec[o] * ci + spec[o + 1] * cr;
                            }
                        }
                        int pz = (k * z) % nz;
                        double t = gr * ez[0][pz] + gi * ez[1][pz];
                        f += (k == 0 || k == nz / 2) ? t : 2 * t;
                    }
                    want[(x * ny + y) * nz + z] = f;
                }
            }
        }
        double scale = maxAbs(want);
        for (int np : new int[] {1, 3}) {
            List<double[]> slabs = ThreadCommunicator.map(np, c -> {
                Rfftw3dMpi inv = Rfftw3dMpi.createPlan(c, nx, ny, nz, Direction.COMPLEX_TO_REAL);
                LocalSizes ls = inv.localSizes();
                double[] data = new double[ls.totalLocalSize()];
                Arrays.fill(data, Double.NaN);
                for (int yl = 0; yl < ls.localNyAfterTranspose(); yl++) {
                    int y = yl + ls.localYStartAfterTranspose();
                    System.arraycopy(spec, y * nx * row, data, yl * nx * row, nx * row);
                }
                inv.transform(data, new double[ls.totalLocalSize()]);
                return data;
            });
            double maxErr = 0;
            for (int r = 0; r < np; r++) {
                SlabLayout.Range rx = SlabLayout.range(nx, r, np);
                for (int xl = 0; xl < rx.local(); xl++) {
                    for (int y = 0; y < ny; y++) {
                        for (int z = 0; z < nz; z++) {
                            double got = slabs.get(r)[(xl * ny + y) * row + z];
                            double w = want[((rx.start() + xl) * ny + y) * nz + z];
                            maxErr = Math.max(maxErr, Math.abs(got - w));
                        }
                    }
                }
            }
            assertTrue(maxErr <= 1e-12 * scale, "np=" + np + " max error " + maxErr + " of max |f| " + scale);
        }
    }

    /** The transform of the whole real field {@code [x][y][2 nc]}, line by line, to the spectrum {@code [y][x][nc]}. */
    private static double[] forwardLineByLine(double[] real, int nx, int ny, int nz) {
        int nc = nz / 2 + 1;
        double[] a = real.clone();
        double[] line = new double[2 * nz];
        for (int r = 0; r < nx * ny; r++) {
            for (int z = 0; z < nz; z++) {
                line[2 * z] = a[r * 2 * nc + z];
                line[2 * z + 1] = 0.0;
            }
            Radix2Fft.of(nz).transform(line, 0, 1, true);
            System.arraycopy(line, 0, a, r * 2 * nc, 2 * nc);
        }
        linesOfPlanes(a, nx, ny, nc, true);
        a = swapXy(a, nx, ny, nc);
        linesOfPlanes(a, ny, nx, nc, true);
        return a;
    }

    /** The inverse of {@link #forwardLineByLine}; the padding of the rows is left at NaN. */
    private static double[] inverseLineByLine(double[] spectrum, int nx, int ny, int nz) {
        int nc = nz / 2 + 1;
        double[] a = spectrum.clone();
        linesOfPlanes(a, ny, nx, nc, false);
        a = swapXy(a, ny, nx, nc);
        linesOfPlanes(a, nx, ny, nc, false);
        double[] line = new double[2 * nz];
        for (int r = 0; r < nx * ny; r++) {
            System.arraycopy(a, r * 2 * nc, line, 0, 2 * nc);
            for (int k = 1; k < nz / 2; k++) {
                line[2 * (nz - k)] = line[2 * k];
                line[2 * (nz - k) + 1] = -line[2 * k + 1];
            }
            Radix2Fft.of(nz).transform(line, 0, 1, false);
            for (int z = 0; z < 2 * nc; z++) {
                a[r * 2 * nc + z] = z < nz ? line[2 * z] : Double.NaN;
            }
        }
        return a;
    }

    /** In each of the {@code planes} planes of {@code n x nc} complex values, the transforms along {@code n}. */
    private static void linesOfPlanes(double[] a, int planes, int n, int nc, boolean forward) {
        for (int p = 0; p < planes; p++) {
            for (int k = 0; k < nc; k++) {
                Radix2Fft.of(n).transform(a, p * n * nc + k, nc, forward);
            }
        }
    }

    private static double[] swapXy(double[] a, int n1, int n2, int nc) {
        double[] b = new double[a.length];
        for (int i = 0; i < n1; i++) {
            for (int j = 0; j < n2; j++) {
                System.arraycopy(a, (i * n2 + j) * 2 * nc, b, (j * n1 + i) * 2 * nc, 2 * nc);
            }
        }
        return b;
    }

    /** The blocks of lines give the bits of the transforms made one line at a time, signs of the zeros included. */
    @Test
    void isBitIdenticalToLineByLine() {
        for (int[] s : new int[][] {{8, 16, 128}, {32, 32, 32}}) {
            java.util.Random rnd = new java.util.Random(17);
            int size = s[0] * s[1] * 2 * (s[2] / 2 + 1);
            double[] full = Radix2FftTest.withSignedZeros(size, rnd);
            double[] empty = Radix2FftTest.withSignedZeros(size, rnd);
            for (int i = 0; i < size; i++) {
                empty[i] *= 0.0;
            }
            double[] minus = new double[size]; // (-0.0, +0.0): the sign of each conjugated zero reaches the output
            for (int i = 0; i < size; i += 2) {
                minus[i] = -0.0;
            }
            for (int np : new int[] {1, 3, 5}) {
                compareWithLineByLine(full, s[0], s[1], s[2], np);
                compareWithLineByLine(empty, s[0], s[1], s[2], np); // only zeros, of both signs
                compareWithLineByLine(minus, s[0], s[1], s[2], np);
            }
        }
    }

    /** Transforms {@code data}, of the whole mesh, in both directions. */
    private static void compareWithLineByLine(double[] data, int nx, int ny, int nz, int np) {
        int row = 2 * (nz / 2 + 1);
        double[] wantSpectrum = forwardLineByLine(data, nx, ny, nz);
        double[] wantReal = inverseLineByLine(data, nx, ny, nz);
        ThreadCommunicator.run(np, TIMEOUT, c -> {
            String what = nx + "x" + ny + "x" + nz + " np=" + np + " rank " + c.rank();
            Rfftw3dMpi fwd = Rfftw3dMpi.createPlan(c, nx, ny, nz, Direction.REAL_TO_COMPLEX);
            Rfftw3dMpi inv = Rfftw3dMpi.createPlan(c, nx, ny, nz, Direction.COMPLEX_TO_REAL);
            LocalSizes ls = fwd.localSizes();
            int x0 = ls.localXStart() * ny * row;
            int xn = ls.localNx() * ny * row;
            int y0 = ls.localYStartAfterTranspose() * nx * row;
            int yn = ls.localNyAfterTranspose() * nx * row;
            double[] slab = new double[ls.totalLocalSize()];
            double[] work = new double[ls.totalLocalSize()];
            if (xn > 0) {
                System.arraycopy(data, x0, slab, 0, xn);
            }
            fwd.transform(slab, work);
            for (int i = 0; i < yn; i++) {
                assertEquals(Double.doubleToRawLongBits(wantSpectrum[y0 + i]), Double.doubleToRawLongBits(slab[i]),
                        what + " forward at " + i);
            }
            if (yn > 0) {
                System.arraycopy(data, y0, slab, 0, yn);
            }
            inv.transform(slab, work);
            for (int i = 0; i < xn; i++) {
                if (i % row < nz) {
                    assertEquals(Double.doubleToRawLongBits(wantReal[x0 + i]), Double.doubleToRawLongBits(slab[i]),
                            what + " inverse at " + i);
                }
            }
        });
    }

    @Test
    void outputIsBitIdenticalAtEveryNp() {
        int[][] shapes = {{8, 8, 8}, {16, 8, 4}, {4, 16, 8}, {2, 2, 2}};
        for (int[] s : shapes) {
            Global one = run(s[0], s[1], s[2], 1);
            for (int np : new int[] {2, 3, 4, 8}) {
                Global g = run(s[0], s[1], s[2], np);
                assertBitIdentical(one.spectrum(), g.spectrum(), Arrays.toString(s) + " np=" + np + " forward");
                assertBitIdentical(one.real(), g.real(), Arrays.toString(s) + " np=" + np + " inverse");
            }
        }
    }

    @Test
    void emptyRanksStillParticipate() {
        int[][] cases = {{4, 4, 4, 8}, {2, 2, 2, 3}};
        for (int[] cs : cases) {
            Global one = run(cs[0], cs[1], cs[2], 1);
            Global g = run(cs[0], cs[1], cs[2], cs[3]);
            String what = Arrays.toString(cs);
            assertBitIdentical(one.spectrum(), g.spectrum(), what + " forward");
            assertBitIdentical(one.real(), g.real(), what + " inverse");
        }
    }

    @Test
    void planCanBeReused() {
        int nx = 8;
        int ny = 4;
        int nz = 16;
        ThreadCommunicator.run(3, TIMEOUT, c -> {
            Rfftw3dMpi fwd = Rfftw3dMpi.createPlan(c, nx, ny, nz, Direction.REAL_TO_COMPLEX);
            Rfftw3dMpi inv = Rfftw3dMpi.createPlan(c, nx, ny, nz, Direction.COMPLEX_TO_REAL);
            LocalSizes ls = fwd.localSizes();
            double[] work = new double[ls.totalLocalSize()];
            double[] a = input(nx, ny, nz, ls);
            double[] b = input(nx, ny, nz, ls);
            fwd.transform(a, work);
            fwd.transform(b, work);
            assertBitIdentical(a, b, "forward rank " + c.rank());
            double[] a2 = a.clone();
            inv.transform(a, work);
            inv.transform(a2, work);
            assertBitIdentical(a, a2, "inverse rank " + c.rank());
        });
    }

    @Test
    void rejectsNonPowerOfTwoAndTooSmall() {
        Communicator c = new SerialCommunicator();
        int[][] bad = {{6, 4, 4}, {4, 12, 4}, {4, 4, 1}, {0, 4, 4}};
        String[] names = {"nx", "ny", "nz", "nx"};
        for (int i = 0; i < bad.length; i++) {
            int[] b = bad[i];
            for (Direction d : Direction.values()) {
                IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                        () -> Rfftw3dMpi.createPlan(c, b[0], b[1], b[2], d), Arrays.toString(b));
                assertTrue(e.getMessage().contains(names[i]), e.getMessage());
            }
        }
    }

    @Test
    void rejectsShortArrays() {
        ThreadCommunicator.run(3, TIMEOUT, c -> {
            for (Direction d : Direction.values()) {
                Rfftw3dMpi p = Rfftw3dMpi.createPlan(c, 8, 4, 16, d);
                int need = p.localSizes().totalLocalSize();
                double[] ok = new double[need];
                double[] shortArray = new double[need - 1];
                IllegalArgumentException e1 = assertThrows(IllegalArgumentException.class,
                        () -> p.transform(shortArray, ok));
                assertTrue(e1.getMessage().contains(Integer.toString(need)), e1.getMessage());
                IllegalArgumentException e2 = assertThrows(IllegalArgumentException.class,
                        () -> p.transform(ok, shortArray));
                assertTrue(e2.getMessage().contains(Integer.toString(need)), e2.getMessage());
            }
        });
    }

    @Test
    void rejectsSameArrayForDataAndWork() {
        ThreadCommunicator.run(1, TIMEOUT, c -> {
            for (Direction d : Direction.values()) {
                Rfftw3dMpi p = Rfftw3dMpi.createPlan(c, 8, 4, 16, d);
                double[] both = new double[p.localSizes().totalLocalSize()];
                Arrays.fill(both, 1.0);
                IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                        () -> p.transform(both, both));
                assertTrue(e.getMessage().contains("distinct"), e.getMessage());
                // rejected up front: nothing was transformed before the check
                double[] ones = new double[both.length];
                Arrays.fill(ones, 1.0);
                assertArrayEquals(ones, both);
            }
        });
    }

    @Test
    void localSizesMatchSlabLayout() {
        int[][] shapes = {{4, 4, 4}, {8, 4, 16}, {16, 8, 4}, {2, 2, 2}};
        for (int[] s : shapes) {
            for (int np : NPS) {
                List<LocalSizes> got = ThreadCommunicator.map(np,
                        c -> Rfftw3dMpi.createPlan(c, s[0], s[1], s[2], Direction.REAL_TO_COMPLEX).localSizes());
                for (int r = 0; r < np; r++) {
                    SlabLayout.Range rx = SlabLayout.range(s[0], r, np);
                    SlabLayout.Range ry = SlabLayout.range(s[1], r, np);
                    LocalSizes want = new LocalSizes(rx.local(), rx.start(), ry.local(), ry.start(),
                            SlabLayout.storageDoubles(s[0], s[1], s[2], r, np));
                    assertEquals(want, got.get(r), Arrays.toString(s) + " np=" + np + " rank=" + r);
                }
            }
        }
        // Hand-computed: nz/2+1 = 9; local_nx = 3, 3, 2; local_ny = 2, 2, 0;
        // max(local_nx*ny, nx*local_ny) = 16, 16, 8 -> 18 * that.
        List<LocalSizes> pinned = ThreadCommunicator.map(3,
                c -> Rfftw3dMpi.createPlan(c, 8, 4, 16, Direction.COMPLEX_TO_REAL).localSizes());
        assertArrayEquals(new int[] {288, 288, 144},
                pinned.stream().mapToInt(LocalSizes::totalLocalSize).toArray());
        assertEquals(new LocalSizes(2, 6, 0, 0, 144), pinned.get(2));
    }
}
