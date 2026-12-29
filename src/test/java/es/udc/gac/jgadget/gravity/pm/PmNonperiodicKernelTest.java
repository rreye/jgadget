// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.gravity.pm;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.fft.SlabLayout;
import java.util.List;
import org.junit.jupiter.api.Test;

class PmNonperiodicKernelTest {

    /** Spectrum of one rank and the first y plane of its transposed slab. */
    private record Local(int yStart, double[] spectrum) {
    }

    private static int grid2(int grid) {
        return 2 * (grid / 2 + 1);
    }

    private static int index(int grid, int slabStartX, int i, int j, int k) {
        return grid * grid2(grid) * (i - slabStartX) + grid2(grid) * j + k;
    }

    private static double expected(double r, int grid) {
        double u = 0.5 * r / (1.25 / grid);
        return -(1 - Erfc.erfc(u)) / r;
    }

    @Test
    void kernelRealSpaceMatchesFormula() {
        int grid = 8;
        double[] k = new double[grid * grid * grid2(grid)];
        PmNonperiodic.fillKernel(k, grid, 0, grid);
        assertEquals(-1 / (Math.sqrt(Math.PI) * (1.25 / 8)), k[index(grid, 0, 0, 0, 0)]);
        assertEquals(expected(1.0 / 8, grid), k[index(grid, 0, 1, 0, 0)]);
        // x >= 0.5 wraps to x - 1: i = 4 gives r = 1/2, i = 7 gives r = 1/8.
        assertEquals(expected(0.5, grid), k[index(grid, 0, 4, 0, 0)]);
        assertEquals(expected(1.0 / 8, grid), k[index(grid, 0, 7, 0, 0)]);
        // The same wrapping along y and z.
        assertEquals(expected(1.0 / 8, grid), k[index(grid, 0, 0, 7, 0)]);
        assertEquals(expected(0.5, grid), k[index(grid, 0, 0, 0, 4)]);
        assertEquals(expected(Math.sqrt(3.0 / 64), grid), k[index(grid, 0, 1, 7, 1)]);
        // The padding z >= grid of each row is not written.
        assertEquals(0.0, k[index(grid, 0, 3, 2, grid)]);
        assertEquals(0.0, k[index(grid, 0, 3, 2, grid + 1)]);

        // A slab starting at x = 4: local plane 0 is global plane 4.
        double[] s = new double[2 * grid * grid2(grid)];
        PmNonperiodic.fillKernel(s, grid, 4, 2);
        assertEquals(expected(0.5, grid), s[index(grid, 4, 4, 0, 0)]);
        assertEquals(k[index(grid, 0, 5, 3, 6)], s[index(grid, 4, 5, 3, 6)]);
    }

    @Test
    void slabTablesMatchSlabLayout() {
        int grid = 16;
        for (int np : new int[] {1, 2, 3, 8}) {
            ThreadCommunicator.run(np, c -> {
                PmNonperiodic pm = PmNonperiodic.create(c, grid / 2);
                assertEquals(grid, pm.grid());
                int[] slabToTask = pm.slabToTask();
                int[] slabsPerTask = pm.slabsPerTask();
                int[] firstSlab = pm.firstSlabOfTask();
                assertEquals(grid, slabToTask.length);
                assertEquals(np, slabsPerTask.length);
                assertEquals(np, firstSlab.length);
                for (int i = 0; i < grid; i++) {
                    assertEquals(SlabLayout.owner(i, grid, np), slabToTask[i], "slab " + i);
                }
                for (int t = 0; t < np; t++) {
                    SlabLayout.Range r = SlabLayout.range(grid, t, np);
                    assertEquals(r.local(), slabsPerTask[t], "task " + t);
                    assertEquals(r.start(), firstSlab[t], "task " + t);
                }
            });
        }
    }

    /** Gathers the full spectrum {@code [y][x][k]} computed on {@code np} ranks. */
    private static double[] spectrum(int grid, int np) {
        List<Local> locals = ThreadCommunicator.map(np, c -> {
            PmNonperiodic pm = PmNonperiodic.create(c, grid / 2);
            return new Local(SlabLayout.range(grid, c.rank(), c.size()).start(), pm.kernelSpectrum());
        });
        int plane = 2 * grid * (grid / 2 + 1);
        double[] all = new double[grid * plane];
        int filled = 0;
        for (Local l : locals) {
            System.arraycopy(l.spectrum(), 0, all, l.yStart() * plane, l.spectrum().length);
            filled += l.spectrum().length;
        }
        assertEquals(all.length, filled);
        return all;
    }

    @Test
    void spectrumIsRealAndSymmetric() {
        int grid = 16;
        int nc = grid / 2 + 1;
        double[] s = spectrum(grid, 1);
        double maxRe = 0;
        double maxIm = 0;
        for (int i = 0; i < s.length; i += 2) {
            maxRe = Math.max(maxRe, Math.abs(s[i]));
            maxIm = Math.max(maxIm, Math.abs(s[i + 1]));
        }
        assertTrue(maxRe > 0);
        assertTrue(maxIm <= 1e-12 * maxRe, "max |im| " + maxIm + " vs max |re| " + maxRe);
        // An even kernel has an even spectrum: (x, y) and (-x, -y) agree.
        for (int y = 0; y < grid; y++) {
            for (int x = 0; x < grid; x++) {
                for (int k = 0; k < nc; k++) {
                    double a = s[2 * ((y * grid + x) * nc + k)];
                    double b = s[2 * ((((grid - y) % grid) * grid + (grid - x) % grid) * nc + k)];
                    double c = s[2 * ((y * grid + (grid - x) % grid) * nc + k)];
                    assertEquals(a, b, 1e-12 * maxRe);
                    assertEquals(a, c, 1e-12 * maxRe);
                }
            }
        }
    }

    @Test
    void spectrumBitIdenticalAcrossNp() {
        int grid = 16;
        double[] one = spectrum(grid, 1);
        for (int np : new int[] {3, 4}) {
            assertArrayEquals(one, spectrum(grid, np), "np = " + np);
        }
    }

    @Test
    void deconvolutionFactorAtKnownMode() {
        int grid = 16;
        int nc = grid / 2 + 1;
        double[][] s = ThreadCommunicator.map(1, c -> new double[][] {
            PmNonperiodic.create(c, grid / 2, true).kernelSpectrum(),
            PmNonperiodic.create(c, grid / 2, false).kernelSpectrum()}).get(0);
        double[] dec = s[0];
        double[] raw = s[1];
        // (kx, ky, kz) = (1, 0, 0): transposed position y = 0, x = 1, z = 0.
        int ip = 2 * ((0 * grid + 1) * nc + 0);
        double f = Math.PI / grid;
        double sinc = Math.sin(f) / f;
        double factor = Math.pow(1 / sinc, 4);
        assertTrue(Math.abs(raw[ip]) > 0);
        assertEquals(factor, dec[ip] / raw[ip], 1e-13 * factor);
        // The k = 0 mode is not deconvolved.
        assertEquals(raw[0], dec[0]);
        assertEquals(raw[1], dec[1]);
    }
}
