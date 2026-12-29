// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.fft;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.comm.ThreadCommunicator;
import java.time.Duration;
import java.util.Arrays;
import org.junit.jupiter.api.Test;

class SlabTransposeTest {

    private static final int[][] CASES = {
        {8, 8, 3}, {4, 8, 4}, {8, 4, 3}, {2, 2, 3}, {4, 4, 8}, {6, 6, 4}, {5, 7, 2}, {1, 6, 3}, {7, 1, 3},
    };

    /** Identifiable value of double {@code j} of the element at global position {@code (x, y)}. */
    private static double value(int x, int y, int j) {
        return (x * 1000.0 + y) * 8.0 + j;
    }

    private static int workSize(int nx, int ny, int rank, int np, int elem) {
        int lnx = SlabLayout.range(nx, rank, np).local();
        int lny = SlabLayout.range(ny, rank, np).local();
        return Math.max(1, Math.max(lnx * ny, nx * lny)) * elem;
    }

    @Test
    void forwardMovesEveryElement() {
        for (int[] cs : CASES) {
            int nx = cs[0];
            int ny = cs[1];
            int np = cs[2];
            for (int elem : new int[] {1, 6}) {
                String what = "nx=" + nx + " ny=" + ny + " np=" + np + " elem=" + elem;
                ThreadCommunicator.run(np, Duration.ofSeconds(10), c -> {
                    int r = c.rank();
                    SlabLayout.Range rx = SlabLayout.range(nx, r, np);
                    SlabLayout.Range ry = SlabLayout.range(ny, r, np);
                    int size = workSize(nx, ny, r, np, elem);
                    double[] data = new double[size];
                    double[] work = new double[size];
                    Arrays.fill(data, Double.NaN);
                    for (int xl = 0; xl < rx.local(); xl++) {
                        for (int y = 0; y < ny; y++) {
                            for (int j = 0; j < elem; j++) {
                                data[(xl * ny + y) * elem + j] = value(rx.start() + xl, y, j);
                            }
                        }
                    }
                    new SlabTranspose(c, nx, ny, elem).forward(data, work);
                    for (int yl = 0; yl < ry.local(); yl++) {
                        for (int x = 0; x < nx; x++) {
                            for (int j = 0; j < elem; j++) {
                                assertEquals(value(x, yl + ry.start(), j), data[(yl * nx + x) * elem + j],
                                        what + " rank=" + r + " yl=" + yl + " x=" + x + " j=" + j);
                            }
                        }
                    }
                });
            }
        }
    }

    @Test
    void backwardInvertsForward() {
        for (int[] cs : CASES) {
            int nx = cs[0];
            int ny = cs[1];
            int np = cs[2];
            for (int elem : new int[] {1, 6}) {
                String what = "nx=" + nx + " ny=" + ny + " np=" + np + " elem=" + elem;
                ThreadCommunicator.run(np, Duration.ofSeconds(10), c -> {
                    int r = c.rank();
                    SlabLayout.Range rx = SlabLayout.range(nx, r, np);
                    int size = workSize(nx, ny, r, np, elem);
                    double[] data = new double[size];
                    double[] work = new double[size];
                    for (int xl = 0; xl < rx.local(); xl++) {
                        for (int y = 0; y < ny; y++) {
                            for (int j = 0; j < elem; j++) {
                                data[(xl * ny + y) * elem + j] = Math.sin(value(rx.start() + xl, y, j));
                            }
                        }
                    }
                    double[] original = data.clone();
                    SlabTranspose t = new SlabTranspose(c, nx, ny, elem);
                    t.forward(data, work);
                    t.backward(data, work);
                    int used = rx.local() * ny * elem;
                    for (int i = 0; i < used; i++) {
                        assertEquals(Double.doubleToLongBits(original[i]), Double.doubleToLongBits(data[i]),
                                what + " rank=" + r + " index=" + i);
                    }
                });
            }
        }
    }

    @Test
    void emptyRanksStillParticipate() {
        ThreadCommunicator.run(8, Duration.ofSeconds(10), c -> {
            int r = c.rank();
            double[] data = new double[workSize(4, 4, r, 8, 1)];
            double[] work = new double[data.length];
            SlabTranspose t = new SlabTranspose(c, 4, 4, 1);
            t.forward(data, work);
            t.backward(data, work);
        });
    }

    @Test
    void rejectsTooSmallBuffers() {
        ThreadCommunicator.run(1, Duration.ofSeconds(10), c -> {
            SlabTranspose t = new SlabTranspose(c, 4, 6, 2);
            IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                    () -> t.forward(new double[48], new double[47]));
            assertTrue(e.getMessage().contains("48"), e.getMessage());
            assertThrows(IllegalArgumentException.class, () -> t.backward(new double[47], new double[48]));
        });
    }

    @Test
    void rejectsSameArrayForDataAndWork() {
        ThreadCommunicator.run(1, Duration.ofSeconds(10), c -> {
            SlabTranspose t = new SlabTranspose(c, 4, 6, 2);
            double[] both = new double[48];
            IllegalArgumentException e1 = assertThrows(IllegalArgumentException.class,
                    () -> t.forward(both, both));
            assertTrue(e1.getMessage().contains("distinct"), e1.getMessage());
            assertThrows(IllegalArgumentException.class, () -> t.backward(both, both));
        });
    }
}
