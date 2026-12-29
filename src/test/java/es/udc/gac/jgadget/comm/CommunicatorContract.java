// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.comm;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import org.junit.jupiter.api.Test;

/**
 * Backend-independent contract of {@link Communicator}. Each backend subclasses this and
 * provides {@link #np()} and {@link #runRanks}; ranks must run concurrently. Point-to-point and
 * non-zero-root tests need at least two ranks and are skipped otherwise.
 */
abstract class CommunicatorContract {

    /** Body executed once per rank. */
    @FunctionalInterface
    interface RankBody {
        void run(Communicator c) throws Exception;
    }

    /** Number of ranks the contract tests use. */
    abstract int np();

    /** Runs {@code body} on every rank of a world of {@code np} ranks and rethrows failures. */
    abstract void runRanks(int np, RankBody body);

    @Test
    void rankAndSize() {
        runRanks(np(), c -> {
            assertEquals(np(), c.size());
            assertTrue(c.rank() >= 0 && c.rank() < np());
            c.barrier();
            assertTrue(c.wtime() >= 0);
        });
    }

    @Test
    void allreduceSumMinMax() {
        runRanks(np(), c -> {
            int p = c.size();
            int r = c.rank();
            int[] oi = new int[3];
            c.allreduce(new int[] {r + 1, 10 - r, r}, oi, 3, ReduceOp.SUM);
            assertArrayEquals(new int[] {p * (p + 1) / 2, 10 * p - p * (p - 1) / 2, p * (p - 1) / 2}, oi);
            c.allreduce(new int[] {r + 1, 10 - r, r}, oi, 3, ReduceOp.MIN);
            assertArrayEquals(new int[] {1, 10 - (p - 1), 0}, oi);
            c.allreduce(new int[] {r + 1, 10 - r, r}, oi, 3, ReduceOp.MAX);
            assertArrayEquals(new int[] {p, 10, p - 1}, oi);

            long big = 1L << 40;
            long[] ol = new long[3];
            c.allreduce(new long[] {big * (r + 1), -r, r}, ol, 3, ReduceOp.SUM);
            assertArrayEquals(new long[] {big * p * (p + 1) / 2, -(p * (p - 1) / 2), p * (p - 1) / 2}, ol);
            c.allreduce(new long[] {big * (r + 1), -r, r}, ol, 3, ReduceOp.MIN);
            assertArrayEquals(new long[] {big, -(p - 1), 0}, ol);
            c.allreduce(new long[] {big * (r + 1), -r, r}, ol, 3, ReduceOp.MAX);
            assertArrayEquals(new long[] {big * p, 0, p - 1}, ol);

            double[] od = new double[3];
            c.allreduce(new double[] {r + 0.5, -r, 2.0}, od, 3, ReduceOp.SUM);
            assertArrayEquals(new double[] {p * (p - 1) / 2.0 + 0.5 * p, -(p * (p - 1) / 2.0), 2.0 * p}, od, 0.0);
            c.allreduce(new double[] {r + 0.5, -r, 2.0}, od, 3, ReduceOp.MIN);
            assertArrayEquals(new double[] {0.5, -(p - 1), 2.0}, od, 0.0);
            c.allreduce(new double[] {r + 0.5, -r, 2.0}, od, 3, ReduceOp.MAX);
            assertArrayEquals(new double[] {p - 0.5, 0.0, 2.0}, od, 0.0);
        });
    }

    @Test
    void reduceToRoot() {
        runRanks(np(), c -> {
            double[] out = new double[] {-1, -1};
            c.reduce(new double[] {c.rank() + 1.0, 1.0}, out, 2, ReduceOp.SUM, 0);
            if (c.rank() == 0) {
                assertArrayEquals(new double[] {c.size() * (c.size() + 1) / 2.0, c.size()}, out, 0.0);
            }
        });
    }

    @Test
    void reduceIgnoresOutAtNonRoot() {
        runRanks(np(), c -> {
            boolean root = c.rank() == 0;
            int[] oi = root ? new int[2] : new int[0];
            c.reduce(new int[] {c.rank() + 1, 1}, oi, 2, ReduceOp.SUM, 0);
            double[] od = root ? new double[2] : new double[0];
            c.reduce(new double[] {c.rank() + 1.0, 1.0}, od, 2, ReduceOp.SUM, 0);
            if (root) {
                assertArrayEquals(new int[] {c.size() * (c.size() + 1) / 2, c.size()}, oi);
                assertArrayEquals(new double[] {c.size() * (c.size() + 1) / 2.0, c.size()}, od, 0.0);
            }
        });
    }

    @Test
    void bcastFromRoot() {
        runRanks(np(), c -> {
            byte[] b = new byte[6];
            int[] i = new int[6];
            double[] d = new double[6];
            if (c.rank() == 0) {
                for (int k = 0; k < 4; k++) {
                    b[1 + k] = (byte) (k + 7);
                    i[1 + k] = k + 70;
                    d[1 + k] = k + 0.25;
                }
            }
            c.bcast(b, 1, 4, 0);
            c.bcast(i, 1, 4, 0);
            c.bcast(d, 1, 4, 0);
            assertArrayEquals(new byte[] {0, 7, 8, 9, 10, 0}, b);
            assertArrayEquals(new int[] {0, 70, 71, 72, 73, 0}, i);
            assertArrayEquals(new double[] {0, 0.25, 1.25, 2.25, 3.25, 0}, d, 0.0);
        });
    }

    @Test
    void allgatherInRankOrder() {
        runRanks(np(), c -> {
            int[] out = new int[2 * c.size() + 1];
            c.allgather(new int[] {c.rank(), 100 + c.rank()}, 2, out);
            for (int r = 0; r < c.size(); r++) {
                assertEquals(r, out[2 * r]);
                assertEquals(100 + r, out[2 * r + 1]);
            }
        });
    }

    @Test
    void allgathervCountsAndDispls() {
        runRanks(np(), c -> {
            int p = c.size();
            int[] counts = new int[p];
            int[] displs = new int[p];
            int total = 0;
            for (int r = 0; r < p; r++) {
                counts[r] = r + 1;
                displs[r] = total + r; // one-byte gap between chunks
                total += counts[r];
            }
            byte[] mine = new byte[c.rank() + 1];
            java.util.Arrays.fill(mine, (byte) (c.rank() + 1));
            byte[] out = new byte[total + p];
            c.allgatherv(mine, mine.length, out, counts, displs);
            for (int r = 0; r < p; r++) {
                for (int k = 0; k < counts[r]; k++) {
                    assertEquals(r + 1, out[displs[r] + k]);
                }
            }
        });
    }

    @Test
    void rangeChecks() {
        runRanks(np(), c -> {
            byte[] b = new byte[4];
            int[] i = new int[4];
            long[] l = new long[4];
            double[] d = new double[4];
            for (int[] bad : new int[][] {{0, -1}, {-1, 1}, {3, 2}, {5, 0}, {0, 5}}) {
                int off = bad[0];
                int n = bad[1];
                assertThrows(IllegalArgumentException.class, () -> c.bcast(b, off, n, 0));
                assertThrows(IllegalArgumentException.class, () -> c.bcast(i, off, n, 0));
                assertThrows(IllegalArgumentException.class, () -> c.bcast(d, off, n, 0));
                assertThrows(IllegalArgumentException.class, () -> c.send(b, off, n, 0, 1));
                assertThrows(IllegalArgumentException.class, () -> c.ssend(b, off, n, 0, 1));
                assertThrows(IllegalArgumentException.class, () -> c.recv(b, off, n, 0, 1));
                assertThrows(IllegalArgumentException.class,
                        () -> c.sendrecv(b, off, n, 0, 1, b, 0, 1, 0, 1));
                assertThrows(IllegalArgumentException.class,
                        () -> c.sendrecv(b, 0, 1, 0, 1, b, off, n, 0, 1));
            }
            assertThrows(IllegalArgumentException.class, () -> c.allreduce(i, new int[4], -1, ReduceOp.SUM));
            assertThrows(IllegalArgumentException.class, () -> c.allreduce(i, new int[4], 5, ReduceOp.SUM));
            assertThrows(IllegalArgumentException.class, () -> c.allreduce(i, new int[2], 3, ReduceOp.SUM));
            assertThrows(IllegalArgumentException.class, () -> c.allreduce(l, new long[4], 5, ReduceOp.SUM));
            assertThrows(IllegalArgumentException.class, () -> c.allreduce(l, new long[2], 3, ReduceOp.SUM));
            assertThrows(IllegalArgumentException.class, () -> c.allreduce(d, new double[4], 5, ReduceOp.MAX));
            assertThrows(IllegalArgumentException.class, () -> c.allreduce(d, new double[2], 3, ReduceOp.MAX));
            assertThrows(IllegalArgumentException.class, () -> c.reduce(d, new double[4], 5, ReduceOp.SUM, 0));
            assertThrows(IllegalArgumentException.class, () -> c.reduce(d, new double[4], -1, ReduceOp.SUM, 0));
            assertThrows(IllegalArgumentException.class, () -> c.allgather(i, 5, new int[64]));
            assertThrows(IllegalArgumentException.class, () -> c.allgather(i, -1, new int[64]));
            assertThrows(IllegalArgumentException.class, () -> c.allgather(i, 4, new int[1]));
            int[] cnt = new int[c.size()];
            int[] dsp = new int[c.size()];
            java.util.Arrays.fill(cnt, 4);
            assertThrows(IllegalArgumentException.class, () -> c.allgatherv(b, 5, new byte[64], cnt, dsp));
            assertThrows(IllegalArgumentException.class, () -> c.allgatherv(b, -1, new byte[64], cnt, dsp));
            assertThrows(IllegalArgumentException.class, () -> c.allgatherv(b, 4, new byte[1], cnt, dsp));
        });
    }

    /** Payload above the 64 KiB eager limit of typical MPI implementations. */
    private static final int LARGE = 70_000;

    private static byte[] pattern(int n, int seed) {
        byte[] b = new byte[n];
        for (int k = 0; k < n; k++) {
            b[k] = (byte) (seed * 31 + k);
        }
        return b;
    }

    @Test
    void sendRecvPair() {
        assumeTrue(np() >= 2);
        runRanks(np(), c -> {
            if (c.rank() == 0) {
                c.send(new byte[] {9, 1, 2, 3, 9}, 1, 3, 1, 4);
            } else if (c.rank() == 1) {
                byte[] r = new byte[5];
                assertEquals(3, c.recv(r, 2, 3, 0, 4));
                assertArrayEquals(new byte[] {0, 0, 1, 2, 3}, r);
            }
        });
    }

    @Test
    void ssendRecvPair() {
        assumeTrue(np() >= 2);
        runRanks(np(), c -> {
            int last = c.size() - 1;
            if (c.rank() == last) {
                c.ssend(pattern(LARGE, 5), 0, LARGE, 0, 2);
            } else if (c.rank() == 0) {
                byte[] r = new byte[LARGE];
                assertEquals(LARGE, c.recv(r, 0, LARGE, last, 2));
                assertArrayEquals(pattern(LARGE, 5), r);
            }
        });
    }

    @Test
    void ringSendrecvLargerThanEagerLimit() {
        assumeTrue(np() >= 2);
        runRanks(np(), c -> {
            int p = c.size();
            int r = c.rank();
            int next = (r + 1) % p;
            int prev = (r + p - 1) % p;
            byte[] in = new byte[LARGE + 1];
            assertEquals(LARGE, c.sendrecv(pattern(LARGE, r), 0, LARGE, next, 6,
                    in, 1, LARGE, prev, 6));
            assertArrayEquals(pattern(LARGE, prev), java.util.Arrays.copyOfRange(in, 1, LARGE + 1));
        });
    }

    private static double[] doublePattern(int n, int seed) {
        double[] d = new double[n];
        for (int k = 0; k < n; k++) {
            d[k] = seed * 1000.0 + k * 0.125 - 3.0;
        }
        if (n >= 3) {
            d[0] = seed + 0.5;
            d[1] = -seed;
            d[2] = Math.PI;
        }
        return d;
    }

    @Test
    void sendrecvDoublesRing() {
        assumeTrue(np() >= 2);
        runRanks(np(), c -> {
            int p = c.size();
            int r = c.rank();
            int next = (r + 1) % p;
            int prev = (r + p - 1) % p;
            double[] in = new double[4];
            assertEquals(3, c.sendrecv(new double[] {r + 0.5, -r, Math.PI}, 0, 3, next, 8,
                    in, 1, 3, prev, 8));
            assertArrayEquals(new double[] {0, prev + 0.5, -prev, Math.PI}, in, 0.0);

            int n = 40_000;
            double[] big = new double[n + 2];
            assertEquals(n, c.sendrecv(doublePattern(n, r), 0, n, next, 9, big, 2, n, prev, 9));
            assertArrayEquals(doublePattern(n, prev), java.util.Arrays.copyOfRange(big, 2, n + 2), 0.0);
            assertEquals(0.0, big[0], 0.0);
            assertEquals(0.0, big[1], 0.0);
        });
    }

    @Test
    void sendrecvDoublesToSelf() {
        runRanks(np(), c -> {
            double[] s = {9.0, 1.5, -2.5, 3.25, 9.0};
            double[] r = new double[5];
            assertEquals(3, c.sendrecv(s, 1, 3, c.rank(), 12, r, 2, 3, c.rank(), 12));
            assertArrayEquals(new double[] {0, 0, 1.5, -2.5, 3.25}, r, 0.0);
        });
    }

    @Test
    void sendrecvDoublesZeroLength() {
        runRanks(np(), c -> {
            double[] r = {7.0};
            assertEquals(0, c.sendrecv(new double[0], 0, 0, c.rank(), 13, r, 1, 0, c.rank(), 13));
            assertEquals(7.0, r[0], 0.0);
        });
    }

    @Test
    void sendrecvDoublesTruncation() {
        runRanks(np(), c -> {
            double[] s = new double[4];
            double[] r = new double[4];
            assertThrows(CommException.class,
                    () -> c.sendrecv(s, 0, 4, c.rank(), 14, r, 0, 3, c.rank(), 14));
        });
    }

    @Test
    void recvReturnsActualCount() {
        assumeTrue(np() >= 2);
        runRanks(np(), c -> {
            if (c.rank() == 1) {
                c.send(new byte[] {4, 5}, 0, 2, 0, 0);
                c.ssend(new byte[0], 0, 0, 0, 0);
            } else if (c.rank() == 0) {
                byte[] r = new byte[10];
                assertEquals(2, c.recv(r, 0, 10, 1, 0));
                assertEquals(0, c.recv(r, 5, 5, 1, 0));
                assertArrayEquals(new byte[] {4, 5, 0, 0, 0, 0, 0, 0, 0, 0}, r);
            }
        });
    }

    @Test
    void bcastAndReduceWithNonZeroRoot() {
        assumeTrue(np() >= 2);
        runRanks(np(), c -> {
            int root = c.size() - 1;
            byte[] b = new byte[3];
            int[] i = new int[2];
            double[] d = new double[2];
            if (c.rank() == root) {
                b = new byte[] {1, 2, 3};
                i = new int[] {-7, 8};
                d = new double[] {0.5, -1.5};
            }
            c.bcast(b, 0, 3, root);
            c.bcast(i, 0, 2, root);
            c.bcast(d, 0, 2, root);
            assertArrayEquals(new byte[] {1, 2, 3}, b);
            assertArrayEquals(new int[] {-7, 8}, i);
            assertArrayEquals(new double[] {0.5, -1.5}, d, 0.0);

            double[] out = {-1, -1};
            c.reduce(new double[] {c.rank(), -c.rank()}, out, 2, ReduceOp.MAX, root);
            if (c.rank() == root) {
                assertArrayEquals(new double[] {root, 0.0}, out, 0.0);
            } else {
                assertArrayEquals(new double[] {-1, -1}, out, 0.0);
            }
        });
    }

    @Test
    void gatherIntRootsAtEveryRank() {
        for (int root : new int[] {0, np() - 1}) {
            runRanks(np(), c -> {
                int n = 3;
                int[] in = new int[n];
                for (int k = 0; k < n; k++) {
                    in[k] = c.rank() * 10 + k;
                }
                int[] out = new int[n * c.size()];
                java.util.Arrays.fill(out, -1);
                c.gather(in, n, out, root);
                for (int r = 0; r < c.size(); r++) {
                    for (int k = 0; k < n; k++) {
                        assertEquals(c.rank() == root ? r * 10 + k : -1, out[r * n + k]);
                    }
                }
            });
        }
    }

    @Test
    void gatherDoubleRootsAtEveryRank() {
        for (int root : new int[] {0, np() - 1}) {
            runRanks(np(), c -> {
                int n = 3;
                double[] in = new double[n];
                for (int k = 0; k < n; k++) {
                    in[k] = c.rank() * 10 + k;
                }
                double[] out = new double[n * c.size()];
                java.util.Arrays.fill(out, -1);
                c.gather(in, n, out, root);
                for (int r = 0; r < c.size(); r++) {
                    for (int k = 0; k < n; k++) {
                        assertEquals(c.rank() == root ? r * 10 + k : -1, out[r * n + k], 0.0);
                    }
                }
            });
        }
    }

    @Test
    void gatherAllowsShortOutOnNonRoot() {
        assumeTrue(np() >= 2);
        runRanks(np(), c -> {
            int[] out = c.rank() == 0 ? new int[c.size()] : new int[0];
            c.gather(new int[] {c.rank()}, 1, out, 0);
            if (c.rank() == 0) {
                for (int r = 0; r < c.size(); r++) {
                    assertEquals(r, out[r]);
                }
            }
        });
    }

    @Test
    void reduceIntSumMinMax() {
        runRanks(np(), c -> {
            int root = c.size() - 1;
            int r = c.rank();
            int[] in = {r + 1, 10 - r, r};
            for (ReduceOp op : ReduceOp.values()) {
                int[] out = {-1, -1, -1};
                c.reduce(in, out, 3, op, root);
                if (c.rank() == root) {
                    int np = c.size();
                    int[] expect = switch (op) {
                        case SUM -> new int[] {np * (np + 1) / 2, 10 * np - np * (np - 1) / 2, np * (np - 1) / 2};
                        case MIN -> new int[] {1, 10 - (np - 1), 0};
                        case MAX -> new int[] {np, 10, np - 1};
                    };
                    assertArrayEquals(expect, out);
                } else {
                    assertArrayEquals(new int[] {-1, -1, -1}, out);
                }
            }
        });
    }
}
