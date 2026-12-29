// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.comm;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.time.Duration;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.TimeUnit;

import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

@Timeout(value = 60, unit = TimeUnit.SECONDS)
class ThreadCommunicatorTest {

    /** Short deadlock timeout used by the deadlock tests. */
    private static final Duration ONE_SECOND = Duration.ofSeconds(1);

    /**
     * Bound on how long an expected failure may take: generous for loaded machines, yet far below the 30 s
     * deadlock timeout of the tests that must fail without the detector.
     */
    private static final double BOUND_SECONDS = 10.0;

    /** Contract runs fail fast instead of waiting for the 60 s default. */
    private static final Duration CONTRACT_TIMEOUT = Duration.ofSeconds(10);

    private abstract static class Contract extends CommunicatorContract {
        @Override
        void runRanks(int np, RankBody body) {
            ThreadCommunicator.run(np, CONTRACT_TIMEOUT, body::run);
        }
    }

    @Nested
    class Np1 extends Contract {
        @Override
        int np() {
            return 1;
        }
    }

    @Nested
    class Np2 extends Contract {
        @Override
        int np() {
            return 2;
        }
    }

    @Nested
    class Np3 extends Contract {
        @Override
        int np() {
            return 3;
        }
    }

    @Nested
    class Np8 extends Contract {
        @Override
        int np() {
            return 8;
        }
    }

    /** Runs {@code body} expecting failure and returns the exception together with the elapsed time. */
    private static CommException failing(int np, Duration timeout, ThreadCommunicator.RankBody body,
                                         double maxSeconds) {
        long t0 = System.nanoTime();
        CommException e = assertThrows(CommException.class, () -> ThreadCommunicator.run(np, timeout, body));
        double secs = (System.nanoTime() - t0) * 1e-9;
        assertTrue(secs < maxSeconds, "took " + secs + " s");
        return e;
    }

    @Test
    void ssendNeedsMatchingRecv() {
        CommException e = failing(2, ONE_SECOND, c -> {
            byte[] b = new byte[4];
            c.ssend(b, 0, 4, 1 - c.rank(), 0);
            c.recv(b, 0, 4, 1 - c.rank(), 0);
        }, BOUND_SECONDS);
        String m = e.getMessage();
        assertTrue(m.contains("deadlock"), m);
        assertTrue(m.contains("rank 0 blocked in ssend(dest=1, tag=0"), m);
        assertTrue(m.contains("rank 1 blocked in ssend(dest=0, tag=0"), m);
    }

    @Test
    void sendIsEagerUpTo64KiB() {
        ThreadCommunicator.run(2, ONE_SECOND, c -> {
            byte[] s = new byte[65536];
            byte[] r = new byte[65536];
            Arrays.fill(s, (byte) c.rank());
            c.send(s, 0, s.length, 1 - c.rank(), 0);
            assertEquals(65536, c.recv(r, 0, r.length, 1 - c.rank(), 0));
            assertEquals((byte) (1 - c.rank()), r[65535]);
        });
    }

    @Test
    void sendAbove64KiBIsRendezvous() {
        CommException e = failing(2, ONE_SECOND, c -> {
            byte[] b = new byte[65537];
            c.send(b, 0, b.length, 1 - c.rank(), 0);
            c.recv(b, 0, b.length, 1 - c.rank(), 0);
        }, BOUND_SECONDS);
        assertTrue(e.getMessage().contains("rank 1 blocked in send(dest=0, tag=0, n=65537)"), e.getMessage());
    }

    @Test
    void recvFromFinishedRankIsDeadlock() {
        CommException e = failing(3, ONE_SECOND, c -> {
            if (c.rank() == 2) {
                c.recv(new byte[1], 0, 1, 1, 7);
            }
        }, BOUND_SECONDS);
        String m = e.getMessage();
        assertTrue(m.contains("rank 2 blocked in recv(src=1, tag=7)"), m);
        assertTrue(m.contains("rank 1 finished"), m);
    }

    @Test
    void slowRankIsNotADeadlock() {
        ThreadCommunicator.run(2, Duration.ofMillis(200), c -> {
            if (c.rank() == 0) {
                long end = System.nanoTime() + 500_000_000L;
                while (System.nanoTime() < end) {
                    Thread.onSpinWait(); // computing, not communicating
                }
            }
            c.barrier();
        });
    }

    @Test
    void sendrecvPairsXor() {
        ThreadCommunicator.run(8, ONE_SECOND, c -> {
            int r = c.rank();
            for (int mask : new int[] {1, 2, 4}) {
                int peer = r ^ mask;
                byte[] in = new byte[8];
                byte[] out = {(byte) r, (byte) mask, (byte) (r * mask)};
                assertEquals(3, c.sendrecv(out, 0, 3, peer, mask, in, 2, 6, peer, mask));
                assertArrayEquals(new byte[] {(byte) peer, (byte) mask, (byte) (peer * mask)},
                        Arrays.copyOfRange(in, 2, 5));
            }
        });
    }

    @Test
    void firstExceptionAbortsOthers() {
        CommException e = failing(4, Duration.ofSeconds(30), c -> {
            if (c.rank() == 1) {
                throw new IllegalStateException("boom");
            }
            c.barrier();
        }, BOUND_SECONDS);
        assertInstanceOf(IllegalStateException.class, e.getCause());
        assertEquals("boom", e.getCause().getMessage());
        assertTrue(e.getMessage().contains("rank 1"), e.getMessage());
    }

    @Test
    void othersFailWithCommExceptionAfterAbort() {
        boolean[] sawCommException = new boolean[3];
        failing(3, Duration.ofSeconds(30), c -> {
            if (c.rank() == 0) {
                throw new IllegalStateException("boom");
            }
            try {
                c.recv(new byte[1], 0, 1, 0, 0);
            } catch (CommException expected) {
                sawCommException[c.rank()] = true;
                throw expected;
            }
        }, BOUND_SECONDS);
        assertTrue(sawCommException[1] && sawCommException[2]);
    }

    @Test
    void abortStopsEveryone() {
        CommException e = failing(3, Duration.ofSeconds(30), c -> {
            if (c.rank() == 2) {
                c.abort(5);
            }
            c.allreduce(new int[1], new int[1], 1, ReduceOp.SUM);
        }, BOUND_SECONDS);
        assertTrue(e.getMessage().contains("rank 2"), e.getMessage());
        assertTrue(e.getCause().getMessage().contains("abort(5)"), e.getCause().getMessage());
    }

    @Test
    void npNotPowerOfTwoCollectives() {
        ThreadCommunicator.run(3, ONE_SECOND, c -> {
            int[] counts = {0, 5, 2};
            int[] displs = {0, 0, 5};
            byte[] mine = new byte[counts[c.rank()]];
            Arrays.fill(mine, (byte) (10 + c.rank()));
            byte[] out = new byte[7];
            c.allgatherv(mine, mine.length, out, counts, displs);
            assertArrayEquals(new byte[] {11, 11, 11, 11, 11, 12, 12}, out);
        });
    }

    @Test
    void tagsDoNotCross() {
        ThreadCommunicator.run(2, ONE_SECOND, c -> {
            if (c.rank() == 0) {
                c.send(new byte[] {1}, 0, 1, 1, 1);
                c.send(new byte[] {2}, 0, 1, 1, 2);
                c.send(new byte[] {3}, 0, 1, 1, 1);
                c.send(new byte[] {4}, 0, 1, 1, 2);
            } else {
                byte[] b = new byte[1];
                c.recv(b, 0, 1, 0, 2);
                assertEquals(2, b[0]);
                c.recv(b, 0, 1, 0, 2);
                assertEquals(4, b[0]);
                c.recv(b, 0, 1, 0, 1);
                assertEquals(1, b[0]);
                c.recv(b, 0, 1, 0, 1);
                assertEquals(3, b[0]);
            }
        });
    }

    @Test
    void truncationIsAnError() {
        CommException e = failing(2, Duration.ofSeconds(30), c -> {
            if (c.rank() == 0) {
                c.send(new byte[4], 0, 4, 1, 0);
            } else {
                c.recv(new byte[3], 0, 3, 0, 0);
            }
        }, BOUND_SECONDS);
        assertTrue(e.getCause().getMessage().contains("truncated"), e.getCause().getMessage());
    }

    @Test
    void unreceivedMessageIsAnError() {
        CommException e = assertThrows(CommException.class, () -> ThreadCommunicator.run(2, ONE_SECOND, c -> {
            if (c.rank() == 0) {
                c.send(new byte[2], 0, 2, 1, 9);
            }
        }));
        assertTrue(e.getMessage().contains("from 0 to 1 with tag 9"), e.getMessage());
    }

    @Test
    void mismatchedCollectivesFail() {
        CommException e = failing(2, Duration.ofSeconds(30), c -> {
            if (c.rank() == 0) {
                c.barrier();
            } else {
                c.bcast(new int[1], 0, 1, 0);
            }
        }, BOUND_SECONDS);
        assertTrue(e.getCause().getMessage().contains("mismatch"), e.getCause().getMessage());
    }

    @Test
    void allreduceRejectsAliasedBuffers() {
        ThreadCommunicator.run(2, ONE_SECOND, c -> {
            int[] a = new int[2];
            assertThrows(IllegalArgumentException.class, () -> c.allreduce(a, a, 2, ReduceOp.SUM));
            c.barrier();
        });
    }

    @Test
    void invalidRanksAndTagsAreRejected() {
        ThreadCommunicator.run(2, ONE_SECOND, c -> {
            byte[] b = new byte[1];
            assertThrows(IllegalArgumentException.class, () -> c.send(b, 0, 1, 2, 0));
            assertThrows(IllegalArgumentException.class, () -> c.send(b, 0, 1, -1, 0));
            assertThrows(IllegalArgumentException.class, () -> c.send(b, 0, 1, 0, -1));
            assertThrows(IllegalArgumentException.class, () -> c.recv(b, 0, 1, 2, 0));
            assertThrows(IllegalArgumentException.class, () -> c.bcast(b, 0, 1, 2));
            assertThrows(IllegalArgumentException.class,
                    () -> c.reduce(new double[1], new double[1], 1, ReduceOp.SUM, -1));
            c.barrier();
        });
    }

    @Test
    void mapReturnsResultsInRankOrder() {
        List<Integer> out = ThreadCommunicator.map(3, c -> {
            int[] s = new int[1];
            c.allreduce(new int[] {c.rank()}, s, 1, ReduceOp.SUM);
            return 10 * c.rank() + s[0];
        });
        assertEquals(List.of(3, 13, 23), out);
    }

    @Test
    void sendToSelfIsEager() {
        ThreadCommunicator.run(1, ONE_SECOND, c -> {
            byte[] r = new byte[2];
            c.send(new byte[] {5, 6}, 0, 2, 0, 3);
            assertEquals(2, c.recv(r, 0, 2, 0, 3));
            assertArrayEquals(new byte[] {5, 6}, r);
        });
    }

    @Test
    void invalidWorldIsRejected() {
        assertThrows(IllegalArgumentException.class, () -> ThreadCommunicator.run(0, c -> { }));
        assertThrows(IllegalArgumentException.class, () -> ThreadCommunicator.run(1, Duration.ZERO, c -> { }));
    }

    @Test
    void errorsArePropagated() {
        CommException e = assertThrows(CommException.class, () -> ThreadCommunicator.run(2, ONE_SECOND, c -> {
            if (c.rank() == 1) {
                throw new AssertionError("bad");
            }
        }));
        assertInstanceOf(AssertionError.class, e.getCause());
    }
}
