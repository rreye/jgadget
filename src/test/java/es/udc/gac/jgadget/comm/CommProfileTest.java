// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.comm;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class CommProfileTest {

    @Test
    void countsCallsAndBytesAndKeepsTheResults(@TempDir Path dir) throws Exception {
        List<List<String>> lines = ThreadCommunicator.map(2, c -> {
            CommProfile p = CommProfile.of(c, true);
            Communicator q = p.proxy();
            double[] sum = new double[3];
            q.allreduce(new double[] {1, 2, 3}, sum, 3, ReduceOp.SUM);
            q.allreduce(new double[] {1, 2, 3}, sum, 3, ReduceOp.SUM);
            assertArrayEquals(new double[] {2, 4, 6}, sum);
            byte[] r = new byte[100];
            int other = 1 - q.rank();
            assertEquals(70 + other, q.sendrecv(new byte[100], 0, 70 + q.rank(), other, 1, r, 0, 100, other, 1));
            q.barrier();
            Path f = dir.resolve("p" + q.rank());
            try {
                p.write(f);
                return Files.readAllLines(f);
            } catch (java.io.IOException e) {
                throw new java.io.UncheckedIOException(e);
            }
        });
        for (int rank = 0; rank < 2; rank++) {
            List<String> l = lines.get(rank);
            assertEquals(4, l.size());
            assertTrue(l.get(1).startsWith("allreduce\t?\t2\t48\t"), l.get(1));
            assertTrue(l.get(2).startsWith("barrier\t?\t1\t0\t"), l.get(2));
            assertTrue(l.get(3).startsWith("sendrecv\t?\t1\t" + (70 + rank) + "\t"), l.get(3));
        }
    }

    @Test
    void sizeClasses() {
        assertArrayEquals(new int[] {0, 1, 1, 2, 2, 3, 15},
                new int[] {CommProfile.sizeClass(0), CommProfile.sizeClass(1), CommProfile.sizeClass(3),
                    CommProfile.sizeClass(4), CommProfile.sizeClass(15), CommProfile.sizeClass(16),
                    CommProfile.sizeClass(Long.MAX_VALUE)});
    }

    @Test
    void exceptionsAreThoseOfTheCommunicator() {
        Communicator q = CommProfile.of(new SerialCommunicator(), false).proxy();
        assertThrows(IllegalArgumentException.class, () -> q.bcast(new byte[1], 0, 5, 0));
    }
}
