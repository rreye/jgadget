// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.domain;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.particles.Particles;
import java.util.Random;
import org.junit.jupiter.api.Test;

class PeanoOrderTest {

    private static Particles make(int n, int idBase) {
        Particles p = Particles.allocate(n, 0);
        p.setCounts(n, 0);
        for (int i = 0; i < n; i++) {
            p.id()[i] = idBase + i;
            p.mass()[i] = 10.0 + (idBase + i);
            for (int d = 0; d < 3; d++) {
                p.pos()[3 * i + d] = (idBase + i) * 3.0 + d;
            }
        }
        return p;
    }

    private static void checkData(Particles p, int n) {
        for (int i = 0; i < n; i++) {
            int id = p.id()[i];
            assertEquals(10.0 + id, p.mass()[i]);
            for (int d = 0; d < 3; d++) {
                assertEquals(id * 3.0 + d, p.pos()[3 * i + d]);
            }
        }
    }

    @Test
    void sortsByKey() {
        int n = 10000;
        Random r = new Random(42);
        Particles p = make(n, 0);
        long[] keys = new long[n];
        for (int i = 0; i < n; i++) {
            keys[i] = r.nextLong() & ((1L << 54) - 1);
        }
        long[] orig = keys.clone();
        PeanoOrder.reorder(p, n, keys);
        for (int i = 1; i < n; i++) {
            assertTrue(keys[i - 1] <= keys[i]);
        }
        checkData(p, n);
        for (int i = 0; i < n; i++) {
            assertEquals(orig[p.id()[i]], keys[i]);
        }
    }

    @Test
    void equalKeysKeepPreviousOrder() {
        Particles p = make(3, 0);
        p.id()[0] = 7;
        p.id()[1] = 3;
        p.id()[2] = 9;
        long[] keys = {5, 5, 5};
        PeanoOrder.reorder(p, 3, keys);
        assertArrayEquals(new int[] {7, 3, 9}, new int[] {p.id()[0], p.id()[1], p.id()[2]});
    }

    @Test
    void manyDuplicateKeysAreStable() {
        int n = 2000;
        Random r = new Random(1);
        Particles p = make(n, 0);
        long[] keys = new long[n];
        for (int i = 0; i < n; i++) {
            keys[i] = (r.nextInt(10) + 1) * 1_000_000_007L;
        }
        long[] orig = keys.clone();
        PeanoOrder.reorder(p, n, keys);
        for (int i = 1; i < n; i++) {
            assertTrue(keys[i - 1] <= keys[i]);
            if (keys[i - 1] == keys[i]) {
                assertTrue(p.id()[i - 1] < p.id()[i]);
            }
        }
        checkData(p, n);
        for (int i = 0; i < n; i++) {
            assertEquals(orig[p.id()[i]], keys[i]);
        }
    }

    @Test
    void alreadySortedIsUnchanged() {
        Particles p = make(50, 0);
        long[] keys = new long[50];
        for (int i = 0; i < 50; i++) {
            keys[i] = i * 3L;
        }
        long[] k0 = keys.clone();
        PeanoOrder.reorder(p, 50, keys);
        assertArrayEquals(k0, keys);
        for (int i = 0; i < 50; i++) {
            assertEquals(i, p.id()[i]);
        }
        checkData(p, 50);
    }

    @Test
    void rejectsPartialNWithGas() {
        Particles p = Particles.allocate(4, 2);
        p.setCounts(4, 2);
        assertThrows(IllegalArgumentException.class, () -> PeanoOrder.reorder(p, 3, new long[4]));
    }

    /** Gas particle with id g has entropy 100+g, hydroAccel[k] = 1000+10g+k, so data can be checked. */
    private static Particles makeGas(int nGas, int n) {
        Particles p = Particles.allocate(n, nGas);
        p.setCounts(n, nGas);
        for (int i = 0; i < n; i++) {
            p.id()[i] = i;
            p.mass()[i] = 10.0 + i;
            if (i < nGas) {
                p.entropy()[i] = 100.0 + i;
                p.numNgb()[i] = 7.0 + i;
                for (int k = 0; k < 3; k++) {
                    p.hydroAccel()[3 * i + k] = 1000.0 + 10 * i + k;
                    p.rot()[3 * i + k] = 2000.0 + 10 * i + k;
                }
            }
        }
        return p;
    }

    private static void checkGas(Particles p) {
        for (int i = 0; i < p.count(); i++) {
            int id = p.id()[i];
            assertEquals(10.0 + id, p.mass()[i]);
            if (i < p.gasCount()) {
                assertTrue(id < p.gasCount(), "gas particle left the gas block");
                assertEquals(100.0 + id, p.entropy()[i]);
                assertEquals(7.0 + id, p.numNgb()[i]);
                for (int k = 0; k < 3; k++) {
                    assertEquals(1000.0 + 10 * id + k, p.hydroAccel()[3 * i + k]);
                    assertEquals(2000.0 + 10 * id + k, p.rot()[3 * i + k]);
                }
            } else {
                assertTrue(id >= p.gasCount(), "non-gas particle entered the gas block");
            }
        }
    }

    @Test
    void gasBlockSortedSeparately() {
        int nGas = 300;
        int n = 1000;
        Random r = new Random(7);
        Particles p = makeGas(nGas, n);
        long[] keys = new long[n];
        for (int i = 0; i < n; i++) {
            // Non-gas keys are deliberately smaller than gas keys: blocks must not interleave.
            keys[i] = i < nGas ? (1L << 40) + (r.nextLong() & ((1L << 30) - 1)) : r.nextLong() & ((1L << 30) - 1);
        }
        long[] orig = keys.clone();
        PeanoOrder.reorder(p, n, keys);
        for (int i = 1; i < nGas; i++) {
            assertTrue(keys[i - 1] <= keys[i]);
        }
        for (int i = nGas + 1; i < n; i++) {
            assertTrue(keys[i - 1] <= keys[i]);
        }
        for (int i = 0; i < n; i++) {
            assertEquals(orig[p.id()[i]], keys[i]);
        }
        checkGas(p);
        assertEquals(nGas, p.gasCount());
    }

    @Test
    void stableOnTiesInGasBlock() {
        int nGas = 500;
        int n = 800;
        Random r = new Random(3);
        Particles p = makeGas(nGas, n);
        long[] keys = new long[n];
        for (int i = 0; i < n; i++) {
            keys[i] = r.nextInt(5) + 1;
        }
        PeanoOrder.reorder(p, n, keys);
        for (int i = 1; i < n; i++) {
            if (i != nGas && keys[i - 1] == keys[i]) {
                assertTrue(p.id()[i - 1] < p.id()[i], "tie not stable at " + i);
            }
        }
        checkGas(p);
    }

    @Test
    void emptyAndSingle() {
        Particles p = make(1, 5);
        long[] keys = {9};
        PeanoOrder.reorder(p, 0, keys);
        PeanoOrder.reorder(p, 1, keys);
        assertEquals(5, p.id()[0]);
        assertEquals(9, keys[0]);
    }

    @Test
    void reordersOnlyFirstN() {
        Particles p = make(6, 0);
        long[] keys = {3, 2, 1, 0, 100, -1 + 1};
        PeanoOrder.reorder(p, 4, keys);
        assertArrayEquals(new int[] {3, 2, 1, 0, 4, 5},
                new int[] {p.id()[0], p.id()[1], p.id()[2], p.id()[3], p.id()[4], p.id()[5]});
        assertArrayEquals(new long[] {0, 1, 2, 3, 100, 0}, keys);
    }

    @Test
    void keysAreAlignedAfterReorder() {
        Particles p = make(5, 0);
        long[] keys = {40, 10, 30, 20, 0};
        PeanoOrder.reorder(p, 5, keys);
        assertArrayEquals(new long[] {0, 10, 20, 30, 40}, keys);
        assertArrayEquals(new int[] {4, 1, 3, 2, 0},
                new int[] {p.id()[0], p.id()[1], p.id()[2], p.id()[3], p.id()[4]});
    }
}
