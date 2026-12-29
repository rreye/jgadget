// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.particles;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.lang.reflect.Array;
import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

class ParticlesTest {

    @Test
    void maxPartUsesIntegerDivision() {
        assertEquals(24000, Particles.maxPart(1.6, 60000, 4));
        assertEquals(3, Particles.maxPart(1.5, 10, 4));
    }

    @Test
    void setCountsBeyondCapacityThrows() {
        Particles p = Particles.allocate(10, 4);
        assertThrows(IllegalArgumentException.class, () -> p.setCounts(11, 0));
        assertThrows(IllegalArgumentException.class, () -> p.setCounts(10, 5));
        assertThrows(IllegalArgumentException.class, () -> p.setCounts(3, 4));
        assertThrows(IllegalArgumentException.class, () -> p.setCounts(-1, 0));
        assertThrows(IllegalArgumentException.class, () -> p.setCounts(3, -1));
        p.setCounts(10, 4);
        assertEquals(10, p.count());
        assertEquals(4, p.gasCount());
        assertEquals(10, p.capacity());
        assertEquals(4, p.sphCapacity());
    }

    @Test
    void swapMovesAllFields() {
        Particles p = Particles.allocate(5, 3);
        p.setCounts(5, 3);
        fill(p, 0, 1.0);
        fill(p, 2, 2.0);
        p.swap(0, 2);
        check(p, 0, 2.0);
        check(p, 2, 1.0);
    }

    @Test
    void gravPMStartsAtZero() {
        Particles p = Particles.allocate(5, 2);
        assertEquals(15, p.gravPM().length);
        for (double v : p.gravPM()) {
            assertEquals(0.0, v);
        }
    }

    @Test
    void swapKeepsGravPMAligned() {
        Particles p = Particles.allocate(5, 3);
        p.setCounts(5, 3);
        for (int i = 0; i < 5; i++) {
            for (int k = 0; k < 3; k++) {
                p.gravPM()[3 * i + k] = 100.0 * (i + 1) + k;
            }
        }
        p.swap(0, 2); // gas with gas
        p.swap(3, 4); // non-gas with non-gas
        int[] expectedOwner = {2, 1, 0, 4, 3};
        for (int i = 0; i < 5; i++) {
            for (int k = 0; k < 3; k++) {
                assertEquals(100.0 * (expectedOwner[i] + 1) + k, p.gravPM()[3 * i + k], "slot " + i + " comp " + k);
            }
        }
    }

    @Test
    void swapMovesTimeStepAndTreeArrays() {
        Particles p = Particles.allocate(5, 0);
        p.setCounts(5, 0);
        p.tiBegStep()[1] = 11;
        p.tiEndStep()[1] = 12;
        p.gravCost()[1] = 1.5;
        p.oldAcc()[1] = 2.5;
        p.tiBegStep()[3] = 31;
        p.tiEndStep()[3] = 32;
        p.gravCost()[3] = 3.5;
        p.oldAcc()[3] = 4.5;
        p.swap(1, 3);
        assertEquals(31, p.tiBegStep()[1]);
        assertEquals(32, p.tiEndStep()[1]);
        assertEquals(3.5, p.gravCost()[1]);
        assertEquals(4.5, p.oldAcc()[1]);
        assertEquals(11, p.tiBegStep()[3]);
        assertEquals(12, p.tiEndStep()[3]);
        assertEquals(1.5, p.gravCost()[3]);
        assertEquals(2.5, p.oldAcc()[3]);
    }

    @Test
    void swapGasWithNonGasThrows() {
        Particles p = Particles.allocate(5, 3);
        p.setCounts(5, 3);
        assertThrows(IllegalArgumentException.class, () -> p.swap(0, 4));
        assertThrows(IllegalArgumentException.class, () -> p.swap(4, 1));
        p.swap(3, 4); // both non-gas: fine
    }

    @Test
    void vectorLayoutIsInterleaved() {
        Particles p = Particles.allocate(5, 0);
        p.setCounts(5, 0);
        p.pos()[3 * 2 + 1] = 7.5;
        p.swap(2, 4);
        assertEquals(7.5, p.pos()[3 * 4 + 1]);
        assertEquals(0.0, p.pos()[3 * 2 + 1]);
    }

    private static void fill(Particles p, int i, double s) {
        for (int k = 0; k < 3; k++) {
            p.pos()[3 * i + k] = s + 0.1 * k;
            p.vel()[3 * i + k] = s + 0.2 * k;
            p.gravAccel()[3 * i + k] = s + 0.3 * k;
        }
        p.mass()[i] = s * 10;
        p.id()[i] = (int) s * 100;
        p.type()[i] = (byte) s;
        if (i < p.gasCount()) {
            p.entropy()[i] = s * 3;
            p.density()[i] = s * 4;
            p.hsml()[i] = s * 5;
        }
    }

    private static void check(Particles p, int i, double s) {
        for (int k = 0; k < 3; k++) {
            assertEquals(s + 0.1 * k, p.pos()[3 * i + k]);
            assertEquals(s + 0.2 * k, p.vel()[3 * i + k]);
            assertEquals(s + 0.3 * k, p.gravAccel()[3 * i + k]);
        }
        assertEquals(s * 10, p.mass()[i]);
        assertEquals((int) s * 100, p.id()[i]);
        assertEquals((byte) s, p.type()[i]);
        assertEquals(s * 3, p.entropy()[i]);
        assertEquals(s * 4, p.density()[i]);
        assertEquals(s * 5, p.hsml()[i]);
    }

    @Test
    void swapRejectsOutOfRange() {
        Particles p = Particles.allocate(5, 2);
        p.setCounts(4, 2);
        assertThrows(IllegalArgumentException.class, () -> p.swap(-1, 2));
        assertThrows(IllegalArgumentException.class, () -> p.swap(2, -1));
        assertThrows(IllegalArgumentException.class, () -> p.swap(2, 4));
        assertThrows(IllegalArgumentException.class, () -> p.swap(4, 2));
        assertThrows(IllegalArgumentException.class, () -> p.swap(0, 5));
    }

    @Test
    void swapOfSameIndexIsNoop() {
        Particles p = Particles.allocate(5, 2);
        p.setCounts(4, 2);
        p.mass()[3] = 6.0;
        p.id()[3] = 42;
        p.swap(3, 3);
        assertEquals(6.0, p.mass()[3]);
        assertEquals(42, p.id()[3]);
    }

    /** Every gas field of slot {@code i}, scalars then vectors, as one list of arrays/strides. */
    private static double[][] scalars(Particles p) {
        return new double[][] {p.entropy(), p.density(), p.hsml(), p.pressure(), p.dtEntropy(), p.divVel(),
            p.curlVel(), p.dhsmlDensityFactor(), p.maxSignalVel(), p.left(), p.right(), p.numNgb()};
    }

    private static double[][] vectors(Particles p) {
        return new double[][] {p.hydroAccel(), p.velPred(), p.rot()};
    }

    private static void fillSph(Particles p, int i, double s) {
        double[][] sc = scalars(p);
        for (int f = 0; f < sc.length; f++) {
            sc[f][i] = s * 100 + f;
        }
        double[][] ve = vectors(p);
        for (int f = 0; f < ve.length; f++) {
            for (int k = 0; k < 3; k++) {
                ve[f][3 * i + k] = s * 1000 + 10 * f + k;
            }
        }
    }

    private static void checkSph(Particles p, int i, double s) {
        double[][] sc = scalars(p);
        for (int f = 0; f < sc.length; f++) {
            assertEquals(s * 100 + f, sc[f][i], "scalar field " + f);
        }
        double[][] ve = vectors(p);
        for (int f = 0; f < ve.length; f++) {
            for (int k = 0; k < 3; k++) {
                assertEquals(s * 1000 + 10 * f + k, ve[f][3 * i + k], "vector field " + f);
            }
        }
    }

    @Test
    void swapPermutesEverySphField() {
        Particles p = Particles.allocate(6, 4);
        p.setCounts(6, 4);
        assertEquals(4, p.entropy().length);
        assertEquals(12, p.hydroAccel().length);
        assertEquals(12, p.velPred().length);
        assertEquals(12, p.rot().length);
        fillSph(p, 0, 1);
        fillSph(p, 3, 2);
        p.swap(0, 3);
        checkSph(p, 0, 2);
        checkSph(p, 3, 1);
    }

    @Test
    void swapGasWithNonGasStillRejected() {
        Particles p = Particles.allocate(6, 4);
        p.setCounts(6, 4);
        fillSph(p, 3, 7);
        assertThrows(IllegalArgumentException.class, () -> p.swap(3, 4));
        assertThrows(IllegalArgumentException.class, () -> p.swap(5, 0));
        checkSph(p, 3, 7);
    }

    @Test
    void copyGasCopiesAllFields() {
        Particles p = Particles.allocate(6, 4);
        p.setCounts(6, 4);
        fillSph(p, 1, 5);
        fillSph(p, 2, 9);
        p.copyGas(1, 2);
        checkSph(p, 2, 5);
        checkSph(p, 1, 5);
        assertThrows(IllegalArgumentException.class, () -> p.copyGas(1, 4));
        assertThrows(IllegalArgumentException.class, () -> p.copyGas(4, 1));
    }

    /** Every per-particle array of the store by reflection, so that a field added later is not forgotten here. */
    private static List<Object> arrays(Particles p) throws Exception {
        List<Object> all = new ArrayList<>();
        for (Field f : Particles.class.getDeclaredFields()) {
            if (f.getType().isArray() && !f.getType().getComponentType().isArray()) {
                f.setAccessible(true);
                all.add(f.get(p));
            }
        }
        return all;
    }

    private static byte[] state(Particles p) throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        p.writeState(new DataOutputStream(bytes));
        return bytes.toByteArray();
    }

    private static Particles read(byte[] state, int maxPart, int maxPartSph) throws IOException {
        DataInputStream in = new DataInputStream(new ByteArrayInputStream(state));
        Particles p = Particles.readState(in, maxPart, maxPartSph);
        assertEquals(0, in.available());
        return p;
    }

    /** Random bits in every field (NaNs with payload and negative zeros among them) come back in a larger store. */
    @Test
    void stateRoundTripKeepsEveryBit() throws Exception {
        // more than one block of StateIo
        int n = 9000;
        int gas = 8500;
        Particles p = Particles.allocate(n + 7, gas + 3);
        p.setCounts(n, gas);
        Random rnd = new Random(5);
        for (Object a : arrays(p)) {
            for (int i = 0; i < Array.getLength(a); i++) {
                if (a instanceof double[] d) {
                    d[i] = i % 100 == 0 ? -0.0 : i % 100 == 1 ? Double.longBitsToDouble(0x7ff8000000000123L)
                            : Double.longBitsToDouble(rnd.nextLong());
                } else if (a instanceof int[] k) {
                    k[i] = rnd.nextInt();
                } else {
                    ((byte[]) a)[i] = (byte) rnd.nextInt();
                }
            }
        }
        Particles q = read(state(p), 2 * n, 3 * gas);
        assertEquals(2 * n, q.capacity());
        assertEquals(3 * gas, q.sphCapacity());
        assertEquals(n, q.count());
        assertEquals(gas, q.gasCount());
        List<Object> want = arrays(p);
        List<Object> got = arrays(q);
        assertEquals(26, want.size());
        for (int f = 0; f < want.size(); f++) {
            int length = Array.getLength(want.get(f));
            int used = length == n + 7 ? n : length == 3 * (n + 7) ? 3 * n : length == gas + 3 ? gas : 3 * gas;
            for (int i = 0; i < used; i++) {
                if (want.get(f) instanceof double[] d) {
                    assertEquals(Double.doubleToRawLongBits(d[i]),
                            Double.doubleToRawLongBits(((double[]) got.get(f))[i]), "array " + f + " at " + i);
                } else {
                    assertEquals(Array.get(want.get(f), i), Array.get(got.get(f), i), "array " + f + " at " + i);
                }
            }
        }
    }

    /** A store with a different random value in every field of every particle. */
    private static Particles random(int count, int gasCount, long seed) throws Exception {
        Particles p = Particles.allocate(count + 3, gasCount + 2);
        p.setCounts(count, gasCount);
        Random rnd = new Random(seed);
        for (Object a : arrays(p)) {
            for (int i = 0; i < Array.getLength(a); i++) {
                if (a instanceof double[] d) {
                    d[i] = Double.longBitsToDouble(rnd.nextLong());
                } else if (a instanceof int[] n) {
                    n[i] = rnd.nextInt();
                } else {
                    ((byte[]) a)[i] = (byte) rnd.nextInt();
                }
            }
        }
        return p;
    }

    /** The reordering with one swap at a time that {@code permute} replaces: it walks each cycle of {@code order}. */
    private static void permuteWithSwaps(Particles p, int lo, int[] order) {
        int[] o = order.clone();
        for (int i = lo; i < lo + o.length; i++) {
            int j = i;
            while (o[j - lo] != i) {
                int src = o[j - lo];
                p.swap(j, src);
                o[j - lo] = j;
                j = src;
            }
            o[j - lo] = j;
        }
    }

    /** The orders of a range: identity, random, and sorted but for two places; the last two leave the ends alone. */
    private static List<int[]> orders(int lo, int n, Random rnd) {
        int[] identity = new int[n];
        for (int k = 0; k < n; k++) {
            identity[k] = lo + k;
        }
        int[] random = identity.clone();
        for (int k = n - 1; k > 0; k--) {
            int r = rnd.nextInt(k + 1);
            int t = random[k];
            random[k] = random[r];
            random[r] = t;
        }
        int[] nearly = identity.clone();
        if (n > 6) {
            nearly[2] = lo + n - 3;
            nearly[n - 3] = lo + 2;
        }
        return List.of(random, identity, nearly);
    }

    @Test
    void permuteMatchesSwaps() throws Exception {
        Random rnd = new Random(23);
        int count = 60;
        int gas = 25;
        Particles got = random(count, gas, 1);
        Particles want = random(count, gas, 1);
        // the ranges grow and shrink, so what an earlier call leaves in the scratch space must not matter
        int[][] ranges = {{0, gas}, {gas, count - gas}, {3, 9}, {gas + 4, 20}, {0, gas}, {gas, 0}, {count - 1, 1}};
        for (int[] range : ranges) {
            for (int[] order : orders(range[0], range[1], rnd)) {
                int[] before = order.clone();
                got.permute(range[0], order);
                permuteWithSwaps(want, range[0], order);
                assertArrayEquals(before, order, "order is only read");
                List<Object> a = arrays(want);
                List<Object> b = arrays(got);
                for (int f = 0; f < a.size(); f++) {
                    String what = "array " + f + ", range " + range[0] + " + " + range[1];
                    if (a.get(f) instanceof double[] d) {
                        for (int i = 0; i < d.length; i++) {
                            assertEquals(Double.doubleToRawLongBits(d[i]),
                                    Double.doubleToRawLongBits(((double[]) b.get(f))[i]), what + " at " + i);
                        }
                    } else {
                        for (int i = 0; i < Array.getLength(a.get(f)); i++) {
                            assertEquals(Array.get(a.get(f), i), Array.get(b.get(f), i), what + " at " + i);
                        }
                    }
                }
            }
        }
    }

    @Test
    void permuteRejectsMixedRange() throws Exception {
        Particles p = random(10, 4, 2);
        byte[] before = state(p);
        assertThrows(IllegalArgumentException.class, () -> p.permute(3, new int[] {4, 3})); // gas and not gas
        assertThrows(IllegalArgumentException.class, () -> p.permute(-1, new int[] {0, -1}));
        assertThrows(IllegalArgumentException.class, () -> p.permute(8, new int[] {10, 9, 8})); // beyond count
        assertThrows(IllegalArgumentException.class, () -> p.permute(4, new int[] {5, 6})); // takes from outside
        assertThrows(IllegalArgumentException.class, () -> p.permute(5, new int[] {4, 5}));
        assertArrayEquals(before, state(p));
    }

    @Test
    void stateOfAnEmptyStore() throws Exception {
        Particles q = read(state(Particles.allocate(5, 2)), 0, 0);
        assertEquals(0, q.count());
        assertEquals(0, q.gasCount());
    }

    @Test
    void stateThatDoesNotFitIsRejected() throws Exception {
        Particles p = Particles.allocate(5, 3);
        p.setCounts(5, 3);
        byte[] state = state(p);
        assertEquals(5, read(state, 5, 3).count());
        String m = assertThrows(IOException.class, () -> read(state, 4, 3)).getMessage();
        assertEquals("PartAllocFactor is too small to load the restart file: it holds 5 particles, more than"
                + " MaxPart=4", m);
        m = assertThrows(IOException.class, () -> read(state, 5, 2)).getMessage();
        assertEquals("PartAllocFactor is too small to load the restart file: it holds 3 gas particles, more than"
                + " MaxPartSph=2", m);
    }
}
