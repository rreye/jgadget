// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.fft;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;
import org.junit.jupiter.api.Test;

class Radix2FftTest {

    private static double[] randomComplex(int n, long seed) {
        Random rnd = new Random(seed);
        double[] a = new double[2 * n];
        for (int i = 0; i < a.length; i++) {
            a[i] = rnd.nextDouble() * 2.0 - 1.0;
        }
        return a;
    }

    /**
     * Independent O(n^2) reference. The twiddle index is reduced modulo n in integer arithmetic so
     * that the argument of sin/cos stays in [0, 2 pi); it shares no code with the kernel.
     */
    static double[] directDft(double[] in, int n, boolean forward) {
        double[] out = new double[2 * n];
        double sign = forward ? -1.0 : 1.0;
        for (int k = 0; k < n; k++) {
            double sr = 0.0;
            double si = 0.0;
            for (int j = 0; j < n; j++) {
                double ang = sign * 2.0 * Math.PI * (((long) j * k) % n) / n;
                double c = Math.cos(ang);
                double s = Math.sin(ang);
                sr += in[2 * j] * c - in[2 * j + 1] * s;
                si += in[2 * j] * s + in[2 * j + 1] * c;
            }
            out[2 * k] = sr;
            out[2 * k + 1] = si;
        }
        return out;
    }

    private static double maxAbs(double[] a) {
        double m = 0.0;
        for (double v : a) {
            m = Math.max(m, Math.abs(v));
        }
        return m;
    }

    private static double maxDiff(double[] a, double[] b) {
        double m = 0.0;
        for (int i = 0; i < a.length; i++) {
            m = Math.max(m, Math.abs(a[i] - b[i]));
        }
        return m;
    }

    @Test
    void matchesDirectDft() {
        for (int n : new int[] {2, 4, 8, 16, 64}) {
            for (boolean forward : new boolean[] {true, false}) {
                double[] in = randomComplex(n, 1234L + n);
                double[] ref = directDft(in, n, forward);
                double[] a = in.clone();
                Radix2Fft.of(n).transform(a, 0, 1, forward);
                assertTrue(maxDiff(a, ref) <= 1e-13 * maxAbs(ref),
                        "n=" + n + " forward=" + forward + " err=" + maxDiff(a, ref));
            }
        }
    }

    @Test
    void strideAndOffsetTouchOnlyTheLine() {
        int n = 8;
        int stride = 3;
        int off = 1;
        double[] line = randomComplex(n, 99L);
        double[] big = randomComplex(n * stride, 7L);
        double[] orig = big.clone();
        for (int j = 0; j < n; j++) {
            big[2 * (off + j * stride)] = line[2 * j];
            big[2 * (off + j * stride) + 1] = line[2 * j + 1];
            orig[2 * (off + j * stride)] = line[2 * j];
            orig[2 * (off + j * stride) + 1] = line[2 * j + 1];
        }
        Radix2Fft.of(n).transform(big, off, stride, true);
        double[] ref = directDft(line, n, true);
        for (int i = 0; i < big.length / 2; i++) {
            boolean onLine = i >= off && (i - off) % stride == 0 && (i - off) / stride < n;
            if (onLine) {
                int j = (i - off) / stride;
                assertTrue(Math.abs(big[2 * i] - ref[2 * j]) <= 1e-13 * maxAbs(ref));
                assertTrue(Math.abs(big[2 * i + 1] - ref[2 * j + 1]) <= 1e-13 * maxAbs(ref));
            } else {
                assertEquals(Double.doubleToRawLongBits(orig[2 * i]),
                        Double.doubleToRawLongBits(big[2 * i]), "re at " + i);
                assertEquals(Double.doubleToRawLongBits(orig[2 * i + 1]),
                        Double.doubleToRawLongBits(big[2 * i + 1]), "im at " + i);
            }
        }
    }

    @Test
    void roundTripScalesByN() {
        for (int n : new int[] {2, 4, 32, 256, 4096}) {
            double[] in = randomComplex(n, 555L + n);
            double[] a = in.clone();
            Radix2Fft fft = Radix2Fft.of(n);
            fft.transform(a, 0, 1, true);
            fft.transform(a, 0, 1, false);
            double[] expected = new double[a.length];
            for (int i = 0; i < a.length; i++) {
                expected[i] = n * in[i];
            }
            assertTrue(maxDiff(a, expected) <= 1e-14 * maxAbs(expected),
                    "n=" + n + " rel err=" + maxDiff(a, expected) / maxAbs(expected));
        }
    }

    @Test
    void impulseAndConstantAreExact() {
        for (int n : new int[] {2, 4, 8, 16, 64, 1024}) {
            Radix2Fft fft = Radix2Fft.of(n);
            double[] imp = new double[2 * n];
            imp[0] = 1.0;
            fft.transform(imp, 0, 1, true);
            for (int k = 0; k < n; k++) {
                assertTrue(imp[2 * k] == 1.0, "impulse re n=" + n + " k=" + k);
                assertTrue(imp[2 * k + 1] == 0.0, "impulse im n=" + n + " k=" + k);
            }
            double[] cst = new double[2 * n];
            for (int j = 0; j < n; j++) {
                cst[2 * j] = 1.0;
            }
            fft.transform(cst, 0, 1, true);
            assertTrue(cst[0] == (double) n, "constant DC n=" + n);
            assertTrue(cst[1] == 0.0, "constant DC im n=" + n);
            // Compared with == 0.0, not assertEquals(0.0, x): the butterflies may legitimately
            // produce -0.0, and assertEquals on doubles distinguishes the sign of zero.
            for (int k = 1; k < n; k++) {
                assertTrue(cst[2 * k] == 0.0, "constant re n=" + n + " k=" + k);
                assertTrue(cst[2 * k + 1] == 0.0, "constant im n=" + n + " k=" + k);
            }
        }
    }

    @Test
    void shiftedImpulseUsesExactQuarterTurnTwiddles() {
        // An impulse at j = n/4 transforms to exp(-+ i pi k / 2): 1, -+i, -1, +-i, ... exactly, as
        // long as the twiddle entries at the multiples of n/4 are exact (cos(pi/2) = 6e-17 is not).
        for (int n : new int[] {4, 8}) {
            for (boolean forward : new boolean[] {true, false}) {
                double[] a = new double[2 * n];
                a[2 * (n / 4)] = 1.0;
                Radix2Fft.of(n).transform(a, 0, 1, forward);
                double[] re = {1.0, 0.0, -1.0, 0.0};
                double[] im = {0.0, forward ? -1.0 : 1.0, 0.0, forward ? 1.0 : -1.0};
                for (int k = 0; k < n; k++) {
                    assertTrue(a[2 * k] == re[k % 4], "re n=" + n + " k=" + k + " " + a[2 * k]);
                    assertTrue(a[2 * k + 1] == im[k % 4], "im n=" + n + " k=" + k + " " + a[2 * k + 1]);
                }
            }
        }
    }

    /** Random values in [-1, 1), one in four of them a zero of either sign. */
    static double[] withSignedZeros(int length, Random rnd) {
        double[] a = new double[length];
        for (int i = 0; i < length; i++) {
            a[i] = rnd.nextInt(4) == 0 ? (rnd.nextBoolean() ? 0.0 : -0.0) : rnd.nextDouble() * 2.0 - 1.0;
        }
        return a;
    }

    @Test
    void blockIsBitIdenticalToSingleLines() {
        Random rnd = new Random(11);
        for (int n : new int[] {2, 4, 8, 128, 256}) {
            Radix2Fft fft = Radix2Fft.of(n);
            for (int lines : new int[] {0, 1, 3, Radix2Fft.BLOCK - 1, Radix2Fft.BLOCK}) {
                for (boolean forward : new boolean[] {true, false}) {
                    double[][] re = new double[n][Radix2Fft.BLOCK];
                    double[][] im = new double[n][Radix2Fft.BLOCK];
                    double[][] single = new double[lines][];
                    for (int b = 0; b < lines; b++) {
                        single[b] = withSignedZeros(2 * n, rnd);
                        for (int j = 0; j < n; j++) {
                            re[j][b] = single[b][2 * j];
                            im[j][b] = single[b][2 * j + 1];
                        }
                        fft.transform(single[b], 0, 1, forward);
                    }
                    fft.transformBlock(re, im, lines, forward);
                    for (int b = 0; b < lines; b++) {
                        for (int j = 0; j < n; j++) {
                            String what = "n=" + n + " lines=" + lines + " forward=" + forward + " line " + b
                                    + " at " + j;
                            assertEquals(Double.doubleToRawLongBits(single[b][2 * j]),
                                    Double.doubleToRawLongBits(re[j][b]), what + ", re");
                            assertEquals(Double.doubleToRawLongBits(single[b][2 * j + 1]),
                                    Double.doubleToRawLongBits(im[j][b]), what + ", im");
                        }
                    }
                }
            }
        }
    }

    @Test
    void rejectsBadLengths() {
        for (int n : new int[] {0, 1, 3, 6, -4}) {
            assertThrows(IllegalArgumentException.class, () -> Radix2Fft.of(n), "n=" + n);
        }
        assertEquals(2, Radix2Fft.of(2).length());
        for (int lines : new int[] {-1, Radix2Fft.BLOCK + 1}) {
            double[][] rows = new double[2][Radix2Fft.BLOCK + 1];
            assertThrows(IllegalArgumentException.class,
                    () -> Radix2Fft.of(2).transformBlock(rows, rows, lines, true), "lines=" + lines);
        }
    }
}
