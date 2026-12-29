// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.gravity.pm;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import java.io.IOException;
import java.nio.file.Files;
import java.util.List;
import org.junit.jupiter.api.Test;

class ErfcTest {

    private static final double MAX_ULP = 4.0;

    @Test
    void matchesGlibcWithinFourUlps() throws IOException {
        List<String> lines = Files.readAllLines(TestResources.path("pm/erfc_glibc.txt"));
        int points = 0;
        int exact = 0;
        double maxUlp = 0.0;
        double worstX = 0.0;
        for (String line : lines) {
            if (line.isBlank() || line.startsWith("#")) {
                continue;
            }
            String[] f = line.trim().split("\\s+");
            double x = Double.longBitsToDouble(Long.parseUnsignedLong(f[0], 16));
            double ref = Double.longBitsToDouble(Long.parseUnsignedLong(f[1], 16));
            double got = Erfc.erfc(x);
            points++;
            if (Double.doubleToRawLongBits(got) == Double.doubleToRawLongBits(ref)) {
                exact++;
                continue;
            }
            assertTrue(ref != 0.0 && !Double.isInfinite(ref) && !Double.isNaN(got),
                    "x=" + x + ": got " + got + ", glibc " + ref + " (must be exact)");
            double ulps = Math.abs(got - ref) / Math.ulp(ref);
            if (ulps > maxUlp) {
                maxUlp = ulps;
                worstX = x;
            }
        }
        System.out.println("erfc vs glibc: " + points + " points, " + exact + " exact matches, max "
                + maxUlp + " ulp (x=" + worstX + ")");
        assertTrue(points > 2000, "too few reference points: " + points);
        assertTrue(maxUlp <= MAX_ULP, "max error " + maxUlp + " ulp at x=" + worstX);
    }

    @Test
    void symmetry() {
        double tol = MAX_ULP * Math.ulp(2.0);
        for (int i = -5000; i <= 5000; i++) {
            double x = i / 1000.0;
            double sum = Erfc.erfc(x) + Erfc.erfc(-x);
            assertEquals(2.0, sum, tol, "x=" + x);
        }
    }

    @Test
    void specialValues() {
        assertEquals(1.0, Erfc.erfc(0.0));
        assertEquals(0.0, Erfc.erfc(Double.POSITIVE_INFINITY));
        assertEquals(2.0, Erfc.erfc(Double.NEGATIVE_INFINITY));
        assertTrue(Double.isNaN(Erfc.erfc(Double.NaN)));
        assertEquals(0.0, Erfc.erfc(30.0));
        assertEquals(2.0, Erfc.erfc(-30.0));
    }

    @Test
    void monotoneDecreasing() {
        int n = 5000;
        double prev = Erfc.erfc(-6.0);
        for (int i = 1; i < n; i++) {
            double x = -6.0 + 33.0 * i / (n - 1);
            double v = Erfc.erfc(x);
            assertTrue(v <= prev, "not monotone at x=" + x + ": " + v + " > " + prev);
            prev = v;
        }
    }
}
