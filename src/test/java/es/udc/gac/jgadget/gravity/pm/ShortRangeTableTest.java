// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.gravity.pm;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import java.io.IOException;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

class ShortRangeTableTest {

    @Test
    void lengthIsNtab() {
        assertEquals(1000, ShortRangeTable.NTAB);
        assertEquals(ShortRangeTable.NTAB, ShortRangeTable.force().length);
    }

    @Test
    void matchesGlibcBitForBit() throws IOException {
        List<Integer> ref = new ArrayList<>();
        for (String line : Files.readAllLines(TestResources.path("pm/shortrange_table_glibc.txt"))) {
            if (line.isBlank() || line.startsWith("#")) {
                continue;
            }
            ref.add((int) Long.parseLong(line.trim(), 16));
        }
        assertEquals(ShortRangeTable.NTAB, ref.size(), "reference entries");
        float[] t = ShortRangeTable.force();
        for (int i = 0; i < t.length; i++) {
            int got = Float.floatToRawIntBits(t[i]);
            assertEquals(ref.get(i).intValue(), got,
                    "entry " + i + ": got " + Integer.toHexString(got) + " (" + t[i] + "), glibc "
                            + Integer.toHexString(ref.get(i)));
        }
    }

    @Test
    void endpoints() {
        float[] t = ShortRangeTable.force();
        assertEquals(1.0f, t[0]);
        // at u = 2.9985: erfc(u) + 2u/sqrt(pi) exp(-u^2) = 4.44e-4 (the glibc reference agrees)
        assertTrue(t[ShortRangeTable.NTAB - 1] < 5e-4f, "last entry " + t[ShortRangeTable.NTAB - 1]);
    }

    @Test
    void returnsFreshArray() {
        float[] a = ShortRangeTable.force();
        float[] b = ShortRangeTable.force();
        assertNotSame(a, b);
        a[0] = -1.0f;
        assertEquals(1.0f, ShortRangeTable.force()[0]);
    }
}
