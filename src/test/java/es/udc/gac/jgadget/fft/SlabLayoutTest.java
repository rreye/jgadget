// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.fft;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import es.udc.gac.jgadget.TestResources;
import java.io.IOException;
import java.nio.file.Files;
import java.util.List;
import org.junit.jupiter.api.Test;

class SlabLayoutTest {

    @Test
    void matchesFftwLocalSizesTable() throws IOException {
        List<String> lines = Files.readAllLines(TestResources.path("fft/local_sizes.txt"));
        int checked = 0;
        for (String line : lines) {
            if (line.isBlank() || line.startsWith("#")) {
                continue;
            }
            String[] f = line.trim().split("\\s+");
            int n = Integer.parseInt(f[0]);
            int np = Integer.parseInt(f[1]);
            int rank = Integer.parseInt(f[2]);
            String what = "n=" + n + " np=" + np + " rank=" + rank;
            SlabLayout.Range x = SlabLayout.range(n, rank, np);
            assertEquals(Integer.parseInt(f[3]), x.local(), "local_nx " + what);
            assertEquals(Integer.parseInt(f[4]), x.start(), "local_x_start " + what);
            SlabLayout.Range y = SlabLayout.range(n, rank, np); // ny == n
            assertEquals(Integer.parseInt(f[5]), y.local(), "local_ny " + what);
            assertEquals(Integer.parseInt(f[6]), y.start(), "local_y_start " + what);
            assertEquals(Long.parseLong(f[7]), SlabLayout.storageDoubles(n, n, n, rank, np),
                    "total_local_size " + what);
            checked++;
        }
        assertEquals(234, checked);
    }

    @Test
    void rangesPartitionTheIndexSpace() {
        for (int n = 1; n <= 40; n++) {
            for (int np = 1; np <= 20; np++) {
                int next = 0;
                for (int r = 0; r < np; r++) {
                    SlabLayout.Range range = SlabLayout.range(n, r, np);
                    if (range.local() == 0) {
                        assertEquals(0, range.start(), "empty start n=" + n + " np=" + np + " r=" + r);
                        continue;
                    }
                    assertEquals(next, range.start(), "contiguous n=" + n + " np=" + np + " r=" + r);
                    for (int i = range.start(); i < range.start() + range.local(); i++) {
                        assertEquals(r, SlabLayout.owner(i, n, np), "owner n=" + n + " np=" + np + " i=" + i);
                    }
                    next += range.local();
                }
                assertEquals(n, next, "coverage n=" + n + " np=" + np);
            }
        }
    }

    @Test
    void rejectsNonPositive() {
        assertThrows(IllegalArgumentException.class, () -> SlabLayout.blockSize(0, 1));
        assertThrows(IllegalArgumentException.class, () -> SlabLayout.blockSize(1, 0));
        assertThrows(IllegalArgumentException.class, () -> SlabLayout.range(0, 0, 1));
        assertThrows(IllegalArgumentException.class, () -> SlabLayout.range(4, 0, 0));
        assertThrows(IllegalArgumentException.class, () -> SlabLayout.owner(0, 0, 1));
        assertThrows(IllegalArgumentException.class, () -> SlabLayout.owner(0, 4, 0));
        assertThrows(IllegalArgumentException.class, () -> SlabLayout.storageDoubles(0, 4, 4, 0, 1));
        assertThrows(IllegalArgumentException.class, () -> SlabLayout.storageDoubles(4, 4, 4, 0, 0));
    }
}
