// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (read_ic.c: read_ic, read_file, distribute_file), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.io;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import es.udc.gac.jgadget.io.DistributeFile.Layout;
import org.junit.jupiter.api.Test;

class DistributeFileTest {

    @Test
    void oneFileGoesToRankZeroWithAllTasks() {
        for (int r = 0; r < 4; r++) {
            assertEquals(new Layout(0, 0, 3), DistributeFile.of(r, 4, 1));
        }
    }

    @Test
    void fourFilesFourTasks() {
        for (int r = 0; r < 4; r++) {
            assertEquals(new Layout(r, r, r), DistributeFile.of(r, 4, 4));
        }
    }

    /**
     * read_ic.c:724-757 by hand, distribute_file(3, 0, 0, 3): ntask = 4,
     * filesleft = (int) ((double) (4 / 2) / 4 * 3) = (int) 1.5 = 1, filesright = 2, tasksleft = tasksright = 2.
     * Left: distribute_file(1, 0, 0, 1) gives ranks 0 and 1 (file 0, master 0, last 1).
     * Right: distribute_file(2, 1, 2, 3): ntask = 2, filesleft = (int) (1.0 / 2 * 2) = 1, tasksleft = 1, so
     * rank 2 gets (1, 2, 2) and rank 3 gets (2, 3, 3).
     */
    @Test
    void threeFilesFourTasksSplitsGroups() {
        assertEquals(new Layout(0, 0, 1), DistributeFile.of(0, 4, 3));
        assertEquals(new Layout(0, 0, 1), DistributeFile.of(1, 4, 3));
        assertEquals(new Layout(1, 2, 2), DistributeFile.of(2, 4, 3));
        assertEquals(new Layout(2, 3, 3), DistributeFile.of(3, 4, 3));
    }

    /**
     * distribute_file(3, 0, 0, 4): ntask = 5, filesleft = (int) (2.0 / 5 * 3) = (int) 1.2 = 1, tasksleft = 2:
     * ranks 0..1 read file 0. Right: distribute_file(2, 1, 2, 4): ntask = 3, filesleft = (int) (1.0 / 3 * 2) = 0,
     * clamped to 1; tasksleft = 1: rank 2 alone reads file 1, ranks 3..4 read file 2.
     */
    @Test
    void threeFilesFiveTasksClampsFilesLeft() {
        assertEquals(new Layout(0, 0, 1), DistributeFile.of(0, 5, 3));
        assertEquals(new Layout(0, 0, 1), DistributeFile.of(1, 5, 3));
        assertEquals(new Layout(1, 2, 2), DistributeFile.of(2, 5, 3));
        assertEquals(new Layout(2, 3, 4), DistributeFile.of(3, 5, 3));
        assertEquals(new Layout(2, 3, 4), DistributeFile.of(4, 5, 3));
    }

    @Test
    void layoutRejectsMoreFilesThanTasks() {
        assertThrows(IllegalArgumentException.class, () -> DistributeFile.of(0, 2, 3));
        assertThrows(IllegalArgumentException.class, () -> DistributeFile.of(0, 2, 0));
        assertThrows(IllegalArgumentException.class, () -> DistributeFile.of(2, 2, 1));
        assertThrows(IllegalArgumentException.class, () -> DistributeFile.of(-1, 2, 1));
    }
}
