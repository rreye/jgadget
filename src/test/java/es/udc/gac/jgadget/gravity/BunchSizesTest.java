// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (allocate.c: allocate_commbuffers), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

/** The C bunch sizes of allocate.c for {@code BufferSize = 5}. */
class BunchSizesTest {

    @Test
    void matchesCForBufferSize5() {
        assertEquals(21845, BunchSizes.density(5));
        assertEquals(17246, BunchSizes.hydro(5));
        assertEquals(68984, BunchSizes.force(5, false));
        assertEquals(56986, BunchSizes.force(5, true));
        assertEquals(BunchSizes.force(5, true), BunchSizes.force(5));
    }
}
