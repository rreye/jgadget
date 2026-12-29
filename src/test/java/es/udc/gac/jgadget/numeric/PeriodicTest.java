// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (forcetree.c: NEAREST; ngb.c: NGB_PERIODIC_X), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.numeric;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

class PeriodicTest {

    @Test
    void nearestMapsToTheClosestImage() {
        assertEquals(-40, Periodic.nearest(60, 100, 50));
        assertEquals(40, Periodic.nearest(-60, 100, 50));
        assertEquals(50, Periodic.nearest(50, 100, 50));
        assertEquals(-50, Periodic.nearest(-50, 100, 50));
    }
}
