// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.fft;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

class FftTestDataTest {

    /** Values computed independently with Python integers (arithmetic modulo 2^64). */
    @Test
    void pinnedValues() {
        assertEquals(0x1.ec98e1b790666p-1, FftTestData.input(4, 4, 4, 0));
        assertEquals(0x1.043a374acfb50p-1, FftTestData.input(4, 4, 4, 1));
        assertEquals(0x1.473cb479957a0p-2, FftTestData.input(4, 4, 4, 123456789012345L));
    }

    @Test
    void indexIsRowMajor() {
        assertEquals(0L, FftTestData.index(8, 4, 16, 0, 0, 0));
        assertEquals((3L * 4 + 2) * 16 + 5, FftTestData.index(8, 4, 16, 3, 2, 5));
    }
}
