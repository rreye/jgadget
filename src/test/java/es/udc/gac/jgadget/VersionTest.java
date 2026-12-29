// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

class VersionTest {

    @Test
    void stringContainsNameAndVersion() {
        assertEquals("jgadget 1.0.0", Version.string());
    }
}
