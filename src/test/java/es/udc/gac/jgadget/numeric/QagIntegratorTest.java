// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.numeric;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

class QagIntegratorTest {

    @Test
    void polynomialExact() {
        double r = QagIntegrator.integrate(x -> Math.pow(x, 5), 0, 1, 0, 1e-10, 1000);
        assertEquals(1.0 / 6, r, 1e-15);
    }

    @Test
    void peakedFunction() {
        double expected = 10 * (Math.atan(7) + Math.atan(3));
        double r = QagIntegrator.integrate(x -> 1 / ((x - 0.3) * (x - 0.3) + 0.01), 0, 1, 0, 1e-12, 1000);
        assertEquals(expected, r, expected * 1e-10);
    }

    @Test
    void throwsWhenLimitTooSmall() {
        assertThrows(IntegrationException.class,
                () -> QagIntegrator.integrate(x -> 1 / ((x - 0.3) * (x - 0.3) + 1e-6), 0, 1, 0, 1e-12, 2));
    }
}
