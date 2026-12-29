// SPDX-License-Identifier: GPL-3.0-or-later
// Mirrors the error conditions of GSL 2.8 gsl_integration_qag.
package es.udc.gac.jgadget.numeric;

/** Thrown when {@link QagIntegrator} cannot reach the requested tolerance (GSL would return an error code). */
public class IntegrationException extends RuntimeException {

    private static final long serialVersionUID = 1L;

    public IntegrationException(String message) {
        super(message);
    }
}
