// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.comm;

/** Unchecked failure of a communication operation (protocol misuse, transport error, abort). */
public class CommException extends RuntimeException {

    private static final long serialVersionUID = 1L;

    /**
     * Creates an exception with a message.
     *
     * @param message description of the failure
     */
    public CommException(String message) {
        super(message);
    }

    /**
     * Creates an exception with a message and a cause.
     *
     * @param message description of the failure
     * @param cause   underlying cause
     */
    public CommException(String message, Throwable cause) {
        super(message, cause);
    }
}
