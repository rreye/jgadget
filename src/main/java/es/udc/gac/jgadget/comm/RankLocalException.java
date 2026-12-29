// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.comm;

/**
 * Unchecked failure that the calling rank alone detects inside a collective section, where the other ranks may be
 * waiting for it in a communication call (a broken invariant, i.e. a bug). It cannot be reported collectively:
 * the program prints it on the failing rank and aborts the world, as C's {@code endrun} with a non-zero code
 * ({@code MPI_Abort}).
 */
public class RankLocalException extends RuntimeException {

    private static final long serialVersionUID = 1L;

    /**
     * Creates an exception with a message.
     *
     * @param message description of the failure
     */
    public RankLocalException(String message) {
        super(message);
    }
}
