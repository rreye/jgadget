// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.comm;

/** Element-wise reduction operations supported by {@link Communicator}. */
public enum ReduceOp {
    /** Sum of the contributions. */
    SUM,
    /** Minimum of the contributions. */
    MIN,
    /** Maximum of the contributions. */
    MAX
}
