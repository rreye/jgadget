// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (timestep.c, advance_and_find_timesteps), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.integrate;

/**
 * Receives the velocity kick of each kicked particle so that the tree nodes containing it can be
 * kicked too while the tree is reused ({@code Extnodes[no].vs += dv * m / M} in
 * {@code advance_and_find_timesteps}). Whether the tree is reused is decided by the receiver.
 */
@FunctionalInterface
public interface NodeKicker {

    /** No-op receiver, for runs without a reused tree. */
    NodeKicker NONE = (i, dvx, dvy, dvz) -> { };

    /** Particle {@code i} was kicked by {@code (dvx, dvy, dvz)}. */
    void kick(int i, double dvx, double dvy, double dvz);
}
