// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (predict.c: move_particles), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.sph;

import static es.udc.gac.jgadget.units.PhysicalConstants.GAMMA;

import es.udc.gac.jgadget.cosmology.DriftKickTables;
import es.udc.gac.jgadget.cosmology.Timeline;
import es.udc.gac.jgadget.integrate.SyncPoint;
import es.udc.gac.jgadget.particles.Particles;
import java.util.function.DoubleSupplier;

/**
 * The gas part of {@code move_particles} (predict.c:56-75): the predicted velocity, density, smoothing length and
 * pressure of every gas particle, active or not, drifted from {@code ti0} to {@code ti1}. The position update and
 * the tree update belong to {@link SyncPoint#drift}. After {@link #enablePm} ({@code PMGRID}) the long-range
 * acceleration {@code GravPM} is added to {@code GravAccel} in the velocity prediction.
 *
 * <p>A zero-length drift ({@code ti0 == ti1}) still recomputes {@code Pressure} and applies the
 * {@code MinGasHsml} floor, as C does.
 *
 * <p>The loop runs over the indices {@code [0, p.gasCount())}: it relies on the gas-first invariant of
 * {@link Particles} (the gas particles of a rank always occupy those indices, as {@code SphP[i]} with
 * {@code i < N_gas} in C). The code that moves particles keeps it: {@code ParticleExchange} replaces a leaving gas
 * particle by the last gas particle and writes arriving gas at {@code N_gas}, and {@code PeanoOrder} sorts the gas
 * block and the rest separately. Not thread safe; no allocation per call.
 */
public final class GasDrift implements SyncPoint.GasHook {

    private final Particles p;
    private final Timeline timeline;
    private final DriftKickTables tables;
    private final DoubleSupplier minGasHsml;
    /** Whether {@code GravPM} enters the velocity prediction ({@code PMGRID}). */
    private boolean pm;

    /**
     * @param tables drift/kick tables; only used (and required) when the timeline is comoving
     * @param minGasHsml {@code All.MinGasHsml}, read at every {@link #drift}
     */
    public GasDrift(Particles p, Timeline timeline, DriftKickTables tables, DoubleSupplier minGasHsml) {
        if (timeline.comoving() && tables == null) {
            throw new IllegalArgumentException("comoving integration needs drift/kick tables");
        }
        this.p = p;
        this.timeline = timeline;
        this.tables = tables;
        this.minGasHsml = minGasHsml;
    }

    /** Adds the long-range force to the velocity prediction (predict.c:60-63). Call before the first drift. */
    public void enablePm() {
        pm = true;
    }

    @Override
    public void drift(int ti0, int ti1, double dtDrift) {
        final double dtGravkick;
        final double dtHydrokick;
        if (timeline.comoving()) {
            dtGravkick = tables.gravKickFactor(ti0, ti1);
            dtHydrokick = tables.hydroKickFactor(ti0, ti1);
        } else {
            dtGravkick = dtDrift;
            dtHydrokick = dtDrift;
        }
        final double timebaseInterval = timeline.timebaseInterval();
        final double floor = minGasHsml.getAsDouble();
        final double[] velPred = p.velPred();
        final double[] gravAccel = p.gravAccel();
        final double[] hydroAccel = p.hydroAccel();
        final double[] density = p.density();
        final double[] divVel = p.divVel();
        final double[] hsml = p.hsml();
        final double[] entropy = p.entropy();
        final double[] dtEntropy = p.dtEntropy();
        final double[] pressure = p.pressure();
        final int[] tiBeg = p.tiBegStep();
        final int[] tiEnd = p.tiEndStep();

        final double[] gravPm = p.gravPM();

        final int n = p.gasCount();
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < 3; j++) {
                final int k = 3 * i + j;
                if (pm) {
                    velPred[k] += (gravAccel[k] + gravPm[k]) * dtGravkick + hydroAccel[k] * dtHydrokick;
                } else {
                    velPred[k] += gravAccel[k] * dtGravkick + hydroAccel[k] * dtHydrokick;
                }
            }
            density[i] *= Math.exp(-divVel[i] * dtDrift);
            hsml[i] *= Math.exp(0.333333333333 * divVel[i] * dtDrift);

            if (hsml[i] < floor) {
                hsml[i] = floor;
            }

            // integer midpoint: truncates before the conversion to double, as in C
            final double dtEntr = (ti1 - (tiBeg[i] + tiEnd[i]) / 2) * timebaseInterval;

            pressure[i] = (entropy[i] + dtEntropy[i] * dtEntr) * Math.pow(density[i], GAMMA);
        }
    }
}
