// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.app;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.io.GadgetHeader;
import es.udc.gac.jgadget.io.SnapshotWriter;
import es.udc.gac.jgadget.particles.Particles;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Random;

/** Synthetic initial conditions with gas for the app tests, and the parameters to run them. */
public final class GasTestIcs {

    public static final int N_GAS = 300;
    public static final int N_HALO = 200;
    public static final int N_TOTAL = N_GAS + N_HALO;
    /** Gas and halo softening of the synthetic runs (galaxy.param has SofteningGas 0). */
    public static final String SOFTENING = "0.05";

    private GasTestIcs() {
    }

    /**
     * Writes {@code dir/gasic_000}: {@link #N_GAS} gas particles (IDs 1..N_GAS, U = 1 + 0.01*id) and
     * {@link #N_HALO} halo particles, at distinct seeded pseudo-random positions inside the unit sphere, with
     * small velocities; the gas and halo masses go to the MASS block.
     */
    public static Path write(Path dir) throws IOException {
        Particles p = Particles.allocate(N_TOTAL, N_GAS);
        p.setCounts(N_TOTAL, N_GAS);
        Random rnd = new Random(20261119L);
        for (int i = 0; i < N_TOTAL; i++) {
            p.type()[i] = (byte) (i < N_GAS ? 0 : 1);
            p.id()[i] = i + 1;
            p.mass()[i] = (i < N_GAS ? 1.0 : 2.0) / N_TOTAL * (1 + 0.1 * rnd.nextDouble());
            double x;
            double y;
            double z;
            do {
                x = 2 * rnd.nextDouble() - 1;
                y = 2 * rnd.nextDouble() - 1;
                z = 2 * rnd.nextDouble() - 1;
            } while (x * x + y * y + z * z > 1);
            p.pos()[3 * i] = x;
            p.pos()[3 * i + 1] = y;
            p.pos()[3 * i + 2] = z;
            for (int k = 0; k < 3; k++) {
                p.vel()[3 * i + k] = 0.1 * rnd.nextGaussian();
            }
            if (i < N_GAS) {
                p.entropy()[i] = 1 + 0.01 * p.id()[i];
            }
        }
        SnapshotWriter.write(dir, "gasic", 0, 1, 1, new GadgetHeader(), p);
        return dir.resolve("gasic_000");
    }

    /** galaxy.param reading {@code ic}, with gas softenings and room for the gas on every rank. */
    public static Parameters params(Path ic) throws Exception {
        return ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.InitCondFile, ic.toString())
                .withOverride(Param.SofteningGas, SOFTENING)
                .withOverride(Param.SofteningGasMaxPhys, SOFTENING)
                .withOverride(Param.SofteningHalo, SOFTENING)
                .withOverride(Param.SofteningHaloMaxPhys, SOFTENING)
                .withOverride(Param.PartAllocFactor, "3")
                .withOverride(Param.BufferSize, "4");
    }
}
