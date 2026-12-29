// SPDX-License-Identifier: GPL-3.0-or-later
// Derived from Gadget-2 (accel.c, forcetree.c: force_update_hmax), (c) 2005 Volker Springel.
package es.udc.gac.jgadget.gravity;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.comm.RankLocalException;
import es.udc.gac.jgadget.comm.ThreadCommunicator;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import es.udc.gac.jgadget.domain.DomainDecomposition;
import es.udc.gac.jgadget.domain.TestDistributions;
import es.udc.gac.jgadget.io.IcLoader;
import es.udc.gac.jgadget.io.LoadedIcs;
import es.udc.gac.jgadget.particles.Particles;
import es.udc.gac.jgadget.timing.CpuTimers;
import es.udc.gac.jgadget.units.Units;
import java.time.Duration;
import org.junit.jupiter.api.Test;

class GravitySolverHmaxTest {

    private static final int NP = 2;

    private static void run(boolean withTimers, CpuTimers[] timers, boolean[] sawTree) throws Exception {
        Parameters gp = ParameterFile.parse(TestResources.path("params/lcdm_gas.param"))
                .withOverride(Param.InitCondFile, TestResources.path("ics/lcdm_gas_littleendian.dat").toString())
                .withOverride(Param.OutputListFilename, TestResources.path("params/outputs_lcdm_gas.txt").toString());
        Softening soft = Softening.create(gp);
        LoadedIcs g = IcLoader.load(gp);
        long tot = g.totNumPart();
        long totGas = g.totNumGas();
        double factor = gp.getDouble(Param.PartAllocFactor);
        ThreadCommunicator.run(NP, Duration.ofSeconds(60), c -> {
            Particles p = TestDistributions.subsetWithGas(g.particles(), TestDistributions.cStyle(g, c.rank(), NP),
                    Particles.maxPart(factor, tot, NP), Particles.maxPart(factor, totGas, NP));
            assertTrue(p.gasCount() > 0);
            DomainDecomposition d = new DomainDecomposition(c, gp, tot, totGas, null);
            CpuTimers t = withTimers ? new CpuTimers() : null;
            GravitySolver s = new GravitySolver(c, d, gp, Units.from(gp), soft, p, false, tot, t);
            assertNull(s.tree(), "no tree before the first pass");
            assertThrows(RankLocalException.class, s::updateHmax);
            s.initialDecomposition();
            s.computeAccelerations(0, 0.0);
            sawTree[c.rank()] = s.tree() != null;
            for (int i = 0; i < p.gasCount(); i++) {
                p.hsml()[i] = 1.0;
            }
            assertDoesNotThrow(s::updateHmax);
            assertEquals(1.0, s.tree().hmax()[0], "root hmax after updateHmax");
            timers[c.rank()] = t;
        });
    }

    @Test
    void updateHmaxChargesPredictTimer() throws Exception {
        CpuTimers[] timers = new CpuTimers[NP];
        boolean[] saw = new boolean[NP];
        run(true, timers, saw);
        for (int r = 0; r < NP; r++) {
            assertNotNull(timers[r]);
            assertTrue(saw[r]);
            assertTrue(timers[r].get(CpuTimers.Category.PREDICT) > 0, "rank " + r);
        }
    }

    @Test
    void nullTimersAreAccepted() throws Exception {
        run(false, new CpuTimers[NP], new boolean[NP]);
    }
}
