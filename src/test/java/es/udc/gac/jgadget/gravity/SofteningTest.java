// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.gravity;

import static org.junit.jupiter.api.Assertions.assertEquals;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import org.junit.jupiter.api.Test;

class SofteningTest {

    private static Parameters galaxy() throws Exception {
        return ParameterFile.parse(TestResources.path("params/galaxy.param"));
    }

    @Test
    void newtonianTableEqualsParameters() throws Exception {
        Softening s = Softening.create(galaxy());
        s.update(0.0, false);
        assertEquals(1.0, s.table(1));
        assertEquals(0.4, s.table(2));
        assertEquals(0.0, s.table(0));
        assertEquals(2.8 * 0.4, s.force(2));
        assertEquals(2.8 * 1.0, s.force(1));
    }

    @Test
    void comovingCapsPhysicalSoftening() throws Exception {
        Parameters p = galaxy()
                .withOverride(Param.SofteningHalo, "1.0")
                .withOverride(Param.SofteningHaloMaxPhys, "0.3");
        Softening s = Softening.create(p);
        s.update(0.5, true);
        assertEquals(0.3 / 0.5, s.table(1));
        s.update(0.2, true);
        assertEquals(1.0, s.table(1));
    }

    @Test
    void minGasHsmlIsFractionalTimesGasForceSoftening() throws Exception {
        Parameters p = galaxy()
                .withOverride(Param.SofteningGas, "0.35")
                .withOverride(Param.MinGasHsmlFractional, "0.01");
        Softening s = Softening.create(p);
        assertEquals(0.01 * (2.8 * 0.35), s.minGasHsml(p));
        assertEquals(0.01 * s.force(0), s.minGasHsml(p));
    }
}
