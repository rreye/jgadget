// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.units;

import static org.junit.jupiter.api.Assertions.assertEquals;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import org.junit.jupiter.api.Test;

class UnitsTest {

    private static final double TOL = 1e-14;

    private static Parameters galaxy() throws Exception {
        return ParameterFile.parse(TestResources.path("params/galaxy.param"));
    }

    private static void assertRel(double expected, double actual) {
        assertEquals(expected, actual, Math.abs(expected) * TOL);
    }

    @Test
    void galaxyUnits() throws Exception {
        Units u = Units.from(galaxy());
        assertRel(43007.10573170632, u.g());
        assertRel(0.100000001545942, u.hubble());
    }

    @Test
    void minEgySpecLcdm() throws Exception {
        Units u = Units.from(galaxy().withOverride(Param.MinGasTemp, "50"));
        assertRel(0.5076342221690782, u.minEgySpec());
    }

    /**
     * begrun.c:182-188 with the lcdm_gas units (UnitMass 1.989e43 g, UnitLength 3.085678e21 cm, UnitVelocity
     * 1e5 cm/s) and MinGasTemp = 50, worked out by hand, not by running the code:
     * <pre>
     *   meanweight = 4 / (1 + 3*0.76)         = 4 / 3.28 = 1.2195121951...   (1/meanweight = 0.82 exactly)
     *   1/GAMMA_MINUS1                        = 1 / (2/3) = 1.5
     *   BOLTZMANN / PROTONMASS                = 1.3806e-16 / 1.6726e-24 = 8.254214994619...e7
     *   MinEgySpec = 0.82 * 1.5 * 8.254214994619e7 * 50       = 5.0763422216907...e9   (erg/g)
     *   UnitMass/UnitEnergy = 1 / UnitVelocity^2 = 1e-10  (energy = mass*length^2/time^2 = mass*velocity^2)
     *   MinEgySpec = 5.0763422216907...e9 * 1e-10             = 0.50763422216907...
     * </pre>
     */
    @Test
    void minEgySpecMatchesBegrun() throws Exception {
        Parameters lcdm = ParameterFile.parse(TestResources.path("params/lcdm_gas.param"));
        assertEquals(50.0, lcdm.getDouble(Param.MinGasTemp));
        assertEquals(0.50763422216907808, Units.from(lcdm).minEgySpec(), 1e-14);
    }

    @Test
    void gravityConstantInternalOverrides() throws Exception {
        Units u = Units.from(galaxy().withOverride(Param.GravityConstantInternal, "1.0"));
        assertEquals(1.0, u.g());
    }
}
