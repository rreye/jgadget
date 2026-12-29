// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.restart;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import es.udc.gac.jgadget.config.Param;
import es.udc.gac.jgadget.config.ParamType;
import es.udc.gac.jgadget.config.ParameterFile;
import es.udc.gac.jgadget.config.Parameters;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;
import org.junit.jupiter.api.Test;

class ResumeParametersTest {

    /** The parameters that a restart keeps, written out apart from the list in the code. */
    private static final Set<Param> KEPT = EnumSet.of(Param.InitCondFile, Param.Omega0, Param.OmegaBaryon,
            Param.OmegaLambda, Param.HubbleParam, Param.BoxSize, Param.PeriodicBoundariesOn,
            Param.TimeOfFirstSnapshot, Param.TimeBegin, Param.UnitVelocity_in_cm_per_s, Param.UnitLength_in_cm,
            Param.UnitMass_in_g, Param.ErrTolTheta, Param.MinGasHsmlFractional, Param.DesNumNgb,
            Param.ComovingIntegrationOn, Param.ICFormat, Param.SofteningHalo, Param.SofteningDisk,
            Param.SofteningBulge, Param.SofteningGas, Param.SofteningStars, Param.SofteningBndry,
            Param.SofteningHaloMaxPhys, Param.SofteningDiskMaxPhys, Param.SofteningBulgeMaxPhys,
            Param.SofteningGasMaxPhys, Param.SofteningStarsMaxPhys, Param.SofteningBndryMaxPhys,
            Param.GravityConstantInternal, Param.InitGasTemp, Param.MinGasTemp);

    private static Parameters saved() throws Exception {
        return ParameterFile.parse(TestResources.path("params/galaxy.param"));
    }

    @Test
    void eachParameterComesFromTheRightFile() throws Exception {
        Parameters saved = saved();
        for (Param p : Param.values()) {
            String other = p.type() == ParamType.STRING ? "other" : "77";
            List<String> warnings = new ArrayList<>();
            Parameters merged = ResumeParameters.merge(saved, saved.withOverride(p, other), warnings);
            if (KEPT.contains(p)) {
                assertEquals(saved, merged, p.name());
                assertEquals(List.of(p + " = " + other + " in the parameter file is ignored: it can't be changed on a"
                        + " restart, and the restart file has " + saved.typed(p)), warnings);
            } else {
                assertEquals(saved.withOverride(p, other), merged, p.name());
                assertTrue(warnings.isEmpty(), warnings.toString());
            }
        }
    }

    @Test
    void oneWarningPerDifferentParameter() throws Exception {
        List<String> warnings = new ArrayList<>();
        ResumeParameters.merge(saved(), saved().withOverride(Param.Omega0, "0.9").withOverride(Param.DesNumNgb, "7")
                .withOverride(Param.TimeMax, "50"), warnings);
        assertEquals(2, warnings.size(), warnings.toString());
        assertTrue(warnings.get(0).startsWith("Omega0 = 0.9 "), warnings.get(0));
        assertTrue(warnings.get(1).startsWith("DesNumNgb = 7 "), warnings.get(1));
    }

    @Test
    void sameNumberWrittenOtherwiseIsNotADifference() throws Exception {
        List<String> warnings = new ArrayList<>();
        Parameters saved = saved().withOverride(Param.Omega0, "0.3").withOverride(Param.ICFormat, "1");
        assertEquals(saved, ResumeParameters.merge(saved,
                saved.withOverride(Param.Omega0, "3.0e-1").withOverride(Param.ICFormat, "01"), warnings));
        assertTrue(warnings.isEmpty(), warnings.toString());
    }
}
