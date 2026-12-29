// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.config;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class BuildOptionsTest {

    @TempDir
    Path tmp;

    private BuildOptions parse(String text) throws Exception {
        Path f = tmp.resolve("Config.sh");
        Files.writeString(f, text);
        return BuildOptions.parse(f);
    }

    @Test
    void parsesGadget4Style() throws Exception {
        BuildOptions o = parse("PERIODIC\n# a comment\n\nPMGRID=128\n");
        assertTrue(o.periodic());
        assertEquals(128, o.pmGrid());
        assertFalse(o.unequalSoftenings());
    }

    @Test
    void parseFromTextMatchesFile() throws Exception {
        BuildOptions o = BuildOptions.parse("PERIODIC\n# a comment\r\nPMGRID=64\nCOMPUTE_POTENTIAL_ENERGY\n", "cfg");
        assertTrue(o.periodic());
        assertEquals(64, o.pmGrid());
        assertTrue(o.computePotentialEnergy());
        Path f = tmp.resolve("Config.sh");
        Files.writeString(f, "COOLING\n");
        String fromPath = assertThrows(ParameterException.class, () -> BuildOptions.parse(f)).getMessage();
        String fromText = assertThrows(ParameterException.class,
                () -> BuildOptions.parse("COOLING\n", f.toString())).getMessage();
        assertEquals(fromPath, fromText);
    }

    @Test
    void noneHasEverythingOff() {
        BuildOptions o = BuildOptions.none();
        assertFalse(o.periodic());
        assertEquals(0, o.pmGrid());
        assertFalse(o.unequalSoftenings());
        assertFalse(o.computePotentialEnergy());
    }

    @Test
    void acceptsComputePotentialEnergy() throws Exception {
        assertTrue(parse("UNEQUALSOFTENINGS\nCOMPUTE_POTENTIAL_ENERGY\n").computePotentialEnergy());
        assertFalse(parse("UNEQUALSOFTENINGS\n").computePotentialEnergy());
    }

    @Test
    void acceptsAlwaysOnOptions() throws Exception {
        BuildOptions o = parse("PEANOHILBERT\nWALLCLOCK\nSYNCHRONIZATION\nDOUBLEPRECISION\n"
                + "DOUBLEPRECISION_FFTW\nUNEQUALSOFTENINGS\n");
        assertTrue(o.unequalSoftenings());
    }

    @Test
    void rejectsUnsupported() {
        ParameterException e = assertThrows(ParameterException.class, () -> parse("COOLING\n"));
        assertTrue(e.getMessage().contains("COOLING"), e.getMessage());
        assertTrue(e.getMessage().contains("PMGRID"), e.getMessage());
    }

    @Test
    void rejectsBadPmGrid() {
        assertThrows(ParameterException.class, () -> parse("PMGRID=abc\n"));
        assertThrows(ParameterException.class, () -> parse("PMGRID\n"));
    }

    @Test
    void periodicRequiresPeriodicBoundariesOn() throws Exception {
        Parameters galaxy = ParameterFile.parse(TestResources.path("params/galaxy.param"));
        Parameters lcdm = ParameterFile.parse(TestResources.path("params/lcdm_gas.param"));
        BuildOptions periodic = parse("PERIODIC\nPMGRID=128\n");
        assertThrows(ParameterException.class, () -> periodic.checkConsistency(galaxy));
        assertThrows(ParameterException.class, () -> BuildOptions.none().checkConsistency(lcdm));
        periodic.checkConsistency(lcdm);
        BuildOptions.none().checkConsistency(galaxy);
    }

    /** A box of zero or negative size would silently switch the periodic code off or never end the wrapping. */
    @Test
    void periodicRequiresPositiveBoxSize() throws Exception {
        String lcdm = Files.readString(TestResources.path("params/lcdm_gas.param"));
        BuildOptions periodic = parse("PERIODIC\nPMGRID=128\n");
        for (String box : new String[] {"0", "-50000.0"}) {
            Path f = tmp.resolve("box.param");
            Files.writeString(f, lcdm.replaceFirst("(?m)^BoxSize\\s+\\S+", "BoxSize  " + box));
            Parameters p = ParameterFile.parse(f);
            assertEquals(Double.parseDouble(box), p.getDouble(Param.BoxSize));
            ParameterException e = assertThrows(ParameterException.class, () -> periodic.checkConsistency(p));
            assertTrue(e.getMessage().contains("BoxSize"), e.getMessage());
        }
        // without periodic boundaries BoxSize is not used
        String galaxy = Files.readString(TestResources.path("params/galaxy.param"));
        Path g = tmp.resolve("galaxy.param");
        Files.writeString(g, galaxy.replaceFirst("(?m)^BoxSize\\s+\\S+", "BoxSize  0"));
        BuildOptions.none().checkConsistency(ParameterFile.parse(g));
    }

    @Test
    void parsesClusterOptions() throws Exception {
        // The options of the cluster example of Gadget-2, plus ENLARGEREGION and double precision, as one line of
        // "-DNAME[=value]" flags
        String opts = "-DUNEQUALSOFTENINGS -DPEANOHILBERT -DWALLCLOCK -DPMGRID=128 -DENLARGEREGION=1.2"
                + " -DSYNCHRONIZATION -DDOUBLEPRECISION -DDOUBLEPRECISION_FFTW";
        StringBuilder text = new StringBuilder();
        for (String flag : opts.split("\\s+")) {
            text.append(flag.startsWith("-D") ? flag.substring(2) : flag).append('\n');
        }
        BuildOptions o = BuildOptions.parse(text.toString(), "cluster options");
        assertEquals(128, o.pmGrid());
        assertEquals(1.2, o.enlargeRegion());
        assertTrue(o.unequalSoftenings());
    }

    @Test
    void enlargeRegionDefaultsToZero() throws Exception {
        assertEquals(0.0, BuildOptions.none().enlargeRegion());
        assertEquals(0.0, parse("PERIODIC\nPMGRID=64\n").enlargeRegion());
        assertEquals(1.2, parse("ENLARGEREGION=1.2\n").enlargeRegion());
    }

    @Test
    void rejectsNonPositiveEnlargeRegion() {
        for (String v : new String[] {"0", "-1", "abc"}) {
            ParameterException e = assertThrows(ParameterException.class, () -> parse("ENLARGEREGION=" + v + "\n"));
            assertTrue(e.getMessage().contains("ENLARGEREGION"), e.getMessage());
        }
        assertThrows(ParameterException.class, () -> parse("ENLARGEREGION\n"));
    }

    @Test
    void rejectsPmGridNotPowerOfTwo() {
        for (String v : new String[] {"96", "100"}) {
            ParameterException e = assertThrows(ParameterException.class, () -> parse("PMGRID=" + v + "\n"));
            assertTrue(e.getMessage().contains("PMGRID"), e.getMessage());
            assertTrue(e.getMessage().contains(v), e.getMessage());
        }
    }

    /** LongRange needs a mesh of 2 * PMGRID > 10 cells: smaller powers of 2 are rejected at parse time. */
    @Test
    void rejectsPmGridBelowEight() {
        for (String v : new String[] {"1", "2", "4"}) {
            ParameterException e = assertThrows(ParameterException.class, () -> parse("PMGRID=" + v + "\n"));
            assertTrue(e.getMessage().contains("PMGRID=" + v + " is smaller than 8"), e.getMessage());
        }
    }

    @Test
    void acceptsPowerOfTwoPmGrid() throws Exception {
        for (int n : new int[] {8, 64, 128, 256}) {
            assertEquals(n, parse("PMGRID=" + n + "\n").pmGrid());
        }
    }
}
