// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.config;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import es.udc.gac.jgadget.TestResources;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class ParameterFileTest {

    @TempDir
    Path tmp;

    private Path galaxy() {
        return TestResources.path("params/galaxy.param");
    }

    /** Writes galaxy.param with the given line edits applied. */
    private Path galaxyWith(java.util.function.UnaryOperator<List<String>> edit) throws IOException {
        List<String> lines = new java.util.ArrayList<>(Files.readAllLines(galaxy()));
        Path p = tmp.resolve("edited.param");
        Files.write(p, edit.apply(lines));
        return p;
    }

    @Test
    void parsesGalaxyExample() throws Exception {
        Parameters p = ParameterFile.parse(galaxy());
        assertEquals(0.5, p.getDouble(Param.ErrTolTheta));
        assertEquals(1.5, p.getDouble(Param.PartAllocFactor));
        assertEquals("snapshot", p.getString(Param.SnapshotFileBase));
        assertEquals(0, p.getInt(Param.ComovingIntegrationOn));
        assertEquals("galaxy/", p.getString(Param.OutputDir));
    }

    @Test
    void ignoresTrailingCommentsAndSingleTokenLines() throws Exception {
        Parameters p = ParameterFile.parse(galaxy());
        // "UnitLength_in_cm 3.085678e21 ;  1.0 kpc" in the file
        assertEquals(3.085678e21, p.getDouble(Param.UnitLength_in_cm));
        assertEquals(1e5, p.getDouble(Param.UnitVelocity_in_cm_per_s));
    }

    @Test
    void rejectsUnknownTag() throws Exception {
        Path f = galaxyWith(l -> { l.add("NoSuchTag 3"); return l; });
        ParameterException e = assertThrows(ParameterException.class, () -> ParameterFile.parse(f));
        assertTrue(e.getMessage().contains("Tag 'NoSuchTag' not allowed or multiple defined"), e.getMessage());
    }

    @Test
    void rejectsDuplicateTag() throws Exception {
        Path f = galaxyWith(l -> { l.add("ErrTolTheta 0.7"); return l; });
        ParameterException e = assertThrows(ParameterException.class, () -> ParameterFile.parse(f));
        assertTrue(e.getMessage().contains("Tag 'ErrTolTheta' not allowed or multiple defined"), e.getMessage());
    }

    @Test
    void reportsAllMissingTags() throws Exception {
        Path f = galaxyWith(l -> {
            l.removeIf(s -> s.startsWith("BoxSize") || s.startsWith("TimeMax"));
            return l;
        });
        ParameterException e = assertThrows(ParameterException.class, () -> ParameterFile.parse(f));
        assertTrue(e.getMessage().contains("I miss a value for tag 'BoxSize'"), e.getMessage());
        assertTrue(e.getMessage().contains("I miss a value for tag 'TimeMax'"), e.getMessage());
    }

    @Test
    void missingFileIsReported() {
        ParameterException e = assertThrows(ParameterException.class,
                () -> ParameterFile.parse(tmp.resolve("absent.param")));
        assertTrue(e.getMessage().contains("not found"), e.getMessage());
    }

    @Test
    void parseFromText() throws Exception {
        Path f = galaxy();
        String text = Files.readString(f);
        Parameters fromText = ParameterFile.parse(text, f.toString());
        assertEquals(ParameterFile.parse(f), fromText);
        assertEquals(0.5, fromText.getDouble(Param.ErrTolTheta));
        // the messages name the file exactly as the Path-based parser does
        Path bad = galaxyWith(l -> { l.add("NoSuchTag 3"); l.removeIf(s -> s.startsWith("BoxSize")); return l; });
        String fromPath = assertThrows(ParameterException.class, () -> ParameterFile.parse(bad)).getMessage();
        String fromString = assertThrows(ParameterException.class,
                () -> ParameterFile.parse(Files.readString(bad), bad.toString())).getMessage();
        assertEquals(fromPath, fromString);
        assertTrue(fromString.contains("Error in file " + bad + ":   Tag 'NoSuchTag'"), fromString);
        // CRLF line ends split like Files.readAllLines
        assertEquals(fromText, ParameterFile.parse(text.replace("\n", "\r\n"), f.toString()));
        // the missing-file message is unchanged
        Path absent = tmp.resolve("absent.param");
        assertEquals("Parameter file " + absent + " not found.",
                assertThrows(ParameterException.class, () -> ParameterFile.parse(absent)).getMessage());
    }

    @Test
    void outputDirWithoutSlashGetsOne() throws Exception {
        Path f = galaxyWith(l -> {
            l.replaceAll(s -> s.startsWith("OutputDir") ? "OutputDir   out/run1" : s);
            return l;
        });
        Parameters p = ParameterFile.parse(f);
        assertEquals("out/run1/", p.getString(Param.OutputDir));
        assertEquals(Path.of("out/run1"), p.outputDir());
    }

    @Test
    void usedValuesWritesOutputDirAsTyped() throws Exception {
        Path f = galaxyWith(l -> {
            l.replaceAll(s -> s.startsWith("OutputDir") ? "OutputDir   out/run1" : s);
            return l;
        });
        Parameters p = ParameterFile.parse(f);
        assertTrue(p.getString(Param.OutputDir).endsWith("/"));
        Path out = tmp.resolve("parameters-usedvalues");
        p.writeUsedValues(out);
        assertTrue(Files.readAllLines(out).contains(String.format("%-35s%s", "OutputDir", "out/run1")));
    }

    @Test
    void rejectsIntegerOutOfRange() throws Exception {
        Path f = galaxyWith(l -> {
            l.replaceAll(s -> s.startsWith("BufferSize") ? "BufferSize 99999999999" : s);
            return l;
        });
        ParameterException e = assertThrows(ParameterException.class, () -> ParameterFile.parse(f));
        assertTrue(e.getMessage().contains("'99999999999' of tag 'BufferSize'"), e.getMessage());
    }

    @Test
    void integerTagsTakeTheIntegerPrefixLikeAtoi() throws Exception {
        Path f = galaxyWith(l -> {
            l.replaceAll(s -> s.startsWith("ICFormat") ? "ICFormat 1.0" : s);
            return l;
        });
        assertEquals(1, ParameterFile.parse(f).getInt(Param.ICFormat));
    }

    @Test
    void rejectsInvalidTimestepCriterion() throws Exception {
        Path f = galaxyWith(l -> {
            l.replaceAll(s -> s.startsWith("TypeOfTimestepCriterion") ? "TypeOfTimestepCriterion 1" : s);
            return l;
        });
        Parameters p = ParameterFile.parse(f);
        assertThrows(ParameterException.class, () -> p.validate(1));
    }

    @Test
    void numFilesWrittenInParallelMustFitTasks() throws Exception {
        Path f = galaxyWith(l -> {
            l.replaceAll(s -> s.startsWith("NumFilesWrittenInParallel") ? "NumFilesWrittenInParallel 4" : s);
            return l;
        });
        Parameters p = ParameterFile.parse(f);
        assertThrows(ParameterException.class, () -> p.validate(2));
        p.validate(4);
    }

    @Test
    void writeUsedValuesMatchesCFormat() throws Exception {
        Parameters p = ParameterFile.parse(galaxy());
        Path out = tmp.resolve("parameters-usedvalues");
        p.writeUsedValues(out);
        List<String> lines = Files.readAllLines(out);
        assertTrue(lines.contains(String.format("%-35s%s", "ErrTolTheta", "0.5")), lines.toString());
        assertTrue(lines.contains(String.format("%-35s%s", "UnitLength_in_cm", "3.08568e+21")));
        assertTrue(lines.contains(String.format("%-35s%s", "ICFormat", "1")));
        assertTrue(lines.contains(String.format("%-35s%s", "OutputDir", "galaxy/")));
        assertEquals(Param.values().length, lines.size());
        // C writes the tags in the order of the parameter file
        assertEquals("InitCondFile", lines.get(0).split("\\s+")[0]);
    }

    @Test
    void withOverrideReplacesValue() throws Exception {
        Parameters p = ParameterFile.parse(galaxy()).withOverride(Param.TimeMax, "0.25");
        assertEquals(0.25, p.getDouble(Param.TimeMax));
    }

    @Test
    void formatGMatchesC() {
        assertEquals("0.5", Parameters.formatG(0.5));
        assertEquals("3.08568e+21", Parameters.formatG(3.085678e21));
        assertEquals("100000", Parameters.formatG(1e5));
        assertEquals("1e+06", Parameters.formatG(1e6));
        assertEquals("0", Parameters.formatG(0));
        assertEquals("1e-05", Parameters.formatG(1e-5));
        assertEquals("0.0001", Parameters.formatG(1e-4));
        assertEquals("-2.5", Parameters.formatG(-2.5));
        assertEquals("0.0909091", Parameters.formatG(0.090909091));
    }

    /** The restart files keep the values as typed, in the same order: OutputDir without '/' and every digit. */
    @Test
    void stateRoundTripKeepsTheText() throws Exception {
        Parameters p = ParameterFile.parse(TestResources.path("params/galaxy.param"))
                .withOverride(Param.OutputDir, "some/dir").withOverride(Param.TimeMax, "0.1000000000000000055511");
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        p.writeState(new DataOutputStream(bytes));
        DataInputStream in = new DataInputStream(new ByteArrayInputStream(bytes.toByteArray()));
        Parameters q = Parameters.readState(in);
        assertEquals(0, in.available());
        assertEquals(p, q);
        assertEquals("some/dir/", q.getString(Param.OutputDir));
    }
}
