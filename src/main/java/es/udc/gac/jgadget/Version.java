// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget;

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.util.Properties;

/** Program name and version, taken from the Maven build. */
public final class Version {

    public static final String NAME = "jgadget";

    private static final String VERSION = load();

    private Version() {
    }

    /** Returns {@code "<name> <version>"}, e.g. {@code "jgadget 1.0.0"}. */
    public static String string() {
        return NAME + " " + VERSION;
    }

    private static String load() {
        try (InputStream in = Version.class.getResourceAsStream("version.properties")) {
            if (in == null) {
                return "unknown";
            }
            Properties p = new Properties();
            p.load(in);
            return p.getProperty("version", "unknown");
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
