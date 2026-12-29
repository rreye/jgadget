// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.config;

/** Invalid parameter file, output list or build options. */
public class ParameterException extends Exception {

    private static final long serialVersionUID = 1L;

    public ParameterException(String message) {
        super(message);
    }
}
