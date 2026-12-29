// SPDX-License-Identifier: GPL-3.0-or-later
package es.udc.gac.jgadget.io;

import java.io.IOException;

/** A Gadget snapshot or initial-conditions file does not have the expected structure. */
public class GadgetFormatException extends IOException {

    private static final long serialVersionUID = 1L;

    public GadgetFormatException(String message) {
        super(message);
    }
}
