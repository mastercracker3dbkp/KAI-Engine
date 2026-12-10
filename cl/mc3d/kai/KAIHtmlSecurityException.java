package cl.mc3d.kai;

import java.io.IOException;

/** Raised when task HTML violates KAI's passive/local-only HTML contract. */
public final class KAIHtmlSecurityException extends IOException {
    public KAIHtmlSecurityException(String message) {
        super(message);
    }

    public KAIHtmlSecurityException(String message, Throwable cause) {
        super(message, cause);
    }
}
