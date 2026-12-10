package cl.mc3d.kai.llama;

/** Internal control-flow signal: abandon an uncommitted GPU token transaction. */
final class KAICudaTokenCheckpointAbortException extends RuntimeException {
    KAICudaTokenCheckpointAbortException(String message) { super(message); }
    KAICudaTokenCheckpointAbortException(String message, Throwable cause) { super(message, cause); }
}
