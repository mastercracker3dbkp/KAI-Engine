package cl.mc3d.kai;

/** Owner-side handler for node-local inference delegation. */
@FunctionalInterface
public interface KAILocalInferenceHandler {
    KAILocalInferenceResponse handle(KAILocalInferenceRequest request) throws Exception;
}
