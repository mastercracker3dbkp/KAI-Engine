package cl.mc3d.kai;

@FunctionalInterface
public interface KAILocalResourceHandler {
    KAILocalResourceResponse handle(KAILocalResourceRequest request) throws Exception;
}
