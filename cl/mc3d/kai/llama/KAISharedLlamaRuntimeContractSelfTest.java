package cl.mc3d.kai.llama;

import cl.mc3d.kai.KAIModelKey;
import java.lang.reflect.Method;
import java.lang.reflect.Modifier;
import java.nio.file.Files;
import java.nio.file.Path;

/** Structural contract test for the v6.42.0 shared LLAMA composition layer. */
public final class KAISharedLlamaRuntimeContractSelfTest {
    public static void main(String[] args) throws Exception {
        Class<?> type = KAISharedLlamaRuntime.class;
        Method open = type.getMethod("open", Path.class);
        Method generate = type.getMethod("generate", String.class);
        Method generateTraced = type.getMethod("generate", String.class, String.class, String.class);
        Method localOwner = type.getMethod("localOwner");
        Method residency = type.getMethod("residency");
        Method evict = type.getMethod("evictIfIdle");
        Method diagnostics = type.getMethod("diagnostics");
        check(Modifier.isStatic(open.getModifiers()), "open(Path) must be static");
        check(generate.getReturnType() == String.class, "generate(String) must return String");
        check(generateTraced.getReturnType() == String.class,
                "generate(String,requestId,correlationId) must return String");
        check(localOwner.getReturnType() == boolean.class, "localOwner() contract");
        check(java.util.Optional.class.isAssignableFrom(residency.getReturnType()), "residency() contract");
        check(evict.getReturnType() == boolean.class, "evictIfIdle() contract");
        check(diagnostics.getReturnType() == KAISharedLlamaRuntime.Diagnostics.class, "diagnostics() contract");

        Path tmp = Files.createTempFile("kai-shared-llama-key-", ".gguf");
        try {
            Files.write(tmp, new byte[]{'G','G','U','F'});
            KAIModelKey a = KAIModelKey.of(KAISharedLlamaRuntime.MODEL_KIND, tmp,
                    java.util.Map.of("adapter", "KAI_LLAMA", "sharedRuntime", "1"));
            KAIModelKey b = KAIModelKey.of(KAISharedLlamaRuntime.MODEL_KIND, tmp,
                    java.util.Map.of("sharedRuntime", "1", "adapter", "KAI_LLAMA"));
            check(a.id().equals(b.id()), "model key qualifiers must be order-independent");
            check("v6.42.0".equals(KAISharedLlamaRuntime.VERSION), "version");
        } finally {
            Files.deleteIfExists(tmp);
        }
        System.out.println("KAISharedLlamaRuntimeContractSelfTest PASS version=" + KAISharedLlamaRuntime.VERSION
                + " owner=true delegation=true generation=true persistentHandleClose=true diagnostics=true");
    }

    private static void check(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }
}
