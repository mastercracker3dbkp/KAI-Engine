package cl.mc3d.kai;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Properties;

/**
 * Resolves security material for the active KAI group without changing Apache Ignite.
 *
 * <p>The canonical keystore location is
 * {@code ~/.kai/instances/<instance>/groups/<group>/security/<cache>.pfx}.
 * Legacy keystores are copied non-destructively on first use so existing
 * installations continue to work.</p>
 */
public final class KAIGroupSecurity {
    private KAIGroupSecurity() {
    }

    public static Path resolveKeyStore(Properties configuration) {
        KAIGroup group = KAIGroupManager.resolve(configuration);
        Path target = Path.of(group.keyStoreFile()).toAbsolutePath().normalize();
        if (Files.isRegularFile(target)) return target;

        try {
            Files.createDirectories(target.getParent());
            for (Path candidate : legacyCandidates(configuration, group)) {
                if (candidate == null) continue;
                Path normalized = candidate.toAbsolutePath().normalize();
                if (normalized.equals(target)) continue;
                if (Files.isRegularFile(normalized)) {
                    Files.copy(normalized, target, StandardCopyOption.COPY_ATTRIBUTES);
                    return target;
                }
            }
        } catch (IOException e) {
            throw new IllegalStateException("Cannot migrate keystore for KAI group '" + group.id() + "'", e);
        }
        return target;
    }

    public static boolean keyStoreExists(Properties configuration) {
        return Files.isRegularFile(resolveKeyStore(configuration));
    }

    private static List<Path> legacyCandidates(Properties configuration, KAIGroup group) {
        List<Path> out = new ArrayList<>();
        String explicit = configuration.getProperty("keyStoreFile", "").trim();
        if (!explicit.isEmpty()) out.add(Path.of(explicit));

        String fileName = group.cacheName() + ".pfx";
        out.add(Path.of(System.getProperty("user.dir", ".")).resolve(fileName));
        out.add(KAIHome.getBaseHome().resolve(fileName));
        out.add(KAIHome.getInstanceHome().resolve(fileName));
        out.add(KAIHome.getConfigHome().resolve(fileName));
        out.add(KAIHome.getSecurityHome().resolve(fileName));
        return out;
    }
}
