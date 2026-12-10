package cl.mc3d.kai;

import java.io.IOException;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Optional;
import java.util.Properties;

/**
 * Maintains KAI group metadata around the existing Ignite configuration.
 * Apache Ignite itself is intentionally not configured by this class.
 */
public final class KAIGroupManager {
    public static final String ACTIVE_GROUP_PROPERTY = "kai.group.active";

    private KAIGroupManager() {
    }

    /** Synchronizes the instance mc3d-ai.properties, when present, to groups/. */
    public static Optional<KAIGroup> synchronizeInstanceConfiguration() {
        Path file = KAIConfiguration.integrationFile();
        if (!Files.isRegularFile(file)) return Optional.empty();
        try {
            Properties p = KAIConfiguration.loadIntegration();
            String previousActiveGroup = p.getProperty(ACTIVE_GROUP_PROPERTY);
            KAIGroup group = synchronize(p);
            if (!group.id().equals(previousActiveGroup)) {
                p.setProperty(ACTIVE_GROUP_PROPERTY, group.id());
                KAIConfiguration.storeIntegration(p, "MC3D AI- configuration");
            }
            return Optional.of(group);
        } catch (IOException e) {
            throw new IllegalStateException("Cannot synchronize KAI group from " + file, e);
        }
    }

    /** Resolves a group from the legacy-compatible properties without writing metadata. */
    public static KAIGroup resolve(Properties legacy) {
        return KAIGroup.fromLegacyProperties(legacy);
    }

    /**
     * Creates/updates group metadata from properties already understood by the
     * legacy integration. No Ignite class or API is invoked here.
     */
    public static KAIGroup synchronize(Properties legacy) {
        KAIGroup group = KAIGroup.fromLegacyProperties(legacy);
        legacy.setProperty(ACTIVE_GROUP_PROPERTY, group.id());
        try {
            group.save();
            return group;
        } catch (IOException e) {
            throw new IllegalStateException("Cannot persist KAI group '" + group.id() + "'", e);
        }
    }

    public static Optional<KAIGroup> activeGroup() {
        Path file = KAIConfiguration.integrationFile();
        if (!Files.isRegularFile(file)) return Optional.empty();
        try {
            Properties p = KAIConfiguration.loadIntegration();
            String id = p.getProperty(ACTIVE_GROUP_PROPERTY, p.getProperty("cache", "")).trim();
            if (id.isEmpty()) return Optional.empty();
            Path groupFile = KAIHome.groupHome(id).resolve(KAIGroup.GROUP_PROPERTIES_FILE);
            if (Files.isRegularFile(groupFile)) return Optional.of(KAIGroup.load(id));
            return Optional.of(synchronize(p));
        } catch (IOException e) {
            throw new IllegalStateException("Cannot resolve active KAI group", e);
        }
    }

    public static List<KAIGroup> listGroups() {
        List<KAIGroup> groups = new ArrayList<>();
        Path root = KAIHome.getGroupsHome();
        if (!Files.isDirectory(root)) return groups;
        try (DirectoryStream<Path> stream = Files.newDirectoryStream(root)) {
            for (Path child : stream) {
                if (!Files.isDirectory(child)) continue;
                Path file = child.resolve(KAIGroup.GROUP_PROPERTIES_FILE);
                if (!Files.isRegularFile(file)) continue;
                try { groups.add(KAIGroup.load(child.getFileName().toString())); }
                catch (IOException ignored) { /* one damaged group must not hide healthy groups */ }
            }
        } catch (IOException e) {
            throw new IllegalStateException("Cannot list KAI groups under " + root, e);
        }
        groups.sort(Comparator.comparing(KAIGroup::id));
        return groups;
    }
}
