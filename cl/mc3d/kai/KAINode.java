package cl.mc3d.kai;

import java.nio.file.Path;
import java.util.Objects;

/**
 * Immutable identity of the physical/local node that hosts one or more KAI JVM instances.
 *
 * <p>The node is intentionally independent from {@link KAIGroup}: groups describe
 * cooperation over the existing Ignite layer, while a node describes JVMs that
 * share the same physical machine and therefore the same local CPU/GPU resources.</p>
 */
public final class KAINode {
    private final String id;
    private final String hostName;
    private final Path home;

    KAINode(String id, String hostName, Path home) {
        this.id = Objects.requireNonNull(id, "id");
        this.hostName = Objects.requireNonNull(hostName, "hostName");
        this.home = Objects.requireNonNull(home, "home");
    }

    public String id() { return id; }
    public String hostName() { return hostName; }
    public Path home() { return home; }
    public Path instancesHome() { return home.resolve("instances"); }
    public Path modelsHome() { return home.resolve("models"); }
    public Path stateHome() { return home.resolve("state"); }
    public Path nodePropertiesFile() { return home.resolve("node.properties"); }

    @Override
    public String toString() {
        return "KAINode{id='" + id + "', host='" + hostName + "', home=" + home + "}";
    }
}
