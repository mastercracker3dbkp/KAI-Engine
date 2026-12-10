package cl.mc3d.kai;

/** Filesystem lifecycle states for one integration task owned by a KAI instance. */
public enum KAITaskState {
    INBOX("inbox"),
    RUNNING("running"),
    COMPLETED("completed"),
    FAILED("failed");

    private final String folderName;

    KAITaskState(String folderName) {
        this.folderName = folderName;
    }

    public String folderName() {
        return folderName;
    }

    public static KAITaskState fromFolderName(String value) {
        if (value != null) {
            for (KAITaskState state : values()) {
                if (state.folderName.equalsIgnoreCase(value.trim())) return state;
            }
        }
        throw new IllegalArgumentException("Unknown KAI task state: " + value);
    }
}
