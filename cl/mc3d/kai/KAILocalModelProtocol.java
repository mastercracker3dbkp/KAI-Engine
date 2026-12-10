package cl.mc3d.kai;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.nio.charset.StandardCharsets;

final class KAILocalModelProtocol {
    static final int MAGIC_REQUEST = 0x4b414931;  // KAI1
    static final int MAGIC_RESPONSE = 0x4b415231; // KAR1
    static final int VERSION = 4;
    static final String NAME = "KAI_LOCAL_TCP_V4";
    static final String CONTROL_EVICT_CPU_PROMPT = "\u0000KAI_CONTROL_EVICT_CPU_V1";
    static final String CONTROL_EVICT_ANY_PROMPT = "\u0000KAI_CONTROL_EVICT_ANY_V1";
    static final String CONTROL_DEMOTE_GPU_TO_CPU_PROMPT = "\u0000KAI_CONTROL_DEMOTE_GPU_TO_CPU_V1";
    static final int MAX_IMAGE_PATHS = Math.max(1, Integer.getInteger("kai.local.ipc.maxImagePaths", 64));
    static final int MAX_TEXT_BYTES = Math.max(1_048_576, Integer.getInteger("kai.local.ipc.maxTextBytes", 32 * 1024 * 1024));

    private KAILocalModelProtocol() { }

    static void writeString(DataOutputStream out, String value) throws IOException {
        byte[] bytes = (value == null ? "" : value).getBytes(StandardCharsets.UTF_8);
        if (bytes.length > MAX_TEXT_BYTES) throw new IOException("KAI local IPC field too large: " + bytes.length);
        out.writeInt(bytes.length);
        out.write(bytes);
    }

    static String readString(DataInputStream in) throws IOException {
        int length;
        try { length = in.readInt(); }
        catch (EOFException e) { throw new IOException("Unexpected EOF reading KAI local IPC field length", e); }
        if (length < 0 || length > MAX_TEXT_BYTES) throw new IOException("Invalid KAI local IPC field length: " + length);
        byte[] bytes = new byte[length];
        in.readFully(bytes);
        return new String(bytes, StandardCharsets.UTF_8);
    }
}
