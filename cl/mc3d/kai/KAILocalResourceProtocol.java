package cl.mc3d.kai;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Map;

/** Binary-capable node-local IPC protocol. V1 textual LLM IPC remains supported separately. */
final class KAILocalResourceProtocol {
    static final int MAGIC_REQUEST = 0x4b414932;  // KAI2
    static final int MAGIC_RESPONSE = 0x4b415232; // KAR2
    static final int VERSION = 2;
    static final String NAME = "KAI_LOCAL_IPC_V2";
    static final int MAX_TEXT_BYTES = Math.max(1_048_576, Integer.getInteger("kai.local.ipc.maxTextBytes", 32 * 1024 * 1024));
    static final int MAX_BINARY_BYTES = Math.max(1_048_576, Integer.getInteger("kai.local.ipc.maxBinaryBytes", 512 * 1024 * 1024));
    static final int MAX_METADATA_ENTRIES = Math.max(16, Integer.getInteger("kai.local.ipc.maxMetadataEntries", 1024));

    private KAILocalResourceProtocol() { }

    static void writeString(DataOutputStream out, String value) throws IOException {
        byte[] bytes = (value == null ? "" : value).getBytes(StandardCharsets.UTF_8);
        if (bytes.length > MAX_TEXT_BYTES) throw new IOException("KAI local IPC text too large: " + bytes.length);
        out.writeInt(bytes.length); out.write(bytes);
    }

    static String readString(DataInputStream in) throws IOException {
        int length;
        try { length = in.readInt(); }
        catch (EOFException e) { throw new IOException("Unexpected EOF reading KAI local IPC text length", e); }
        if (length < 0 || length > MAX_TEXT_BYTES) throw new IOException("Invalid KAI local IPC text length: " + length);
        byte[] bytes = new byte[length]; in.readFully(bytes); return new String(bytes, StandardCharsets.UTF_8);
    }

    static void writeBytes(DataOutputStream out, byte[] value) throws IOException {
        byte[] bytes = value == null ? new byte[0] : value;
        if (bytes.length > MAX_BINARY_BYTES) throw new IOException("KAI local IPC binary payload too large: " + bytes.length);
        out.writeInt(bytes.length); out.write(bytes);
    }

    static byte[] readBytes(DataInputStream in) throws IOException {
        int length = in.readInt();
        if (length < 0 || length > MAX_BINARY_BYTES) throw new IOException("Invalid KAI local IPC binary payload length: " + length);
        byte[] bytes = new byte[length]; in.readFully(bytes); return bytes;
    }

    static void writeMap(DataOutputStream out, Map<String,String> map) throws IOException {
        Map<String,String> values = map == null ? Map.of() : map;
        if (values.size() > MAX_METADATA_ENTRIES) throw new IOException("Too many KAI local IPC metadata entries: " + values.size());
        out.writeInt(values.size());
        for (Map.Entry<String,String> e : values.entrySet()) { writeString(out, e.getKey()); writeString(out, e.getValue()); }
    }

    static Map<String,String> readMap(DataInputStream in) throws IOException {
        int size = in.readInt();
        if (size < 0 || size > MAX_METADATA_ENTRIES) throw new IOException("Invalid KAI local IPC metadata count: " + size);
        LinkedHashMap<String,String> out = new LinkedHashMap<>();
        for (int i=0;i<size;i++) out.put(readString(in), readString(in));
        return Map.copyOf(out);
    }
}
