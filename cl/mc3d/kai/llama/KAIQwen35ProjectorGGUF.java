package cl.mc3d.kai.llama;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Bounded, read-only GGUF header inspection for Qwen3.5 mmproj pairing.
 * It does not load, map, or execute any 900 MB projector weights. Parsing
 * a malformed header always fails before any decoder sequence state changes.
 */
public final class KAIQwen35ProjectorGGUF {
    private KAIQwen35ProjectorGGUF() { }
    private static final int MAX_STRING_BYTES=4*1024*1024;
    private static final long MAX_KV=100_000,MAX_TENSORS=200_000,MAX_ARRAY=100_000;
    public record Header(Map<String,Object> metadata,Set<String> tensorNames) {
        public Header {metadata=Map.copyOf(metadata);tensorNames=Set.copyOf(tensorNames);}
    }
    public static KAIQwen35VisionPreflight.Geometry verify(KAILlamaModel model,Path projectorPath) throws IOException {
        Objects.requireNonNull(model);
        if (!KAIQwen35HybridProfile.matches(model.architecture()))
            throw new IllegalArgumentException("QWEN35_PROJECTOR_WRONG_TEXT_ARCHITECTURE");
        Header mmproj=readHeader(projectorPath);
        return KAIQwen35VisionPreflight.inspect(model.metadata(),
                mmproj.metadata(),mmproj.tensorNames());
    }
    public static Header readHeader(Path path) throws IOException {
        Objects.requireNonNull(path,"GGUF path");
        try(RandomAccessFile f=new RandomAccessFile(path.toFile(),"r")) {
            if(f.length()<24 || f.readUnsignedByte()!='G' || f.readUnsignedByte()!='G'
                    || f.readUnsignedByte()!='U' || f.readUnsignedByte()!='F')
                throw new IOException("QWEN35_PROJECTOR_GGUF_MAGIC_INVALID");
            long version=u32(f);
            if(version!=3 && version!=2)
                throw new IOException("QWEN35_PROJECTOR_GGUF_VERSION_UNSUPPORTED "+version);
            long tensorCount=u64(f),kvCount=u64(f);
            if(tensorCount<1 || tensorCount>MAX_TENSORS || kvCount<1 || kvCount>MAX_KV)
                throw new IOException("QWEN35_PROJECTOR_GGUF_COUNTS_INVALID");
            Map<String,Object> values=new HashMap<>();
            for(long i=0;i<kvCount;i++) {
                String key=string(f);
                int type=Math.toIntExact(u32(f));
                // Keep a small map of actual values for the compatibility
                // gate; parser still consumes all other supported GGUF types.
                Object v=value(f,type);
                if (key.startsWith("general.") || key.startsWith("clip."))
                    values.put(key,v);
            }
            Set<String> tensors=new HashSet<>();
            for(long i=0;i<tensorCount;i++) {
                String name=string(f);
                int nDims=Math.toIntExact(u32(f));
                if(nDims<1 || nDims>8)throw new IOException("QWEN35_PROJECTOR_GGUF_TENSOR_DIMS");
                for(int d=0;d<nDims;d++)u64(f);
                u32(f); // GGML tensor type
                u64(f); // aligned data-section offset
                if(name.startsWith("mm.") || name.startsWith("v."))tensors.add(name);
            }
            return new Header(values,tensors);
        }
    }
    private static long u32(RandomAccessFile f) throws IOException {
        long n=0;for(int i=0;i<4;i++)n|=((long)f.readUnsignedByte())<<(i*8);return n;
    }
    private static long u64(RandomAccessFile f) throws IOException {
        long n=0;for(int i=0;i<8;i++)n|=((long)f.readUnsignedByte())<<(i*8);
        if(n<0)throw new IOException("QWEN35_PROJECTOR_GGUF_NUMBER_OVERFLOW");return n;
    }
    private static String string(RandomAccessFile f) throws IOException {
        long len=u64(f);
        if(len>MAX_STRING_BYTES || len>f.length()-f.getFilePointer())
            throw new IOException("QWEN35_PROJECTOR_GGUF_STRING_LIMIT");
        byte[] b=new byte[(int)len];f.readFully(b);
        return new String(b,StandardCharsets.UTF_8);
    }
    private static Object value(RandomAccessFile f,int type) throws IOException {
        return switch(type) {
            case 0 -> f.readUnsignedByte();
            case 1 -> (int)f.readByte();
            case 2 -> (int)(f.readUnsignedByte() | (f.readUnsignedByte()<<8));
            case 3 -> {int n=f.readUnsignedByte() | (f.readUnsignedByte()<<8);yield (int)(short)n;}
            case 4 -> u32(f);
            case 5 -> (int)u32(f);
            case 6 -> Float.intBitsToFloat((int)u32(f));
            case 7 -> f.readUnsignedByte()!=0;
            case 8 -> string(f);
            case 9 -> {
                int elementType=Math.toIntExact(u32(f));
                long length=u64(f);
                if(length>MAX_ARRAY)throw new IOException("QWEN35_PROJECTOR_GGUF_ARRAY_LIMIT");
                for(long i=0;i<length;i++)value(f,elementType);
                yield "ARRAY_CONSUMED";
            }
            case 10 -> u64(f);
            case 11 -> u64(f);
            case 12 -> Double.longBitsToDouble(u64Bits(f));
            default -> throw new IOException("QWEN35_PROJECTOR_GGUF_METADATA_TYPE "+type);
        };
    }
    private static long u64Bits(RandomAccessFile f) throws IOException {
        long n=0;for(int i=0;i<8;i++)n|=((long)f.readUnsignedByte())<<(i*8);return n;
    }
}
