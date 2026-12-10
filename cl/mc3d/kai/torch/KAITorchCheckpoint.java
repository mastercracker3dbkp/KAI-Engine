package cl.mc3d.kai.torch;

import java.io.ByteArrayInputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

/**
 * Restricted, dependency-free reader for the PyTorch ZIP/pickle checkpoints
 * used by KAI. It intentionally accepts only passive tensor/state dictionary objects
 * and never executes arbitrary pickle globals. Non-floating tensors are parsed but
 * skipped because inference state such as num_batches_tracked is not needed.
 */
public final class KAITorchCheckpoint {
    private KAITorchCheckpoint() {}

    public static final class Loaded {
        private final Map<String,KAITorchTensor> tensors;
        private final Object root;
        private final int skippedNonFloatingTensors;
        Loaded(Map<String,KAITorchTensor> tensors,Object root,int skippedNonFloatingTensors){this.tensors=Map.copyOf(tensors);this.root=root;this.skippedNonFloatingTensors=skippedNonFloatingTensors;}
        public Map<String,KAITorchTensor> tensors(){return tensors;}
        public Object root(){return root;}
        public KAITorchTensor require(String name){KAITorchTensor t=tensors.get(name);if(t==null)throw new IllegalArgumentException("Missing PyTorch tensor: "+name);return t;}
        public KAITorchTensor get(String name){return tensors.get(name);}
        public int tensorCount(){return tensors.size();}
        public int skippedNonFloatingTensors(){return skippedNonFloatingTensors;}
        public long floatCount(){long n=0;for(KAITorchTensor t:tensors.values())n+=t.size();return n;}
    }

    public static Loaded load(Path path) throws IOException { return load(path, false); }

    /**
     * Loads the inference state dictionary only when the checkpoint wraps it in a
     * top-level {@code model} or {@code state_dict} entry. Training-only optimizer
     * and scheduler tensors are therefore not materialized. Direct state_dict files
     * fall back to the root object.
     */
    public static Loaded loadModelState(Path path) throws IOException { return load(path, true); }

    private static Loaded load(Path path, boolean modelStateOnly) throws IOException {
        if(path==null||!Files.isRegularFile(path)) throw new IOException("PyTorch checkpoint not found: "+path);
        try(ZipFile zip=new ZipFile(path.toFile())){
            ZipEntry pkl=null;
            for(var e=zip.entries();e.hasMoreElements();){ZipEntry z=e.nextElement();if(z.getName().endsWith("/data.pkl")||z.getName().equals("data.pkl")){pkl=z;break;}}
            if(pkl==null) throw new IOException("Unsupported PyTorch checkpoint (data.pkl missing): "+path);
            String prefix=pkl.getName().substring(0,pkl.getName().length()-"data.pkl".length());
            byte[] pickle=zip.getInputStream(pkl).readAllBytes();
            Pickle parser=new Pickle(pickle);
            Object root=parser.read();
            Object selected=modelStateOnly?selectModelState(root):root;
            LinkedHashMap<String,KAITorchTensor> out=new LinkedHashMap<>();
            int[] skipped={0};
            flatten(zip,prefix,"",selected,out,skipped);
            if(out.isEmpty()) throw new IOException("PyTorch checkpoint contains no supported FP tensors: "+path);
            return new Loaded(out,selected,skipped[0]);
        }
    }

    private static Object selectModelState(Object root){
        if(root instanceof Map<?,?> m){
            Object model=m.get("model"); if(model instanceof Map<?,?>) return model;
            Object state=m.get("state_dict"); if(state instanceof Map<?,?>) return state;
        }
        return root;
    }

    private static void flatten(ZipFile zip,String prefix,String name,Object v,Map<String,KAITorchTensor> out,int[] skipped) throws IOException {
        if(v instanceof TensorSpec t){
            String n=name.isEmpty()?"tensor":name;
            if(t.storage.kind.floating) out.put(n,materialize(zip,prefix,n,t));
            else skipped[0]++;
            return;
        }
        if(v instanceof Map<?,?> m){
            for(Map.Entry<?,?> e:m.entrySet()){
                String k=String.valueOf(e.getKey());
                String child=name.isEmpty()?k:name+"."+k;
                flatten(zip,prefix,child,e.getValue(),out,skipped);
            }
            return;
        }
        if(v instanceof List<?> l){
            for(int i=0;i<l.size();i++) flatten(zip,prefix,name+"["+i+"]",l.get(i),out,skipped);
        }
    }

    private static KAITorchTensor materialize(ZipFile zip,String prefix,String name,TensorSpec t) throws IOException {
        StorageSpec s=t.storage;
        ZipEntry ze=zip.getEntry(prefix+"data/"+s.key);
        if(ze==null) throw new IOException("Missing PyTorch storage data/"+s.key+" for "+name);
        byte[] raw=zip.getInputStream(ze).readAllBytes();
        int elemBytes=s.kind.bytes;
        if(raw.length < s.elements*(long)elemBytes) throw new IOException("Storage "+s.key+" too short");
        float[] storage=new float[(int)s.elements];
        ByteBuffer bb=ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        for(int i=0;i<storage.length;i++) storage[i]=switch(s.kind){
            case F32 -> bb.getFloat();
            case F16 -> halfToFloat(bb.getShort());
            case BF16 -> Float.intBitsToFloat((bb.getShort()&0xffff)<<16);
            case F64 -> (float)bb.getDouble();
            case I64 -> (float)bb.getLong();
            case I32 -> (float)bb.getInt();
            case I16 -> (float)bb.getShort();
            case I8 -> (float)bb.get();
            case U8,BOOL -> (float)(bb.get()&255);
        };
        long count=1; for(long d:t.shape) count=Math.multiplyExact(count,d);
        if(count>Integer.MAX_VALUE) throw new IOException("Tensor too large: "+name);
        float[] data=new float[(int)count];
        int[] shape=new int[t.shape.length]; for(int i=0;i<shape.length;i++) shape[i]=Math.toIntExact(t.shape[i]);
        if(count==0) return new KAITorchTensor(name,shape,data);
        long[] idx=new long[t.shape.length];
        for(int flat=0;flat<data.length;flat++){
            long off=t.offset;
            for(int d=0;d<idx.length;d++) off+=idx[d]*t.stride[d];
            if(off<0||off>=storage.length) throw new IOException("Tensor storage index out of range: "+name+" off="+off);
            data[flat]=storage[(int)off];
            for(int d=idx.length-1;d>=0;d--){idx[d]++;if(idx[d]<t.shape[d])break;idx[d]=0;}
        }
        return new KAITorchTensor(name,shape,data);
    }

    private static float halfToFloat(short h){
        int x=h&0xffff; int s=(x>>>15)&1,e=(x>>>10)&31,m=x&1023; int bits;
        if(e==0){if(m==0)bits=s<<31;else{e=1;while((m&1024)==0){m<<=1;e--;}m&=1023;bits=(s<<31)|((e+127-15)<<23)|(m<<13);}}
        else if(e==31) bits=(s<<31)|0x7f800000|(m<<13);
        else bits=(s<<31)|((e+127-15)<<23)|(m<<13);
        return Float.intBitsToFloat(bits);
    }

    private enum DType {
        F32(4,true),F16(2,true),BF16(2,true),F64(8,true),
        I64(8,false),I32(4,false),I16(2,false),I8(1,false),U8(1,false),BOOL(1,false);
        final int bytes; final boolean floating; DType(int b,boolean f){bytes=b;floating=f;}
    }
    private record StorageSpec(DType kind,String key,long elements) {}
    private record TensorSpec(StorageSpec storage,long offset,long[] shape,long[] stride) {}
    private record Global(String module,String name) {}
    private static final Object MARK=new Object();
    private static final Object NONE=new Object();

    private static final class Pickle {
        private final byte[] b; private int p; private final Deque<Object> stack=new ArrayDeque<>();
        private final Map<Integer,Object> memo=new LinkedHashMap<>(); int nextMemo;
        Pickle(byte[] b){this.b=Objects.requireNonNull(b);}
        Object read() throws IOException {
            while(p<b.length){int op=u8();switch(op){
                case 0x80 -> { int proto=u8(); if(proto>5)throw err("pickle protocol "+proto); } // PROTO
                case 0x95 -> { long frame=i64(); if(frame<0)throw err("bad FRAME"); } // FRAME
                case '}' -> push(new LinkedHashMap<>()); // EMPTY_DICT
                case ']' -> push(new ArrayList<>()); // EMPTY_LIST
                case ')' -> push(List.of()); // EMPTY_TUPLE
                case '(' -> push(MARK); // MARK
                case 'X' -> push(utf8(i32())); // BINUNICODE
                case 0x8c -> push(utf8(u8())); // SHORT_BINUNICODE
                case 'U' -> push(latin1(u8())); // SHORT_BINSTRING legacy
                case 'T' -> push(latin1(i32())); // BINSTRING
                case 'N' -> push(NONE);
                case 0x88 -> push(Boolean.TRUE);
                case 0x89 -> push(Boolean.FALSE);
                case 'K' -> push(u8());
                case 'M' -> push(u16());
                case 'J' -> push(i32());
                case 0x8a -> {int n=u8();push(readLongLE(n));}
                case 0x8b -> {int n=i32();push(readLongLE(n));}
                case 'G' -> push(Double.longBitsToDouble(Long.reverseBytes(i64()))); // BINFLOAT is network order
                case 'c' -> push(global());
                case 0x93 -> {Object name=pop(),module=pop();push(new Global(String.valueOf(module),String.valueOf(name)));} // STACK_GLOBAL
                case 'q' -> {int i=u8(); memo.put(i,peek()); nextMemo=Math.max(nextMemo,i+1);}
                case 'r' -> {int i=i32();memo.put(i,peek());nextMemo=Math.max(nextMemo,i+1);}
                case 0x94 -> memo.put(nextMemo++,peek()); // MEMOIZE
                case 'h' -> push(requireMemo(u8()));
                case 'j' -> push(requireMemo(i32()));
                case 't' -> push(tupleFromMark());
                case 0x85 -> {Object a=pop();push(List.of(unNone(a)));}
                case 0x86 -> {Object b=pop(),a=pop();push(List.of(unNone(a),unNone(b)));}
                case 0x87 -> {Object c=pop(),bb=pop(),a=pop();push(List.of(unNone(a),unNone(bb),unNone(c)));}
                case 'Q' -> {Object pid=pop();push(persistent(pid));}
                case 'R' -> {Object args=pop(),fn=pop();push(reduce(fn,args));}
                case 'b' -> {Object state=pop(); /* OrderedDict/tensor metadata state irrelevant */ if(stack.isEmpty())throw err("BUILD stack");}
                case 's' -> {Object v=pop(),k=pop(),m=peek();put(m,k,v);}
                case 'u' -> setItems();
                case 'a' -> {Object v=pop();Object l=peek();append(l,v);}
                case 'e' -> appendItems();
                case '0' -> pop();
                case '1' -> popToMark();
                case '.' -> {Object result=pop();return unNone(result);}
                default -> throw err("unsupported pickle opcode 0x"+Integer.toHexString(op)+" at "+(p-1));
            }}
            throw new EOFException("pickle STOP missing");
        }
        private Global global() throws IOException {String module=line(),name=line();return new Global(module,name);}
        private Object persistent(Object pid) throws IOException {
            List<?> x=list(pid); if(x.size()<5||!"storage".equals(String.valueOf(x.get(0))))throw err("unsupported persistent id "+x);
            Global type=(Global)x.get(1);DType kind=switch(type.name){
                case "FloatStorage"->DType.F32; case "HalfStorage"->DType.F16; case "BFloat16Storage"->DType.BF16; case "DoubleStorage"->DType.F64;
                case "LongStorage"->DType.I64; case "IntStorage"->DType.I32; case "ShortStorage"->DType.I16; case "CharStorage"->DType.I8; case "ByteStorage"->DType.U8; case "BoolStorage"->DType.BOOL;
                default->throw err("unsupported storage "+type);};
            return new StorageSpec(kind,String.valueOf(x.get(2)),number(x.get(4)).longValue());
        }
        private Object reduce(Object fn,Object args) throws IOException {
            if(!(fn instanceof Global g)) throw err("REDUCE callable "+fn);
            List<?> a=list(args);
            if(g.module.equals("collections")&&g.name.equals("OrderedDict")) return new LinkedHashMap<>();
            if(g.module.equals("torch._utils")&&(g.name.equals("_rebuild_tensor_v2")||g.name.equals("_rebuild_tensor"))){
                if(a.size()<4||!(a.get(0) instanceof StorageSpec s))throw err("bad rebuild tensor args");
                long off=number(a.get(1)).longValue();long[] shape=longs(a.get(2));long[] stride=longs(a.get(3));
                return new TensorSpec(s,off,shape,stride);
            }
            // Some newer torch files wrap storage using _rebuild_parameter; the parameter itself is its tensor.
            if(g.module.equals("torch._utils")&&g.name.equals("_rebuild_parameter")&& !a.isEmpty()) return a.get(0);
            throw err("unsafe/unsupported pickle global " + g.module + "." + g.name);
        }
        private void setItems() throws IOException {List<Object> items=popSinceMark();if(items.size()%2!=0)throw err("SETITEMS odd");Object m=peek();for(int i=0;i<items.size();i+=2)put(m,items.get(i),items.get(i+1));}
        private void appendItems() throws IOException {List<Object> items=popSinceMark();Object l=peek();for(Object x:items)append(l,x);}
        @SuppressWarnings("unchecked") private void put(Object m,Object k,Object v)throws IOException{if(!(m instanceof Map<?,?>))throw err("SETITEM target");((Map<Object,Object>)m).put(unNone(k),unNone(v));}
        @SuppressWarnings("unchecked") private void append(Object l,Object v)throws IOException{if(!(l instanceof List<?>))throw err("APPEND target");((List<Object>)l).add(unNone(v));}
        private List<Object> tupleFromMark() throws IOException{return List.copyOf(popSinceMark());}
        private List<Object> popSinceMark() throws IOException {ArrayList<Object> rev=new ArrayList<>();while(!stack.isEmpty()){Object x=pop();if(x==MARK){java.util.Collections.reverse(rev);for(int i=0;i<rev.size();i++)rev.set(i,unNone(rev.get(i)));return rev;}rev.add(x);}throw err("MARK missing");}
        private void popToMark()throws IOException{while(pop()!=MARK){} }
        private static Object unNone(Object x){return x==NONE?null:x;}
        private void push(Object x){stack.push(x==null?NONE:x);} private Object pop()throws IOException{if(stack.isEmpty())throw err("stack underflow");return stack.pop();} private Object peek()throws IOException{if(stack.isEmpty())throw err("stack empty");return stack.peek();}
        private Object requireMemo(int i)throws IOException{Object x=memo.get(i);if(x==null&&!memo.containsKey(i))throw err("memo "+i);return x;}
        private List<?> list(Object x)throws IOException{if(x instanceof List<?> l)return l;throw err("tuple/list expected: "+x);}
        private Number number(Object x)throws IOException{if(x instanceof Number n)return n;throw err("number expected: "+x);}
        private long[] longs(Object x)throws IOException{List<?> l=list(x);long[] r=new long[l.size()];for(int i=0;i<r.length;i++)r[i]=number(l.get(i)).longValue();return r;}
        private String line()throws IOException{int st=p;while(p<b.length&&b[p]!='\n')p++;if(p>=b.length)throw err("line eof");String s=new String(b,st,p-st,StandardCharsets.UTF_8);p++;return s;}
        private String utf8(int n)throws IOException{if(n<0||p+n>b.length)throw err("string len");String s=new String(b,p,n,StandardCharsets.UTF_8);p+=n;return s;}
        private String latin1(int n)throws IOException{if(n<0||p+n>b.length)throw err("string len");String s=new String(b,p,n,StandardCharsets.ISO_8859_1);p+=n;return s;}
        private int u8()throws IOException{if(p>=b.length)throw new EOFException();return b[p++]&255;}private int u16()throws IOException{return u8()|(u8()<<8);}private int i32()throws IOException{return u8()|(u8()<<8)|(u8()<<16)|(u8()<<24);}private long i64()throws IOException{long x=0;for(int i=0;i<8;i++)x|=(long)u8()<<(8*i);return x;}
        private long readLongLE(int n)throws IOException{if(n<0||n>8)throw err("LONG bytes "+n);long x=0;for(int i=0;i<n;i++)x|=(long)u8()<<(8*i);if(n>0&&n<8&&((x>>>(n*8-1))&1)!=0)x|=(-1L)<<(n*8);return x;}
        private IOException err(String m){return new IOException("PyTorch pickle: "+m);}
    }
}
