package cl.mc3d.kai;

import java.awt.Polygon;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import javax.imageio.ImageIO;

/** Small binary codecs shared by node-local model adapters. */
public final class KAILocalPayloads {
    private KAILocalPayloads() { }

    public static byte[] imagePng(BufferedImage image) {
        if(image==null) throw new IllegalArgumentException("image is null");
        try { ByteArrayOutputStream out=new ByteArrayOutputStream(); if(!ImageIO.write(image,"png",out)) throw new IOException("PNG writer unavailable"); return out.toByteArray(); }
        catch(IOException e){ throw new IllegalStateException("Cannot encode PNG",e); }
    }

    public static BufferedImage image(byte[] payload) {
        try { BufferedImage image=ImageIO.read(new ByteArrayInputStream(payload)); if(image==null) throw new IOException("Unsupported image payload"); return image; }
        catch(IOException e){ throw new IllegalStateException("Cannot decode image",e); }
    }

    public static byte[] floats(float[] values) {
        try { ByteArrayOutputStream bytes=new ByteArrayOutputStream(4+values.length*4); DataOutputStream out=new DataOutputStream(bytes); out.writeInt(values.length); for(float v:values) out.writeFloat(v); out.flush(); return bytes.toByteArray(); }
        catch(IOException impossible){ throw new IllegalStateException(impossible); }
    }

    public static float[] floats(byte[] payload) {
        try { DataInputStream in=new DataInputStream(new ByteArrayInputStream(payload)); int n=in.readInt(); if(n<0||n>100_000_000) throw new IOException("invalid float count "+n); float[] out=new float[n]; for(int i=0;i<n;i++)out[i]=in.readFloat(); return out; }
        catch(IOException e){ throw new IllegalStateException("Cannot decode float payload",e); }
    }

    public static byte[] floatMatrix(float[][] matrix) {
        try { ByteArrayOutputStream bytes=new ByteArrayOutputStream(); DataOutputStream out=new DataOutputStream(bytes); out.writeInt(matrix.length); for(float[] row:matrix){out.writeInt(row.length);for(float v:row)out.writeFloat(v);} out.flush(); return bytes.toByteArray(); }
        catch(IOException impossible){throw new IllegalStateException(impossible);}
    }

    public static float[][] floatMatrix(byte[] payload) {
        try { DataInputStream in=new DataInputStream(new ByteArrayInputStream(payload)); int rows=in.readInt(); if(rows<0||rows>10_000_000)throw new IOException("invalid rows "+rows); float[][] out=new float[rows][]; for(int r=0;r<rows;r++){int cols=in.readInt();if(cols<0||cols>10_000_000)throw new IOException("invalid cols "+cols);out[r]=new float[cols];for(int c=0;c<cols;c++)out[r][c]=in.readFloat();}return out; }
        catch(IOException e){throw new IllegalStateException("Cannot decode float matrix",e);}
    }

    public static byte[] strings(List<String> values) {
        try { ByteArrayOutputStream bytes=new ByteArrayOutputStream(); DataOutputStream out=new DataOutputStream(bytes); out.writeInt(values.size()); for(String v:values) KAILocalResourceProtocol.writeString(out,v); out.flush(); return bytes.toByteArray(); }
        catch(IOException e){throw new IllegalStateException(e);}
    }

    public static List<String> strings(byte[] payload) {
        try { DataInputStream in=new DataInputStream(new ByteArrayInputStream(payload)); int n=in.readInt(); if(n<0||n>1_000_000)throw new IOException("invalid string count "+n); ArrayList<String> out=new ArrayList<>(n); for(int i=0;i<n;i++)out.add(KAILocalResourceProtocol.readString(in)); return List.copyOf(out); }
        catch(IOException e){throw new IllegalStateException(e);}
    }

    public static void writePolygon(DataOutputStream out, Polygon p) throws IOException {
        out.writeInt(p.npoints); for(int i=0;i<p.npoints;i++){out.writeInt(p.xpoints[i]);out.writeInt(p.ypoints[i]);}
    }
    public static Polygon readPolygon(DataInputStream in) throws IOException {
        int n=in.readInt(); if(n<0||n>10000)throw new IOException("invalid polygon points "+n); int[] x=new int[n],y=new int[n];for(int i=0;i<n;i++){x[i]=in.readInt();y[i]=in.readInt();}return new Polygon(x,y,n);
    }
}
