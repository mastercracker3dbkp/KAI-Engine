package cl.mc3d.kai.llama;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32Primitives;
import java.util.Locale;
import java.util.Random;

/**
 * V6.32.0 parallel-roadmap shadow certification for independent CUDA primitives.
 * Nothing in this probe changes model authority; it only establishes numerical
 * readiness and realistic launch-level timings for later promotion.
 */
public final class KAICudaPrimitiveRoadmapProbe {
    private KAICudaPrimitiveRoadmapProbe() { }

    public static boolean run() {
        String[] names = {"residual", "siluMul", "rope", "rmsnorm", "softmax", "attentionQK", "attentionV", "argmax"};
        for (String n : names) clear(n);
        int passed = 0;
        try (PhoenixCudaF32Primitives cuda = PhoenixCudaF32Primitives.open()) {
            passed += probeResidual(cuda) ? 1 : 0;
            passed += probeSiluMul(cuda) ? 1 : 0;
            passed += probeRope(cuda) ? 1 : 0;
            passed += probeRmsNorm(cuda) ? 1 : 0;
            passed += probeSoftmax(cuda) ? 1 : 0;
            passed += probeDot(cuda) ? 1 : 0;
            passed += probeAttentionV(cuda) ? 1 : 0;
            passed += probeArgmax(cuda) ? 1 : 0;
        } catch (Throwable failure) {
            System.out.println("[KAI-CUDA-PRIMITIVES] RESULT=UNAVAILABLE reason=" + rootMessage(failure));
            System.setProperty("kai.cuda.primitives.certified.count", Integer.toString(passed));
            return false;
        }
        System.setProperty("kai.cuda.primitives.certified.count", Integer.toString(passed));
        System.setProperty("kai.cuda.primitives.certified.total", "8");
        System.out.printf(Locale.ROOT,
                "[KAI-CUDA-PRIMITIVES] RESULT=%s certified=%d/8 authority=SHADOW_ONLY%n",
                passed == 8 ? "READY" : "PARTIAL", passed);
        return passed == 8;
    }

    private static boolean probeResidual(PhoenixCudaF32Primitives cuda) {
        int n = 3584; Random r = new Random(0x622571L);
        float[] a=random(r,n,1f), b=random(r,n,1f), ref=new float[n];
        for(int i=0;i<n;i++) ref[i]=a[i]+b[i];
        try (var da=cuda.upload(a); var db=cuda.upload(b); var out=cuda.allocateFloats(n)) {
            cuda.residual(da,db,out,n); long t=System.nanoTime(); cuda.residual(da,db,out,n); double ms=(System.nanoTime()-t)/1e6;
            return report("residual", compare(ref,cuda.download(out,n)), ms, 1e-6, 1e-6);
        }
    }

    private static boolean probeSiluMul(PhoenixCudaF32Primitives cuda) {
        int n=18944; Random r=new Random(0x622572L);
        float[] gate=random(r,n,4f), up=random(r,n,2f), ref=new float[n];
        for(int i=0;i<n;i++){ double g=gate[i]; ref[i]=(float)((g/(1.0+Math.exp(-g)))*up[i]); }
        try(var dg=cuda.upload(gate); var du=cuda.upload(up); var out=cuda.allocateFloats(n)){
            cuda.siluMul(dg,du,out,n); long t=System.nanoTime(); cuda.siluMul(dg,du,out,n); double ms=(System.nanoTime()-t)/1e6;
            return report("siluMul", compare(ref,cuda.download(out,n)), ms, 2e-3, 2e-3);
        }
    }

    private static boolean probeRope(PhoenixCudaF32Primitives cuda) {
        int dim=128,pairs=dim/2; Random r=new Random(0x622573L);
        float[] x=random(r,dim,1f), c=new float[pairs],s=new float[pairs],ref=new float[dim];
        for(int i=0;i<pairs;i++){ double ang=i*0.013; c[i]=(float)Math.cos(ang); s[i]=(float)Math.sin(ang); float x0=x[2*i],x1=x[2*i+1]; ref[2*i]=x0*c[i]-x1*s[i]; ref[2*i+1]=x0*s[i]+x1*c[i]; }
        try(var dx=cuda.upload(x);var dc=cuda.upload(c);var ds=cuda.upload(s);var out=cuda.allocateFloats(dim)){
            cuda.ropePairs(dx,dc,ds,out,pairs); long t=System.nanoTime();cuda.ropePairs(dx,dc,ds,out,pairs);double ms=(System.nanoTime()-t)/1e6;
            return report("rope",compare(ref,cuda.download(out,dim)),ms,2e-6,2e-6);
        }
    }

    private static boolean probeRmsNorm(PhoenixCudaF32Primitives cuda) {
        int n=3584; float eps=1e-6f; Random r=new Random(0x622574L);
        float[] x=random(r,n,2f),w=randomPositive(r,n,0.75f,1.25f),ref=new float[n];
        double ss=0; for(float v:x)ss+=(double)v*v; double inv=1.0/Math.sqrt(ss/n+eps); for(int i=0;i<n;i++)ref[i]=(float)(x[i]*inv*w[i]);
        try(var dx=cuda.upload(x);var dw=cuda.upload(w);var out=cuda.allocateFloats(n)){
            cuda.rmsNorm(dx,dw,out,n,eps);long t=System.nanoTime();cuda.rmsNorm(dx,dw,out,n,eps);double ms=(System.nanoTime()-t)/1e6;
            return report("rmsnorm",compare(ref,cuda.download(out,n)),ms,2e-3,2e-3);
        }
    }

    private static boolean probeSoftmax(PhoenixCudaF32Primitives cuda) {
        int n=128; Random r=new Random(0x622575L); float[] x=random(r,n,5f),ref=new float[n];
        double max=-Double.MAX_VALUE;for(float v:x)max=Math.max(max,v);double sum=0;for(int i=0;i<n;i++){ref[i]=(float)Math.exp(x[i]-max);sum+=ref[i];}for(int i=0;i<n;i++)ref[i]/=(float)sum;
        try(var dx=cuda.upload(x);var out=cuda.allocateFloats(n)){
            cuda.softmax(dx,out,n);long t=System.nanoTime();cuda.softmax(dx,out,n);double ms=(System.nanoTime()-t)/1e6;
            float[] got=cuda.download(out,n); Error e=compare(ref,got); double probSum=0.0; for(float v:got) probSum+=v; double probErr=Math.abs(1.0-probSum);
            boolean pass=(e.maxAbs<=5e-4||e.maxRel<=3e-3)&&probErr<=2e-3; property("softmax",pass,e,ms);System.setProperty("kai.cuda.primitive.softmax.probSumError",fmt(probErr));
            System.out.printf(Locale.ROOT,"[KAI-CUDA-PRIMITIVE] op=softmax n=%d gpuMs=%.6f maxAbs=%.9g maxRel=%.9g probSumError=%.9g RESULT=%s%n",n,ms,e.maxAbs,e.maxRel,probErr,pass?"PASS":"REJECT");return pass;
        }
    }

    private static boolean probeDot(PhoenixCudaF32Primitives cuda) {
        int n=128;Random r=new Random(0x622576L);float[] a=random(r,n,1f),b=random(r,n,1f);float ref=0;for(int i=0;i<n;i++)ref+=a[i]*b[i];
        try(var da=cuda.upload(a);var db=cuda.upload(b);var out=cuda.allocateFloats(1)){
            cuda.dot(da,db,out,n);long t=System.nanoTime();cuda.dot(da,db,out,n);double ms=(System.nanoTime()-t)/1e6;float got=cuda.download(out,1)[0];Error e=new Error(Math.abs(got-ref),Math.abs(got-ref)/Math.max(1e-6,Math.abs(ref)));
            return reportNamed("attentionQK",n,e,ms,2e-4,2e-4);
        }
    }

    private static boolean probeAttentionV(PhoenixCudaF32Primitives cuda) {
        int tokens=128,dim=128;Random r=new Random(0x622577L);float[] logits=random(r,tokens,3f),prob=softmaxCpu(logits),values=random(r,tokens*dim,1f),ref=new float[dim];
        for(int d=0;d<dim;d++){float v=0;for(int t=0;t<tokens;t++)v+=prob[t]*values[t*dim+d];ref[d]=v;}
        try(var dp=cuda.upload(prob);var dv=cuda.upload(values);var out=cuda.allocateFloats(dim)){
            cuda.attentionV(dp,dv,out,tokens,dim);long t=System.nanoTime();cuda.attentionV(dp,dv,out,tokens,dim);double ms=(System.nanoTime()-t)/1e6;
            return reportNamed("attentionV",tokens,compare(ref,cuda.download(out,dim)),ms,2e-5,2e-4);
        }
    }

    private static boolean probeArgmax(PhoenixCudaF32Primitives cuda) {
        int n=152064; Random r=new Random(0x622578L); float[] logits=random(r,n,8f);
        // Force a deterministic winner and a duplicate lower value near the tail.
        int expected=91357; logits[expected]=123.5f; logits[n-7]=122.5f;
        try(var in=cuda.upload(logits); var out=cuda.allocateFloats(1)){
            int warm=cuda.argmax(in,n,out);
            long t=System.nanoTime(); int got=cuda.argmax(in,n,out); double ms=(System.nanoTime()-t)/1e6;
            boolean pass=warm==expected && got==expected;
            String p="kai.cuda.primitive.argmax"; System.setProperty(p+".certified",Boolean.toString(pass));
            System.setProperty(p+".gpuMs",fmt(ms)); System.setProperty(p+".token",Integer.toString(got));
            System.out.printf(Locale.ROOT,"[KAI-CUDA-PRIMITIVE] op=argmax n=%d gpuMs=%.6f expected=%d got=%d RESULT=%s authority=SHADOW_ONLY%n",n,ms,expected,got,pass?"PASS":"REJECT");
            return pass;
        }
    }

    private static boolean report(String op, Error error, double ms, double absTol, double relTol){ return reportNamed(op,-1,error,ms,absTol,relTol); }
    private static boolean reportNamed(String op,int n,Error error,double ms,double absTol,double relTol){
        boolean pass=error.maxAbs<=absTol||error.maxRel<=relTol;property(op,pass,error,ms);
        System.out.printf(Locale.ROOT,"[KAI-CUDA-PRIMITIVE] op=%s%s gpuMs=%.6f maxAbs=%.9g maxRel=%.9g RESULT=%s authority=SHADOW_ONLY%n",op,n>0?" n="+n:"",ms,error.maxAbs,error.maxRel,pass?"PASS":"REJECT");return pass;
    }
    private static void property(String op,boolean pass,Error e,double ms){String p="kai.cuda.primitive."+op;System.setProperty(p+".certified",Boolean.toString(pass));System.setProperty(p+".gpuMs",fmt(ms));System.setProperty(p+".maxAbs",fmt(e.maxAbs));System.setProperty(p+".maxRel",fmt(e.maxRel));}
    private static void clear(String op){String p="kai.cuda.primitive."+op;System.setProperty(p+".certified","false");System.setProperty(p+".gpuMs","0");}
    private static float[] random(Random r,int n,float scale){float[] x=new float[n];for(int i=0;i<n;i++)x[i]=(r.nextFloat()-0.5f)*2f*scale;return x;}
    private static float[] randomPositive(Random r,int n,float lo,float hi){float[] x=new float[n];for(int i=0;i<n;i++)x[i]=lo+r.nextFloat()*(hi-lo);return x;}
    private static float[] softmaxCpu(float[] x){float[] y=new float[x.length];double m=-Double.MAX_VALUE;for(float v:x)m=Math.max(m,v);double s=0;for(int i=0;i<x.length;i++){y[i]=(float)Math.exp(x[i]-m);s+=y[i];}for(int i=0;i<y.length;i++)y[i]/=(float)s;return y;}
    private static Error compare(float[] a,float[] b){double ma=0,mr=0;for(int i=0;i<Math.min(a.length,b.length);i++){double d=Math.abs(a[i]-b[i]);ma=Math.max(ma,d);mr=Math.max(mr,d/Math.max(1e-6,Math.abs(a[i])));}return new Error(ma,mr);}
    private static String fmt(double v){return String.format(Locale.ROOT,"%.9g",v);}
    private static String rootMessage(Throwable failure){Throwable r=failure;while(r.getCause()!=null)r=r.getCause();return r.getClass().getSimpleName()+(r.getMessage()==null?"":": "+r.getMessage());}
    private record Error(double maxAbs,double maxRel){}
}
