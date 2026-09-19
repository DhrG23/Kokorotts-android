import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.util.HashMap;
import java.util.Map;

public class OnnxHelper {

    public static byte[] runInference(
        OrtSession session,
        OrtEnvironment env,
        long[] tokens,
        float[] style,
        float speed
    ) throws OrtException {

        Map<String, OnnxTensor> inputs = new HashMap<>();

        // tokens: shape [1, seq_len] — use LongBuffer
        LongBuffer tokenBuf = ByteBuffer
            .allocateDirect(tokens.length * 8)
            .order(ByteOrder.nativeOrder())
            .asLongBuffer();
        tokenBuf.put(tokens);
        tokenBuf.rewind();
        OnnxTensor tokenTensor = OnnxTensor.createTensor(
            env, tokenBuf, new long[]{1, tokens.length}
        );
        inputs.put("tokens", tokenTensor);

        // style: shape [1, 256] — use FloatBuffer
        FloatBuffer styleBuf = ByteBuffer
            .allocateDirect(style.length * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer();
        styleBuf.put(style);
        styleBuf.rewind();
        OnnxTensor styleTensor = OnnxTensor.createTensor(
            env, styleBuf, new long[]{1, style.length}
        );
        inputs.put("style", styleTensor);

        // speed: shape [1] — use FloatBuffer
        FloatBuffer speedBuf = ByteBuffer
            .allocateDirect(4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer();
        speedBuf.put(speed);
        speedBuf.rewind();
        OnnxTensor speedTensor = OnnxTensor.createTensor(
            env, speedBuf, new long[]{1}
        );
        inputs.put("speed", speedTensor);

        // Run inference — Result stays in Java, never crosses to Python
        try (OrtSession.Result results = session.run(inputs)) {
            OnnxTensor audioTensor = (OnnxTensor) results.get("audio").get();
            ByteBuffer audioBuf = audioTensor.getByteBuffer().order(ByteOrder.nativeOrder());
            byte[] audioBytes = new byte[audioBuf.remaining()];
            audioBuf.get(audioBytes);
            return audioBytes;
        } finally {
            tokenTensor.close();
            styleTensor.close();
            speedTensor.close();
        }
    }
}
