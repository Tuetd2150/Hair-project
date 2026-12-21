package com.example.hairrestore

import android.content.Context
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer

/**
 * HAIR 3D inference with ONNX Runtime on Android.
 *
 * The exported graph is fixed to batch=1 and 128x128 tiles because HAIR's
 * HyConv2d uses image-dependent grouped convolutions. Larger images are padded
 * to a multiple of 8 and processed tile by tile with 32 px overlap.
 */
class HairRestorer(private val context: Context) {

    companion object {
        private const val MODEL_ASSET = "hair3d_single.onnx"
        private const val TILE = 128
        private const val OVERLAP = 32
    }

    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null
    var provider: String = "-"
        private set

    @Synchronized
    fun load(): String {
        if (session != null) return "Model already loaded"
        val e = OrtEnvironment.getEnvironment()
        val modelFile = File(context.filesDir, MODEL_ASSET)
        if (!modelFile.exists() || modelFile.length() == 0L) {
            context.assets.open(MODEL_ASSET).use { input ->
                FileOutputStream(modelFile).use { out -> input.copyTo(out) }
            }
        }
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
        val opts = OrtSession.SessionOptions()
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        opts.setIntraOpNumThreads(threads)
        // XNNPACK is ONNX Runtime's fast CPU backend for Android; fall back to
        // the default CPU EP if this build does not support it.
        try {
            opts.addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
            provider = "XNNPACK ($threads threads)"
        } catch (t: Throwable) {
            provider = "CPU ($threads threads)"
        }
        env = e
        session = e.createSession(modelFile.absolutePath, opts)
        return "Model loaded: ${modelFile.length() / (1024 * 1024)} MB, $provider"
    }

    fun isLoaded() = session != null

    /**
     * rgb: H x W x 3 float in [0,1]; returns H x W x 3 float in [0,1].
     * Reports tile progress and stops early when [isCancelled] returns true.
     */
    fun restore(
        rgb: FloatArray,
        width: Int,
        height: Int,
        onProgress: ((Int, Int) -> Unit)? = null,
        isCancelled: () -> Boolean = { false },
    ): FloatArray {
        val sess = session ?: throw IllegalStateException("Model not loaded")
        val e = env ?: throw IllegalStateException("ORT env missing")
        // Pad to next multiple of 8 ONLY when needed, matching Python
        // hair_model.pad_input(): an already-aligned size is left unchanged.
        val h = ((height + 7) / 8) * 8
        val w = ((width + 7) / 8) * 8
        val padded = FloatArray(3 * h * w)
        for (y in 0 until h) {
            val sy = y.coerceAtMost(height - 1)
            for (x in 0 until w) {
                val sx = x.coerceAtMost(width - 1)
                val src = (sy * width + sx) * 3
                val dst = (y * w + x)
                padded[dst] = rgb[src]
                padded[h * w + dst] = rgb[src + 1]
                padded[2 * h * w + dst] = rgb[src + 2]
            }
        }
        val acc = FloatArray(3 * h * w)
        val cnt = FloatArray(h * w)
        val ys = tileStarts(h)
        val xs = tileStarts(w)
        val total = ys.size * xs.size
        var done = 0
        val tensor = OnnxTensor.createTensor(e, FloatBuffer.wrap(padded), longArrayOf(1, 3, h.toLong(), w.toLong()))
        tensor.use { input ->
            for (y0 in ys) {
                for (x0 in xs) {
                    if (isCancelled()) throw CancelledException()
                    val patch = FloatArray(3 * TILE * TILE)
                    for (c in 0 until 3) {
                        for (y in 0 until TILE) {
                            val srcRow = c * h * w + (y0 + y) * w + x0
                            System.arraycopy(padded, srcRow, patch, c * TILE * TILE + y * TILE, TILE)
                        }
                    }
                    val t = OnnxTensor.createTensor(e, FloatBuffer.wrap(patch), longArrayOf(1, 3, TILE.toLong(), TILE.toLong()))
                    val out = t.use { sess.run(mapOf("input" to it)) }
                    val result = (out[0].value as Array<*>)[0] as Array<*>
                    for (c in 0 until 3) {
                        val plane = result[c] as Array<*>
                        for (y in 0 until TILE) {
                            val row = plane[y] as FloatArray
                            val dstRow = c * h * w + (y0 + y) * w + x0
                            for (x in 0 until TILE) acc[dstRow + x] += row[x]
                        }
                    }
                    for (y in 0 until TILE) {
                        val row = (y0 + y) * w + x0
                        for (x in 0 until TILE) cnt[row + x] += 1f
                    }
                    out.close()
                    done++
                    onProgress?.invoke(done, total)
                }
            }
        }
        val out = FloatArray(height * width * 3)
        for (y in 0 until height) {
            for (x in 0 until width) {
                val p = y * w + x
                val c = if (cnt[p] > 0f) cnt[p] else 1f
                val o = (y * width + x) * 3
                out[o] = (acc[p] / c).coerceIn(0f, 1f)
                out[o + 1] = (acc[h * w + p] / c).coerceIn(0f, 1f)
                out[o + 2] = (acc[2 * h * w + p] / c).coerceIn(0f, 1f)
            }
        }
        return out
    }

    private fun tileStarts(size: Int): List<Int> {
        if (size <= TILE) return listOf(0)
        val stride = TILE - OVERLAP
        val list = ArrayList<Int>()
        var i = 0
        while (i < size - TILE) {
            list.add(i)
            i += stride
        }
        list.add(size - TILE)
        return list
    }

    fun close() {
        session?.close()
        session = null
    }
}

class CancelledException : RuntimeException("Cancelled")
