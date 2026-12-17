package com.example.hairrestore

import android.content.ContentValues
import android.graphics.Bitmap
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.view.View
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.ImageView
import android.widget.ProgressBar
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : AppCompatActivity() {

    private lateinit var statusText: TextView
    private lateinit var taskSpinner: Spinner
    private lateinit var taskNote: TextView
    private lateinit var inputView: ImageView
    private lateinit var outputView: ImageView
    private lateinit var progress: ProgressBar
    private lateinit var restoreButton: Button
    private lateinit var saveButton: Button

    private val restorer by lazy { HairRestorer(applicationContext) }
    private var inputBitmap: Bitmap? = null
    private var outputBitmap: Bitmap? = null
    private val cancelFlag = AtomicBoolean(false)
    private var job: Job? = null

    private val pickImage = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) loadImage(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        statusText = findViewById(R.id.statusText)
        taskSpinner = findViewById(R.id.taskSpinner)
        taskNote = findViewById(R.id.taskNote)
        inputView = findViewById(R.id.inputView)
        outputView = findViewById(R.id.outputView)
        progress = findViewById(R.id.progress)
        restoreButton = findViewById(R.id.restoreButton)
        saveButton = findViewById(R.id.saveButton)

        taskSpinner.adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_dropdown_item,
            Task.entries.map { "${it.label} — ${it.vn}" }
        )
        taskSpinner.onItemSelectedListener = object : android.widget.AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: android.widget.AdapterView<*>?, view: View?, position: Int, id: Long) {
                val t = Task.entries[position]
                taskNote.text = if (t.inDomain) {
                    "Checkpoint HAIR 3D đã huấn luyện cho tác vụ này."
                } else {
                    "Chưa có checkpoint HAIR cho tác vụ này: kết quả là THỬ NGHIỆM OOD với HAIR 3D."
                }
            }
            override fun onNothingSelected(parent: android.widget.AdapterView<*>?) {}
        }

        findViewById<Button>(R.id.pickButton).setOnClickListener { pickImage.launch("image/*") }
        restoreButton.setOnClickListener {
            if (job?.isActive == true) {
                cancelFlag.set(true)
                statusText.text = "Đang huỷ…"
            } else {
                runRestore()
            }
        }
        saveButton.setOnClickListener { saveOutput() }

        lifecycleScope.launch {
            statusText.text = "Loading model…"
            val msg = withContext(Dispatchers.IO) { runCatching { restorer.load() }.getOrElse { "Load failed: ${it.message}" } }
            statusText.text = msg
        }
    }

    private fun loadImage(uri: Uri) {
        lifecycleScope.launch {
            val bmp = withContext(Dispatchers.IO) { ImageUtils.loadBitmap(this@MainActivity, uri) }
            if (bmp == null) {
                Toast.makeText(this@MainActivity, "Không đọc được ảnh", Toast.LENGTH_SHORT).show()
                return@launch
            }
            inputBitmap = bmp
            outputBitmap = null
            inputView.setImageBitmap(bmp)
            outputView.setImageDrawable(null)
            saveButton.isEnabled = false
            restoreButton.isEnabled = restorer.isLoaded()
        }
    }

    private fun runRestore() {
        val src = inputBitmap ?: return
        val task = Task.entries[taskSpinner.selectedItemPosition]
        // Denoise demo: HAIR's denoising was trained on noisy input, so add noise first.
        val modelInput = if (task == Task.DENOISE) ImageUtils.addNoise(src, 25f) else src
        inputView.setImageBitmap(modelInput)
        cancelFlag.set(false)
        progress.visibility = View.VISIBLE
        progress.progress = 0
        restoreButton.text = "Huỷ"
        statusText.text = "Đang phục hồi (${task.label})…"

        job = lifecycleScope.launch {
            val t0 = System.currentTimeMillis()
            try {
                val rgb = withContext(Dispatchers.Default) { ImageUtils.bitmapToRgb(modelInput) }
                val out = withContext(Dispatchers.Default) {
                    restorer.restore(rgb, modelInput.width, modelInput.height,
                        onProgress = { done, total ->
                            runOnUiThread { progress.progress = done * 100 / total }
                        },
                        isCancelled = { cancelFlag.get() })
                }
                val bmp = withContext(Dispatchers.Default) {
                    ImageUtils.rgbToBitmap(out, modelInput.width, modelInput.height)
                }
                outputBitmap = bmp
                outputView.setImageBitmap(bmp)
                saveButton.isEnabled = true
                val dt = (System.currentTimeMillis() - t0) / 1000.0
                val tag = if (task.inDomain) task.label else "${task.label} (OOD, thử nghiệm)"
                statusText.text = "Xong: $tag • ${modelInput.width}x${modelInput.height} • ${"%.1f".format(dt)}s"
            } catch (c: CancelledException) {
                statusText.text = "Đã huỷ."
            } catch (e: Exception) {
                statusText.text = "Lỗi: ${e.message}"
            } finally {
                progress.visibility = View.GONE
                restoreButton.text = getString(R.string.restore)
            }
        }
    }

    private fun saveOutput() {
        val bmp = outputBitmap ?: return
        val task = Task.entries[taskSpinner.selectedItemPosition]
        val name = "HAIR_${task.name}_${System.currentTimeMillis()}.png"
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, name)
            put(MediaStore.Images.Media.MIME_TYPE, "image/png")
            put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/HairRestore")
            if (Build.VERSION.SDK_INT >= 29) put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
        if (uri == null) {
            Toast.makeText(this, "Lưu thất bại", Toast.LENGTH_SHORT).show()
            return
        }
        contentResolver.openOutputStream(uri)?.use { bmp.compress(Bitmap.CompressFormat.PNG, 100, it) }
        values.clear()
        values.put(MediaStore.Images.Media.IS_PENDING, 0)
        contentResolver.update(uri, values, null, null)
        Toast.makeText(this, "Đã lưu vào Pictures/HairRestore", Toast.LENGTH_SHORT).show()
    }

    override fun onDestroy() {
        super.onDestroy()
        restorer.close()
    }
}
