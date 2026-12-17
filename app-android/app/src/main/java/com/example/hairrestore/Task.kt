package com.example.hairrestore

/**
 * The 5 degradation types of the HAIR paper. Only denoise / derain / dehaze
 * are covered by the official hair3d.ckpt; the other two are OOD experiments.
 */
enum class Task(val label: String, val vn: String, val inDomain: Boolean) {
    DENOISE("Denosing", "Khử nhiễu", true),
    DERAIN("Deraining", "Khử mưa", true),
    DEHAZE("Dehazing", "Khử sương mù", true),
    DEBLUR("Deblurring", "Khử mờ", false),
    ENHANCE("Enhancement", "Tăng cường thiếu sáng", false);
}
