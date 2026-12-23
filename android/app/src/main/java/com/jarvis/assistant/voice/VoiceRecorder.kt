package com.jarvis.assistant.voice

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream

/**
 * Records 16 kHz mono 16-bit PCM clips so desktop JARVIS can run owner-only
 * MFCC speaker verification before obeying any Android voice command.
 */
class VoiceRecorder(private val sampleRate: Int = 16000) {
    @SuppressLint("MissingPermission")
    suspend fun recordClip(durationMs: Long = 2800L): ByteArray = withContext(Dispatchers.IO) {
        val minBuf = AudioRecord.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        val recorder = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            minBuf * 2,
        )
        val out = ByteArrayOutputStream()
        val buf = ByteArray(minBuf)
        val deadline = System.currentTimeMillis() + durationMs
        try {
            recorder.startRecording()
            while (System.currentTimeMillis() < deadline) {
                val read = recorder.read(buf, 0, buf.size)
                if (read > 0) out.write(buf, 0, read)
            }
        } finally {
            try { recorder.stop() } catch (_: Exception) {}
            recorder.release()
        }
        out.toByteArray()
    }
}
