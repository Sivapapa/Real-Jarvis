package com.jarvis.assistant.network

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL
import java.util.Base64

data class JarvisReply(
    val ok: Boolean,
    val message: String,
    val state: String = "idle",
    val voiceRejected: Boolean = false,
)

class JarvisApiClient(
    var baseUrl: String = "http://192.168.1.100:8765",
    var token: String = "",
) {
    private fun request(method: String, path: String, body: JSONObject? = null): JSONObject {
        val cleanBase = baseUrl.trimEnd('/')
        val conn = (URL("$cleanBase$path").openConnection() as HttpURLConnection).apply {
            requestMethod = method
            connectTimeout = 4000
            readTimeout = 8000
            setRequestProperty("Content-Type", "application/json")
            if (token.isNotBlank()) {
                setRequestProperty("X-JARVIS-Token", token)
            }
            if (body != null) {
                doOutput = true
                OutputStreamWriter(outputStream, Charsets.UTF_8).use { it.write(body.toString()) }
            }
        }
        val code = conn.responseCode
        val stream = if (code in 200..299) conn.inputStream else conn.errorStream
        val text = BufferedReader(InputStreamReader(stream, Charsets.UTF_8)).use { it.readText() }
        conn.disconnect()
        return if (text.isNotBlank()) JSONObject(text) else JSONObject().put("ok", code in 200..299)
    }

    suspend fun status(): Result<JSONObject> = withContext(Dispatchers.IO) {
        runCatching { request("GET", "/api/status") }
    }

    suspend fun sendCommand(text: String, fromVoice: Boolean = false): Result<JarvisReply> =
        withContext(Dispatchers.IO) {
            runCatching {
                val payload = JSONObject().put("text", text).put("from_voice", fromVoice)
                val res = request("POST", "/api/command", payload)
                val arr: JSONArray = res.optJSONArray("results") ?: JSONArray()
                val msg = if (arr.length() > 0) {
                    (0 until arr.length()).joinToString("\n") { arr.getJSONObject(it).optString("message") }
                } else {
                    res.optString("detail", "Done.")
                }
                JarvisReply(ok = arr.length() > 0 && arr.getJSONObject(0).optBoolean("ok", true), message = msg, state = res.optString("state", "idle"))
            }
        }

    suspend fun verifyVoiceAndRun(pcm16: ByteArray, sampleRate: Int, transcript: String): Result<JarvisReply> =
        withContext(Dispatchers.IO) {
            runCatching {
                val b64 = Base64.getEncoder().encodeToString(pcm16)
                val payload = JSONObject()
                    .put("pcm_base64", b64)
                    .put("sample_rate", sampleRate)
                    .put("transcript", transcript)
                val res = request("POST", "/api/voice/verify-and-run", payload)
                val allowed = res.optBoolean("allowed", false)
                if (!allowed) {
                    return@runCatching JarvisReply(
                        ok = false,
                        message = res.optString("reason", "Unknown voice rejected."),
                        state = "locked",
                        voiceRejected = true,
                    )
                }
                val arr = res.optJSONArray("results") ?: JSONArray()
                val msg = if (arr.length() > 0) arr.getJSONObject(0).optString("message") else res.optString("reason")
                JarvisReply(ok = true, message = msg, state = "idle")
            }
        }

    suspend fun emergencyStop(): Result<Boolean> = withContext(Dispatchers.IO) {
        runCatching { request("POST", "/api/stop", JSONObject()).optBoolean("ok", true) }
    }

    suspend fun listTasks(): Result<List<String>> = withContext(Dispatchers.IO) {
        runCatching {
            val arr = request("GET", "/api/tasks").optJSONArray("tasks") ?: JSONArray()
            (0 until arr.length()).map { arr.getJSONObject(it).optString("title") }
        }
    }
}
