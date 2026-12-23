package com.jarvis.assistant.core

import android.content.Context
import android.content.Intent
import android.provider.AlarmClock
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Local offline command engine on Android — handles reminders, alarms, time,
 * quick notes, and app launching even without internet or desktop connection.
 */
class OfflineCommandEngine(private val context: Context) {
    private val prefs = context.getSharedPreferences("jarvis_offline", Context.MODE_PRIVATE)

    fun handle(text: String): String {
        val raw = text.trim()
        val low = raw.lowercase(Locale.getDefault())

        return when {
            low.contains("time") -> {
                val fmt = SimpleDateFormat("hh:mm a, EEEE dd MMM", Locale.getDefault())
                "Local time: ${fmt.format(Date())}"
            }
            low.startsWith("take a note ") || low.startsWith("remember ") -> {
                val note = raw.substringAfter(" ").substringAfter(" ").trim()
                val prev = prefs.getString("notes", "") ?: ""
                val updated = if (prev.isBlank()) note else "$prev\n• $note"
                prefs.edit().putString("notes", updated).apply()
                "Saved offline note: $note"
            }
            low.contains("show my notes") || low.contains("list notes") -> {
                val notes = prefs.getString("notes", "") ?: ""
                if (notes.isBlank()) "No offline notes saved yet." else "Offline notes:\n• $notes"
            }
            low.contains("set alarm") || low.contains("timer") -> {
                val secs = Regex("(\\d+)\\s*(?:sec|second|min|minute)").find(low)?.let { m ->
                    val v = m.groupValues[1].toIntOrNull() ?: 60
                    if (m.value.contains("min")) v * 60 else v
                } ?: 60
                val intent = Intent(AlarmClock.ACTION_SET_TIMER).apply {
                    putExtra(AlarmClock.EXTRA_LENGTH, secs)
                    putExtra(AlarmClock.EXTRA_SKIP_UI, false)
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
                runCatching { context.startActivity(intent) }
                "Started Android timer for ${secs}s."
            }
            low.startsWith("open ") -> {
                val appName = low.removePrefix("open ").trim()
                val pkgMap = mapOf(
                    "youtube" to "com.google.android.youtube",
                    "chrome" to "com.android.chrome",
                    "whatsapp" to "com.whatsapp",
                    "maps" to "com.google.android.apps.maps",
                    "gmail" to "com.google.android.gm",
                )
                val pkg = pkgMap[appName]
                val launch = pkg?.let { context.packageManager.getLaunchIntentForPackage(it) }
                if (launch != null) {
                    launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                    context.startActivity(launch)
                    "Opened $appName."
                } else {
                    "App '$appName' not found or package not mapped."
                }
            }
            else -> "Offline mode: I can handle time, timers/alarms, offline notes, and basic app opens. Connect to Desktop JARVIS for full AI research, memory, and automation."
        }
    }
}
