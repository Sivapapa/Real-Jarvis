package com.jarvis.assistant.ui

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.jarvis.assistant.core.OfflineCommandEngine
import com.jarvis.assistant.network.JarvisApiClient
import kotlinx.coroutines.launch

data class ChatLine(val role: String, val text: String, val locked: Boolean = false)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val offlineEngine = OfflineCommandEngine(this)
        val api = JarvisApiClient()

        setContent {
            JarvisAndroidScreen(api = api, offlineEngine = offlineEngine)
        }
    }
}

@Composable
fun JarvisAndroidScreen(api: JarvisApiClient, offlineEngine: OfflineCommandEngine) {
    val scope = rememberCoroutineScope()
    var input by remember { mutableStateOf("") }
    var serverUrl by remember { mutableStateOf(api.baseUrl) }
    var token by remember { mutableStateOf(api.token) }
    var showSettings by remember { mutableStateOf(false) }
    var statusText by remember { mutableStateOf("OFFLINE / READY") }
    val messages = remember {
        mutableStateListOf(
            ChatLine("system", "JARVIS Android ready. Pair with Desktop JARVIS (LAN token) or run fully offline.")
        )
    }

    val bg = Color(0xFF060B18)
    val surface = Color(0xFF101930)
    val cyan = Color(0xFF22D3EE)
    val danger = Color(0xFFEF4444)

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(bg)
            .padding(14.dp)
    ) {
        // Header HUD
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(surface, RoundedCornerShape(14.dp))
                .padding(horizontal = 14.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Column {
                Text("J.A.R.V.I.S.", color = cyan, fontSize = 18.sp, fontWeight = FontWeight.Bold)
                Text(statusText, color = Color(0xFF94A3B8), fontSize = 11.sp)
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(
                    onClick = { showSettings = !showSettings },
                    colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF1E293B)),
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                ) { Text("Pair", fontSize = 12.sp) }
                Button(
                    onClick = {
                        scope.launch {
                            api.emergencyStop()
                            statusText = "STOPPED"
                            messages.add(ChatLine("system", "STOP signal sent.", locked = true))
                        }
                    },
                    colors = ButtonDefaults.buttonColors(containerColor = danger),
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                ) { Text("STOP", fontSize = 12.sp, fontWeight = FontWeight.Bold) }
            }
        }

        if (showSettings) {
            Spacer(Modifier.height(8.dp))
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(surface, RoundedCornerShape(12.dp))
                    .padding(12.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                OutlinedTextField(
                    value = serverUrl,
                    onValueChange = { serverUrl = it; api.baseUrl = it },
                    label = { Text("Desktop JARVIS LAN URL") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                )
                OutlinedTextField(
                    value = token,
                    onValueChange = { token = it; api.token = it },
                    label = { Text("X-JARVIS-Token pairing key") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                )
                Button(onClick = {
                    scope.launch {
                        val r = api.status()
                        statusText = if (r.isSuccess) "CONNECTED • OWNER LOCK ON" else "OFFLINE MODE"
                        showSettings = false
                    }
                }) { Text("Save & Connect") }
            }
        }

        Spacer(Modifier.height(10.dp))

        LazyColumn(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .background(surface, RoundedCornerShape(14.dp))
                .padding(10.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            items(messages) { m ->
                val color = when {
                    m.locked -> danger
                    m.role == "user" -> cyan
                    m.role == "system" -> Color(0xFF94A3B8)
                    else -> Color(0xFFF1F5F9)
                }
                Text(
                    text = if (m.role == "system") "• ${m.text}" else "${m.role.uppercase()}: ${m.text}",
                    color = color,
                    fontSize = 14.sp,
                )
            }
        }

        Spacer(Modifier.height(10.dp))

        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedTextField(
                value = input,
                onValueChange = { input = it },
                placeholder = { Text("Ask JARVIS...") },
                modifier = Modifier.weight(1f),
                singleLine = true,
            )
            Button(
                onClick = {
                    val cmd = input.trim()
                    if (cmd.isEmpty()) return@Button
                    input = ""
                    messages.add(ChatLine("user", cmd))
                    scope.launch {
                        val remote = if (api.token.isNotBlank()) api.sendCommand(cmd) else Result.failure(Exception("offline"))
                        if (remote.isSuccess) {
                            val reply = remote.getOrThrow()
                            statusText = "DESKTOP • ${reply.state.uppercase()}"
                            messages.add(ChatLine("jarvis", reply.message, locked = reply.voiceRejected))
                        } else {
                            statusText = "OFFLINE MODE"
                            messages.add(ChatLine("jarvis", offlineEngine.handle(cmd)))
                        }
                    }
                },
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF6366F1)),
            ) { Text("Send") }
        }
    }
}
