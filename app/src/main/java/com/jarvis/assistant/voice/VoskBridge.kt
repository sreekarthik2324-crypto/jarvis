package com.jarvis.assistant.voice

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import org.vosk.Model
import org.vosk.Recognizer
import java.io.File
import java.util.Locale

object VoskModelFiles {
    const val URL =
        "https://alphacephei.com/vosk/models/vosk-model-small-en-in-0.4.zip"

    const val ARCHIVE_FOLDER = "vosk-model-small-en-in-0.4"

    fun dir(context: Context) =
        File(context.filesDir, "vosk-en-in-0.4")

    fun isInstalled(context: Context): Boolean {
        val folder = dir(context)
        return File(folder, "am/final.mdl").isFile &&
            File(folder, "conf/mfcc.conf").isFile &&
            File(folder, "graph/Gr.fst").isFile &&
                File(folder, "graph/HCLr.fst").isFile
    }
}

internal data class OnlineResult(
    val text: String = "",
    val keyword: String = ""
)

internal class OnlineStream(
    private val delegate: Recognizer,
    private val keywordTarget: String? = null
) {
    private var ready = false
    private var endpoint = false

    private var finalText = ""
    private var partialText = ""

    private var latest = OnlineResult()

    fun acceptWaveform(samples: FloatArray, sampleRate: Int) {
        endpoint = delegate.acceptWaveForm(samples, samples.size)

        if (endpoint) {
            val segment = readText(delegate.getResult(), "text")
                .ifBlank { partialText }

            finalText = combine(finalText, segment)
            partialText = ""
        } else {
            partialText = readText(
                delegate.getPartialResult(),
                "partial"
            )
        }

        val text = combine(finalText, partialText)

        val keyword = if (
            keywordTarget != null &&
            containsTarget(text, keywordTarget)
        ) {
            keywordTarget.uppercase(Locale.ROOT)
        } else {
            ""
        }

        latest = OnlineResult(text, keyword)
        ready = true
    }

    fun isReady() = ready

    fun decode() {
        ready = false
    }

    fun isEndpoint() = endpoint

    fun getResult() = latest

    fun reset() {
        delegate.reset()
        ready = false
        endpoint = false
        finalText = ""
        partialText = ""
        latest = OnlineResult()
    }

    fun release() {
        runCatching { delegate.close() }
    }

    private fun readText(json: String, key: String): String =
        runCatching {
            JSONObject(json).optString(key)
        }.getOrDefault("")

    private fun combine(first: String, second: String): String {
        if (first.isBlank()) return second.trim()
        if (second.isBlank()) return first.trim()

        val a = first.trim()
        val b = second.trim()

        if (a.endsWith(b, ignoreCase = true)) return a

        return "$a $b"
    }

    private fun containsTarget(text: String, target: String): Boolean {
        return text.lowercase(Locale.ROOT)
            .split(Regex("[^a-z]+"))
            .any { it == target }
    }
}

internal class OnlineRecognizer(private val model: Model) {

    fun createStream(config: String = ""): OnlineStream {
        return OnlineStream(
            Recognizer(model, 16000f)
        )
    }

    fun isReady(stream: OnlineStream) = stream.isReady()

    fun decode(stream: OnlineStream) = stream.decode()

    fun getResult(stream: OnlineStream) = stream.getResult()

    fun isEndpoint(stream: OnlineStream) = stream.isEndpoint()

    fun reset(stream: OnlineStream) = stream.reset()

    fun release() = Unit
}

internal class KeywordSpotter(private val model: Model) {

    fun createStream(keywordSpec: String): OnlineStream {
        val target = if (
            keywordSpec.contains("STOP", ignoreCase = true)
        ) {
            "stop"
        } else {
            "jarvis"
        }

        val grammar = JSONArray()
            .put(target)
            .put("[unk]")
            .toString()

        val recognizer = try {
            Recognizer(model, 16000f, grammar)
        } catch (_: Exception) {
            // Fallback for a model without grammar support.
            Recognizer(model, 16000f)
        }

        return OnlineStream(recognizer, target)
    }

    fun isReady(stream: OnlineStream) = stream.isReady()

    fun decode(stream: OnlineStream) = stream.decode()

    fun getResult(stream: OnlineStream) = stream.getResult()

    fun reset(stream: OnlineStream) = stream.reset()

    fun release() = Unit
}