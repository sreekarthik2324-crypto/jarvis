package com.jarvis.assistant.voice

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import org.vosk.Model
import org.vosk.Recognizer
import java.io.File
import java.util.Locale

/** Files belonging to the shared Indian English Vosk model. */
object VoskModelFiles {

    const val URL =
        "https://alphacephei.com/vosk/models/vosk-model-small-en-in-0.4.zip"

    const val ARCHIVE_FOLDER = "vosk-model-small-en-in-0.4"

    fun dir(context: Context): File {
        return File(
            context.filesDir,
            "vosk-en-in-0.4"
        )
    }

    fun isInstalled(context: Context): Boolean {
        val folder = dir(context)

        return File(folder, "am/final.mdl").isFile &&
            File(folder, "conf/mfcc.conf").isFile &&
            File(folder, "graph/Gr.fst").isFile &&
            File(folder, "graph/HCLr.fst").isFile
    }
}

/** Central place for constructing and reading Vosk recognizers. */
internal object VoskBridge {

    const val SAMPLE_RATE = 16000

    /** Creates a normal recognizer for unrestricted speech. */
    fun createSpeechRecognizer(model: Model): Recognizer {
        return Recognizer(
            model,
            SAMPLE_RATE.toFloat()
        )
    }

    /**
     * Creates a grammar-constrained recognizer for the wake phrase.
     *
     * If grammar creation is unavailable, it falls back to normal
     * recognition and VoiceInput checks the resulting transcript.
     */
    fun createWakeRecognizer(
        model: Model,
        phrase: String
    ): Recognizer {
        val normalized = phrase.trim()
            .lowercase(Locale.ROOT)

        val grammar = JSONArray()
            .put(normalized)
            .put("[unk]")
            .toString()

        return try {
            Recognizer(
                model,
                SAMPLE_RATE.toFloat(),
                grammar
            )
        } catch (_: Throwable) {
            Recognizer(
                model,
                SAMPLE_RATE.toFloat()
            )
        }
    }

    /** Extracts the requested text field from a Vosk JSON result. */
    fun extractText(
        json: String,
        key: String = "text"
    ): String {
        return try {
            JSONObject(json).optString(key, "")
                .trim()
        } catch (_: Throwable) {
            ""
        }
    }
}