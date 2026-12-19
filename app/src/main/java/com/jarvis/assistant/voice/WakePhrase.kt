package com.jarvis.assistant.voice

import android.content.Context
import java.util.Locale

/** Wake phrase configuration and matching. */
object WakePhrase {

    /** Required default wake phrase. */
    const val DEFAULT = "Jarvis"

    private val valid =
        Regex("[A-Za-z]+(?: [A-Za-z]+)*")

    fun normalize(text: String): String {
        return text.trim()
            .replace(Regex("\\s+"), " ")
    }

    fun isValid(text: String): Boolean {
        val value = normalize(text)

        return value.length in 1..40 &&
            valid.matches(value)
    }

    /**
     * Kept for compatibility with older callers.
     * Vosk uses a normal phrase rather than SentencePiece tokens.
     */
    @Suppress("UNUSED_PARAMETER")
    fun keyword(
        context: Context,
        phrase: String
    ): String {
        require(isValid(phrase))

        return normalize(phrase)
            .lowercase(Locale.ROOT)
    }

    /** Checks whether a Vosk transcript contains the wake phrase. */
    fun matches(
        recognizedText: String,
        wakePhrase: String = DEFAULT
    ): Boolean {
        val recognized = normalize(recognizedText)
            .lowercase(Locale.ROOT)
            .split(Regex("[^a-z]+"))
            .filter { it.isNotBlank() }

        val target = normalize(wakePhrase)
            .lowercase(Locale.ROOT)
            .split(Regex("\\s+"))
            .filter { it.isNotBlank() }

        if (recognized.isEmpty() || target.isEmpty()) {
            return false
        }

        if (target.size == 1) {
            return recognized.any {
                it == target[0] ||
                    (
                        it.length >= 4 &&
                            editDistance(it, target[0]) <= 1
                    )
            }
        }

        if (recognized.size < target.size) {
            return false
        }

        for (start in 0..recognized.size - target.size) {
            val candidate = recognized.subList(
                start,
                start + target.size
            )

            var matches = true

            for (i in target.indices) {
                if (
                    candidate[i] != target[i] &&
                    editDistance(candidate[i], target[i]) > 1
                ) {
                    matches = false
                    break
                }
            }

            if (matches) return true
        }

        return false
    }

    private fun editDistance(
        first: String,
        second: String
    ): Int {
        val distance = IntArray(second.length + 1) {
            it
        }

        for (i in 1..first.length) {
            var previous = distance[0]
            distance[0] = i

            for (j in 1..second.length) {
                val old = distance[j]

                distance[j] = minOf(
                    distance[j] + 1,
                    distance[j - 1] + 1,
                    previous +
                        if (first[i - 1] == second[j - 1]) 0 else 1
                )

                previous = old
            }
        }

        return distance[second.length]
    }
}