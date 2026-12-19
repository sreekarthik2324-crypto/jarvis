package com.jarvis.assistant.voice

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import androidx.core.content.ContextCompat
import org.vosk.Model
import org.vosk.Recognizer
import java.util.ArrayDeque

/** Compatibility objects: wake-word and command recognition share one Vosk model. */
object WakeModel {
    const val URL = VoskModelFiles.URL
    const val KEYWORDS = "jarvis"
    const val STOP_KEYWORD = "stop"

    val KEEP_FILES = setOf(
        "am/final.mdl",
        "conf/mfcc.conf",
        "graph/Gr.fst",
        "graph/HCLr.fst"
    )

    fun dir(context: Context) = VoskModelFiles.dir(context)
    fun isInstalled(context: Context) = VoskModelFiles.isInstalled(context)
}

/** Compatibility object for existing settings and download screens. */
object SpeechModel {
    const val URL = VoskModelFiles.URL

    val KEEP_FILES = WakeModel.KEEP_FILES

    fun dir(context: Context) = VoskModelFiles.dir(context)
    fun isInstalled(context: Context) = VoskModelFiles.isInstalled(context)
}

/**
 * Vosk-powered microphone manager.
 *
 * One shared model handles:
 *  - Always-on wake phrase recognition.
 *  - Offline command transcription.
 *  - Speech interruption while Jarvis is talking.
 *
 * All recognition uses 16 kHz mono audio.
 */
class VoiceInput(
    private val context: Context,
    private val onWake: () -> Unit
) {

    companion object {
        private const val TAG = "VoiceInput"

        const val SAMPLE_RATE = 16000

        const val END_OF_SPEECH_MS = 2000L
        const val CONTINUATION_MS = 3500L
        const val MAX_COMMAND_MS = 30000L

        private const val BUFFER_MS = 100
        private const val MAX_READ_ERRORS = 10
        private const val MAX_BLOCKED_RESTARTS = 2
        private const val SILENT_READS = 50
        private const val ECHO_HOLD_MS = 1200L

        private val CONTINUES = setOf(
            "and", "then", "also", "plus", "but",
            "after", "before", "so", "to", "for",
            "with", "the", "a", "an", "of", "in",
            "on", "into", "aur", "phir", "fir",
            "uske", "baad", "ke"
        )

        val STOP_WORDS = setOf(
            "stop", "wait", "cancel", "quiet",
            "enough", "pause", "hold", "shush"
        )

        private val LEADING_YES =
            Regex("^(?i)yes[,.!?]*\\s+")

        fun words(text: String): List<String> =
            text.lowercase()
                .split(Regex("\\s+"))
                .map { word ->
                    word.filter { it.isLetter() || it == '\'' }
                }
                .filter { it.isNotEmpty() }

        fun endsMidSentence(text: String): Boolean =
            words(text).lastOrNull() in CONTINUES

        fun silenceNeededMs(text: String): Long =
            if (endsMidSentence(text)) CONTINUATION_MS
            else END_OF_SPEECH_MS

        fun soundsLikeStop(spoken: String): Boolean {
            val ws = words(spoken)

            return ws.withIndex().any { (i, word) ->
                word.startsWith("st") &&
                    word.length >= 3 &&
                    word[2] in "aeiouy" ||
                    word.startsWith("top") ||
                    (
                        i > 0 &&
                            ws[i - 1].endsWith("s") &&
                            word.startsWith("to") &&
                            word.length <= 4
                    )
            }
        }

        private fun isEcho(
            word: String,
            spoken: Set<String>
        ): Boolean {
            return spoken.any {
                it == word ||
                    (word.length >= 4 && editDistance(word, it) <= 1) ||
                    (word.length >= 3 &&
                        it.length > word.length &&
                        word in it)
            }
        }

        fun isBargeIn(
            heard: String,
            spoken: Set<String>
        ): Boolean {
            val foreign = words(heard)
                .filter { !isEcho(it, spoken) }

            if (foreign.any { it in STOP_WORDS }) {
                return true
            }

            return foreign.count { it.length >= 2 } >= 3
        }

        fun stripEcho(
            text: String,
            echo: Set<String>?
        ): String {
            if (echo == null) return text

            val ws = text.trim()
                .split(Regex("\\s+"))
                .filter { it.isNotEmpty() }

            var index = 0

            while (
                index < ws.size &&
                words(ws[index]).firstOrNull()
                    ?.let { isEcho(it, echo) } == true
            ) {
                index++
            }

            return ws.drop(index).joinToString(" ")
        }

        fun isStopCommand(text: String): Boolean {
            val value = words(text).joinToString(" ")

            return value in setOf(
                "stop",
                "stop it",
                "stop that",
                "stop talking",
                "cancel",
                "cancel that",
                "never mind",
                "nevermind",
                "shut up",
                "be quiet",
                "quiet",
                "enough",
                "that's enough",
                "thats enough",
                "okay stop",
                "ok stop",
                "wait",
                "hold on",
                "no stop"
            )
        }

        fun clean(
            raw: String,
            wakePhrase: String = ""
        ): String {
            val transcriptWords = raw.trim()
                .split(Regex("\\s+"))
                .filter { it.isNotEmpty() }

            var cut = 0

            if (wakePhrase.isNotBlank()) {
                val phraseWords = words(wakePhrase)
                val heardWords = transcriptWords.map {
                    it.lowercase().filter(Char::isLetter)
                }

                cut = (minOf(phraseWords.size, heardWords.size) downTo 1)
                    .firstOrNull {
                        heardWords.take(it) == phraseWords.takeLast(it)
                    } ?: 0
            } else {
                for (i in 0 until minOf(3, transcriptWords.size)) {
                    val first = letters(transcriptWords[i])

                    val combined =
                        if (i + 1 < transcriptWords.size) {
                            first + letters(transcriptWords[i + 1])
                        } else ""

                    when {
                        first.length >= 4 &&
                            editDistance(first, "jarvis") <= 1 -> {
                            cut = i + 1
                            break
                        }

                        combined.length >= 5 &&
                            editDistance(combined, "jarvis") <= 1 -> {
                            cut = i + 2
                            break
                        }
                    }
                }
            }

            val rest = transcriptWords
                .drop(cut)
                .joinToString(" ")
                .trimStart(',', '.', '!', '?', ' ')

            return LEADING_YES.replace(rest, "")
                .trim()
                .replaceFirstChar { it.uppercase() }
        }

        private fun letters(text: String) =
            text.lowercase().filter(Char::isLetter)

        fun editDistance(a: String, b: String): Int {
            val distance = IntArray(b.length + 1) { it }

            for (i in 1..a.length) {
                var previous = distance[0]
                distance[0] = i

                for (j in 1..b.length) {
                    val old = distance[j]

                    distance[j] = minOf(
                        distance[j] + 1,
                        distance[j - 1] + 1,
                        previous +
                            if (a[i - 1] == b[j - 1]) 0 else 1
                    )

                    previous = old
                }
            }

            return distance[b.length]
        }

        private fun rms(samples: FloatArray): Float {
            if (samples.isEmpty()) return 0f

            var sum = 0f

            for (sample in samples) {
                sum += sample * sample
            }

            return kotlin.math.sqrt(sum / samples.size)
        }
    }

    private val main = Handler(Looper.getMainLooper())
    private val lock = Any()

    @Volatile private var model: Model? = null
    @Volatile private var wakeRecognizer: Recognizer? = null
    @Volatile private var wakeRecognizerPhrase = ""

    @Volatile private var bargeRecognizer: Recognizer? = null

    @Volatile private var running = false
    @Volatile private var released = false
    @Volatile private var generation = 0

    private var thread: Thread? = null

    @Volatile var onMicProblem:
        ((problem: String, attempts: Int) -> Unit)? = null

    @Volatile var muted = false

    @Volatile var level = 0f
        private set

    @Volatile var customWakePhrase = ""

    @Volatile var wakeEnabled = true

    @Volatile var echoCancellation = true

    @Volatile var autoGain = true

    private var adaptiveGain = 1f

    val gain: Float
        get() = if (autoGain) adaptiveGain else 1f

    @Volatile private var speakingWords: Set<String>? = null
    @Volatile private var speakingSaysName = false
    @Volatile private var speakingSaysStop = false
    @Volatile private var onBargeIn: ((stop: Boolean) -> Unit)? = null

    @Volatile var lastEchoHeard = ""
        private set

    val echoLog = mutableListOf<String>()

    private var echoToStrip: Set<String>? = null

    private var lastSpeakingAt = 0L
    private var openedWithEcho = false
    private var micProblemReported = false

    @Volatile var speechSinceWake = false
        private set

    private var wakeLatched = false

    @Volatile private var capturing = false

    private var capturedPhrase = ""

    private val afterWake = ArrayList<FloatArray>()
    private val recent = ArrayDeque<FloatArray>()
    private val sinceSpeaking = ArrayDeque<FloatArray>()

    private var command: CommandSession? = null

    val partialText: String
        get() = synchronized(lock) {
            command?.text.orEmpty()
        }

    val canTranscribe: Boolean
        get() = model != null

    val hasWakeWord: Boolean
        get() = model != null && wakeRecognizer != null

    val isListening: Boolean
        get() = running

    private class CommandSession(
        val recognizer: Recognizer,
        val silenceTimeoutMs: Long,
        val onResult: (String?) -> Unit,
        val echo: Set<String>?,
        val wakePhrase: String
    ) {
        val guard = Any()
        val pending = ArrayList<FloatArray>()

        @Volatile var text = ""

        var completedText = ""
        var partial = ""
        var samples = 0L
        var silenceSamples = 0L
        var hadSpeech = false
        var finished = false
    }

    private enum class MicExit {
        STOPPED,
        NO_PERMISSION,
        FAILED,
        BLOCKED,
        RESTART
    }

    private fun currentWakePhrase(): String {
        return WakePhrase.normalize(customWakePhrase)
            .ifBlank { WakePhrase.DEFAULT }
    }

    /** Load the shared Vosk model. */
    fun load(ready: (error: String?) -> Unit) {
        if (released) return

        Thread {
            var error: String? = null

            try {
                if (model == null && VoskModelFiles.isInstalled(context)) {
                    val loaded = Model(
                        VoskModelFiles.dir(context).absolutePath
                    )

                    if (released) {
                        loaded.close()
                    } else {
                        model = loaded
                    }
                }

                val loadedModel = model

                if (loadedModel != null && wakeRecognizer == null) {
                    val phrase = currentWakePhrase()

                    wakeRecognizer = VoskBridge.createWakeRecognizer(
                        loadedModel,
                        phrase
                    )

                    wakeRecognizerPhrase = phrase
                }
            } catch (e: Throwable) {
                Log.e(TAG, "Vosk model failed to load", e)
                error = "Offline voice recognition couldn't start."
            }

            main.post {
                if (!released) ready(error)
            }
        }.start()
    }

    /** Opens the microphone. */
    fun start() {
        if (released || running || model == null) return

        running = true
        val gen = ++generation

        thread = Thread(
            { loop(gen) },
            "jarvis-mic"
        ).apply {
            start()
        }
    }

    /** Temporarily releases the microphone for Android's online recognizer. */
    fun stop() {
        running = false
        generation++

        val oldThread = thread

        if (oldThread != null && oldThread !== Thread.currentThread()) {
            runCatching { oldThread.join(1500) }
        }

        if (thread === oldThread) {
            thread = null
        }
    }

    fun release() {
        released = true
        stop()
        cancelCommand()

        runCatching { wakeRecognizer?.close() }
        runCatching { bargeRecognizer?.close() }
        runCatching { model?.close() }

        wakeRecognizer = null
        bargeRecognizer = null
        model = null
    }

    /** Transcribe the next command. */
    fun listenForCommand(
        silenceTimeoutMs: Long = 7000,
        onResult: (String?) -> Unit
    ) {
        val loadedModel = model

        if (loadedModel == null) {
            main.post { onResult(null) }
            return
        }

        val recognizer = try {
            VoskBridge.createSpeechRecognizer(loadedModel)
        } catch (e: Throwable) {
            Log.e(TAG, "Could not create command recognizer", e)
            main.post { onResult(null) }
            return
        }

        val session = CommandSession(
            recognizer = recognizer,
            silenceTimeoutMs = silenceTimeoutMs,
            onResult = onResult,
            echo = echoToStrip,
            wakePhrase = capturedPhrase
        )

        var old: CommandSession? = null

        synchronized(lock) {
            old = command

            session.pending.addAll(
                afterWake.map { it.copyOf() }
            )

            command = session

            afterWake.clear()
            capturing = false
            echoToStrip = null
            capturedPhrase = ""
        }

        old?.let {
            synchronized(it.guard) {
                it.finished = true
                runCatching { it.recognizer.close() }
            }
        }

        start()
    }

    fun cancelCommand() {
        val old: CommandSession?

        synchronized(lock) {
            old = command
            command = null

            capturing = false
            afterWake.clear()
            echoToStrip = null
            capturedPhrase = ""
        }

        old?.let {
            synchronized(it.guard) {
                it.finished = true
                runCatching { it.recognizer.close() }
            }
        }
    }

    /** Keep listening while Jarvis speaks so the user can interrupt. */
    fun listenWhileSpeaking(
        spoken: String,
        bargeIn: (stop: Boolean) -> Unit
    ) {
        onBargeIn = bargeIn

        val custom = currentWakePhrase()
        val spokenWords = words(spoken)

        speakingSaysName =
            spokenWords.any {
                it.length >= 4 && editDistance(it, "jarvis") <= 1
            } ||
            spokenWords.joinToString(" ").contains(
                custom.lowercase()
            )

        speakingSaysStop = soundsLikeStop(spoken)
        speakingWords = spokenWords.toSet()

        lastSpeakingAt = SystemClock.elapsedRealtime()
        muted = false
    }

    fun stopListeningWhileSpeaking() {
        speakingWords = null
        onBargeIn = null
    }

    private fun alive(gen: Int): Boolean =
        running && !released && generation == gen

    private fun wantsEchoCancellation(): Boolean {
        if (!echoCancellation) return false

        val now = SystemClock.elapsedRealtime()

        if (speakingWords != null) {
            lastSpeakingAt = now
        }

        return now - lastSpeakingAt < ECHO_HOLD_MS
    }

    private fun loop(gen: Int) {
        var failures = 0
        var blocked = 0

        while (alive(gen)) {
            val startedAt = SystemClock.elapsedRealtime()

            val exit = runMic(
                gen,
                detectSilence = blocked <= MAX_BLOCKED_RESTARTS
            )

            if (!alive(gen)) return

            when (exit) {
                MicExit.NO_PERMISSION -> {
                    running = false
                    main.post {
                        onMicProblem?.invoke("permission", failures)
                    }
                    return
                }

                MicExit.STOPPED -> return

                MicExit.RESTART -> Unit

                MicExit.FAILED,
                MicExit.BLOCKED -> {
                    if (
                        SystemClock.elapsedRealtime() - startedAt >
                        30000
                    ) {
                        failures = 0
                    }

                    failures++

                    if (exit == MicExit.BLOCKED) {
                        blocked++
                    }

                    Log.w(
                        TAG,
                        "Microphone restart: $exit (attempt $failures)"
                    )

                    if (failures >= 2 || exit == MicExit.BLOCKED) {
                        micProblemReported = true

                        main.post {
                            onMicProblem?.invoke(
                                exit.name.lowercase(),
                                failures
                            )
                        }
                    }

                    val pause = (500L * failures).coerceAtMost(5000L)
                    var waited = 0L

                    while (waited < pause && alive(gen)) {
                        Thread.sleep(100)
                        waited += 100
                    }
                }
            }
        }
    }

    private fun runMic(
        gen: Int,
        detectSilence: Boolean
    ): MicExit {
        if (
            ContextCompat.checkSelfPermission(
                context,
                Manifest.permission.RECORD_AUDIO
            ) != PackageManager.PERMISSION_GRANTED
        ) {
            return MicExit.NO_PERMISSION
        }

        var record: AudioRecord? = null
        var echoCanceller: AcousticEchoCanceler? = null

        try {
            val minBuffer = AudioRecord.getMinBufferSize(
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT
            )

            if (minBuffer <= 0) return MicExit.FAILED

            val withEcho = wantsEchoCancellation()
            openedWithEcho = withEcho

            val source =
                if (withEcho) MediaRecorder.AudioSource.VOICE_COMMUNICATION
                else MediaRecorder.AudioSource.VOICE_RECOGNITION

            record = AudioRecord(
                source,
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                maxOf(minBuffer, SAMPLE_RATE / 5 * 2)
            )

            if (withEcho) {
                echoCanceller = runCatching {
                    if (AcousticEchoCanceler.isAvailable()) {
                        AcousticEchoCanceler.create(
                            record.audioSessionId
                        )?.apply {
                            enabled = true
                        }
                    } else null
                }.getOrNull()
            }

            if (record.state != AudioRecord.STATE_INITIALIZED) {
                return MicExit.FAILED
            }

            record.startRecording()

            val pcm = ShortArray(SAMPLE_RATE / 10)

            var errorReads = 0
            var zeroReads = 0
            var reads = 0

            while (alive(gen)) {
                val count = record.read(
                    pcm,
                    0,
                    pcm.size
                )

                if (count < 0) {
                    if (
                        count == AudioRecord.ERROR_DEAD_OBJECT ||
                        ++errorReads >= MAX_READ_ERRORS
                    ) {
                        return MicExit.FAILED
                    }

                    Thread.sleep(20)
                    continue
                }

                if (count == 0) continue

                errorReads = 0
                reads++

                if (
                    reads % 10 == 0 &&
                    record.recordingState != AudioRecord.RECORDSTATE_RECORDING
                ) {
                    return MicExit.FAILED
                }

                if (
                    reads % 3 == 0 &&
                    wantsEchoCancellation() != openedWithEcho
                ) {
                    return MicExit.RESTART
                }

                if (reads == 10 && micProblemReported) {
                    micProblemReported = false

                    main.post {
                        onMicProblem?.invoke("ok", 0)
                    }
                }

                if (detectSilence) {
                    var allZero = true

                    for (i in 0 until count) {
                        if (pcm[i].toInt() != 0) {
                            allZero = false
                            break
                        }
                    }

                    if (allZero) {
                        zeroReads++
                    } else {
                        zeroReads = 0
                    }

                    if (zeroReads >= SILENT_READS) {
                        return MicExit.BLOCKED
                    }
                }

                if (muted) {
                    level = 0f
                    continue
                }

                val samples = FloatArray(count) {
                    pcm[it] / 32768f
                }

                processAudio(samples)
            }

        } catch (e: SecurityException) {
            Log.e(TAG, "Microphone permission problem", e)
            return MicExit.NO_PERMISSION

        } catch (e: Throwable) {
            Log.e(TAG, "Microphone failed", e)
            return MicExit.FAILED

        } finally {
            runCatching { record?.stop() }
            record?.release()
            echoCanceller?.release()

            if (speakingWords == null) {
                runCatching { bargeRecognizer?.close() }
                bargeRecognizer = null
            }
        }

        return MicExit.STOPPED
    }

    private fun processAudio(rawSamples: FloatArray) {
        val rawLevel = rms(rawSamples)

        if (autoGain && rawLevel > 0.001f) {
            adaptiveGain =
                (0.07f / rawLevel).coerceIn(0.8f, 3.5f)
        }

        val samples = if (autoGain && adaptiveGain != 1f) {
            FloatArray(rawSamples.size) {
                (rawSamples[it] * adaptiveGain).coerceIn(-1f, 1f)
            }
        } else {
            rawSamples
        }

        val volume = rms(samples)
        level = (volume * 8f).coerceAtMost(1f)

        if (volume > 0.02f) {
            speechSinceWake = true
        }

        val session: CommandSession?
        val backlog: List<FloatArray>

        synchronized(lock) {
            session = command
            backlog = session?.pending?.toList().orEmpty()
            session?.pending?.clear()
        }

        if (session != null) {
            backlog.forEach {
                if (isCurrentSession(session)) {
                    feedCommand(session, it)
                }
            }

            if (isCurrentSession(session)) {
                feedCommand(session, samples)
            }

            return
        }

        if (capturing) {
            synchronized(lock) {
                if (command == null && capturing && afterWake.size < 50) {
                    afterWake.add(samples.copyOf())
                }
            }
            return
        }

        recent.addLast(samples.copyOf())

        while (recent.size > 15) {
            recent.removeFirst()
        }

        if (checkBargeIn(samples)) return

        if (
            wakeEnabled &&
            !(speakingWords != null && speakingSaysName)
        ) {
            detectWake(samples)
        }
    }

    private fun isCurrentSession(session: CommandSession): Boolean {
        return synchronized(lock) {
            command === session
        }
    }

    private fun detectWake(samples: FloatArray) {
        val loadedModel = model ?: return
        if (wakeLatched) return

        val phrase = currentWakePhrase()

        if (wakeRecognizer == null || wakeRecognizerPhrase != phrase) {
            runCatching { wakeRecognizer?.close() }

            wakeRecognizer = try {
                VoskBridge.createWakeRecognizer(
                    loadedModel,
                    phrase
                )
            } catch (e: Throwable) {
                Log.e(TAG, "Wake recognizer creation failed", e)
                null
            }

            wakeRecognizerPhrase = phrase
        }

        val recognizer = wakeRecognizer ?: return

        try {
            val endpoint = recognizer.acceptWaveForm(
                samples,
                samples.size
            )

            val json =
                if (endpoint) recognizer.result
                else recognizer.partialResult

            val text = VoskBridge.extractText(json)

            if (WakePhrase.matches(text, phrase)) {
                recognizer.reset()
                triggerWake(phrase)
                return
            }

            if (endpoint) recognizer.reset()

        } catch (e: Throwable) {
            Log.e(TAG, "Wake recognition error", e)
        }
    }

    private fun triggerWake(phrase: String) {
        if (wakeLatched || released) return

        wakeLatched = true
        speechSinceWake = false
        capturedPhrase = phrase

        synchronized(lock) {
            afterWake.clear()

            recent.forEach {
                afterWake.add(it.copyOf())
            }

            capturing = true
        }

        main.post {
            if (!released) onWake()
        }
    }

    private fun checkBargeIn(samples: FloatArray): Boolean {
        val spoken = speakingWords ?: run {
            sinceSpeaking.clear()
            return false
        }

        val loadedModel = model ?: return false

        sinceSpeaking.addLast(samples.copyOf())

        while (sinceSpeaking.size > 30) {
            sinceSpeaking.removeFirst()
        }

        val recognizer = bargeRecognizer ?: try {
            VoskBridge.createSpeechRecognizer(loadedModel).also {
                bargeRecognizer = it
            }
        } catch (e: Throwable) {
            Log.e(TAG, "Barge-in recognizer failed", e)
            return false
        }

        try {
            val endpoint = recognizer.acceptWaveForm(
                samples,
                samples.size
            )

            val json =
                if (endpoint) recognizer.result
                else recognizer.partialResult

            val heard = VoskBridge.extractText(json)

            if (heard.isBlank()) return false

            lastEchoHeard = heard

            synchronized(echoLog) {
                echoLog.add(heard)

                if (echoLog.size > 20) {
                    echoLog.removeAt(0)
                }
            }

            val stop = !speakingSaysStop && isStopCommand(heard)
            val interrupt = stop || isBargeIn(heard, spoken)

            if (!interrupt) {
                if (endpoint) recognizer.reset()
                return false
            }

            val callback = onBargeIn

            synchronized(lock) {
                afterWake.clear()

                if (!stop) {
                    sinceSpeaking.forEach {
                        afterWake.add(it.copyOf())
                    }

                    capturing = true
                    echoToStrip = spoken
                } else {
                    capturing = false
                    afterWake.clear()
                }
            }

            speakingWords = null
            onBargeIn = null
            speechSinceWake = true

            runCatching { recognizer.close() }
            bargeRecognizer = null

            callback?.let {
                main.post { it(stop) }
            }

            return true

        } catch (e: Throwable) {
            Log.e(TAG, "Barge-in recognition error", e)
            return false
        }
    }

    private fun feedCommand(
        session: CommandSession,
        samples: FloatArray
    ) {
        var finished = false
        var finalText: String? = null

        synchronized(session.guard) {
            if (session.finished) return

            try {
                val endpoint = session.recognizer.acceptWaveForm(
                    samples,
                    samples.size
                )

                session.samples += samples.size

                val chunkText =
                    if (endpoint) {
                        VoskBridge.extractText(
                            session.recognizer.result
                        )
                    } else {
                        VoskBridge.extractText(
                            session.recognizer.partialResult
                        )
                    }

                if (endpoint) {
                    session.completedText = joinTranscript(
                        session.completedText,
                        chunkText
                    )
                    session.partial = ""
                } else {
                    session.partial = chunkText
                }

                val combined = joinTranscript(
                    session.completedText,
                    session.partial
                )

                val stripped = stripEcho(
                    combined,
                    session.echo
                )

                val cleaned = clean(
                    stripped,
                    session.wakePhrase
                )

                if (cleaned != session.text) {
                    session.text = cleaned
                }

                val volume = rms(samples)

                if (volume > 0.02f) {
                    session.hadSpeech = true
                    session.silenceSamples = 0
                } else {
                    session.silenceSamples += samples.size
                }

                val elapsedMs =
                    session.samples * 1000 / SAMPLE_RATE

                val quietMs =
                    session.silenceSamples * 1000 / SAMPLE_RATE

                val done = when {
                    elapsedMs >= MAX_COMMAND_MS -> true

                    !session.hadSpeech &&
                        elapsedMs >= session.silenceTimeoutMs -> true

                    session.text.isNotBlank() &&
                        quietMs >= silenceNeededMs(session.text) -> true

                    session.hadSpeech &&
                        session.text.isBlank() &&
                        quietMs >= session.silenceTimeoutMs -> true

                    else -> false
                }

                if (done) {
                    val finalJson = runCatching {
                        session.recognizer.finalResult
                    }.getOrDefault("")

                    val lastText = VoskBridge.extractText(finalJson)

                    session.completedText = joinTranscript(
                        session.completedText,
                        lastText
                    )

                    finalText = clean(
                        stripEcho(
                            session.completedText,
                            session.echo
                        ),
                        session.wakePhrase
                    ).ifBlank { null }

                    session.finished = true
                    finished = true
                }

            } catch (e: Throwable) {
                Log.e(TAG, "Command transcription failed", e)
                session.finished = true
                finished = true
                finalText = null
            }
        }

        if (finished) {
            finishCommand(session, finalText)
        }
    }

    private fun finishCommand(
        session: CommandSession,
        result: String?
    ) {
        var shouldFinish = false

        synchronized(lock) {
            if (command === session) {
                command = null
                capturing = false
                afterWake.clear()
                echoToStrip = null
                capturedPhrase = ""
                shouldFinish = true
            }
        }

        if (!shouldFinish) return

        runCatching {
            session.recognizer.close()
        }

        wakeLatched = false
        speechSinceWake = false

        runCatching {
            wakeRecognizer?.reset()
        }

        main.post {
            session.onResult(result)
        }
    }

    private fun joinTranscript(
        first: String,
        second: String
    ): String {
        val a = first.trim()
        val b = second.trim()

        if (a.isEmpty()) return b
        if (b.isEmpty()) return a

        if (a.equals(b, ignoreCase = true)) return a
        if (a.endsWith(b, ignoreCase = true)) return a

        return "$a $b"
    }
}